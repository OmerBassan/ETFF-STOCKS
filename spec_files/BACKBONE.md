# BACKBONE.md — Model Backbone & Embedding Architecture

## Overview

Phase 3 implements a **Dual-Axis Transformer** — a two-pass attention architecture that reasons separately along the **time axis** (how each asset's own history evolves) and the **asset axis** (how assets relate to each other at each point in time), then compresses the result into a forecast-ready context vector per asset.

The backbone is not a standard sequence model. It treats the input as a 4-dimensional tensor `(Batch, Time, Assets, Channels)` and applies two orthogonal attention passes before handing off to the downstream heads. This design is driven by the fundamental structure of the problem: financial cross-sections have two independent sources of structure — temporal dynamics within each asset and spatial co-movement across assets — and a single attention pass cannot cleanly separate them.

### Objective context (Direction B — anomaly detection)

The backbone is **objective-agnostic** — it produces the same `(B, N, 80)` "situation report" regardless of what the downstream head is trained to predict. The current project objective (as of 2026-06-14) is **idiosyncratic-deviation magnitude / panel anomaly detection**, not directional return forecasting. That pivot is implemented *outside* the backbone:

- The **target** is `|Σ deviation|` rather than signed deviation. The absolute value is applied in the dataset (`abs_target=True` in [dataset.py](../src/phase5/dataset.py), `np.abs(targets)`), never inside the backbone or in the parquet.
- The σ-rescaled head output is interpreted as a predicted forward `|deviation|` and scored as an **anomaly score** by `src/phase6/anomaly_eval.py` (ROC-AUC / Precision@K vs. a trailing-vol baseline) — **not** by Sharpe.

The one backbone-visible consequence of this direction is the input channel set: a high-frequency wavelet band (`Wavelet_HF_Norm`, cD1) was added as a 6th channel to feed the backbone information about 1–2 day shocks, which are precisely the events the magnitude objective must detect.

---

## Input Tensor

The backbone receives a 4D float tensor of shape `(B, T, N, C)`:

|Dimension|Symbol|Typical value|Meaning|
|---------|------|-------------|-------|
|Batch|B|16|Training batch size|
|Time|T|180|Lookback window in trading days|
|Assets|N|30–60|Number of stocks in the sector (+ SPY)|
|Channels|C|6|Input feature channels per asset per day|

The 6 input channels are stacked, **in this order**, in [dataset.py](../src/phase5/dataset.py): `Wavelet_Trend_Norm`, `Wavelet_Medium_Norm`, `Wavelet_Short_Norm`, `Wavelet_HF_Norm`, `Volume_Normalized`, `Residual_Normalized`. `Wavelet_HF_Norm` is the cD1 high-frequency band (1–2 day shocks), added as the 4th channel to give the magnitude/anomaly objective explicit access to short-burst deviations. The `Mask`, `Sigma`, `Hurst`, and the raw/target `Residual` (+ `Residual_Sigma`) columns are consumed by other parts of the pipeline (gate, loss, σ-rescale) but are **not** backbone input channels.

A companion mask tensor `(B, T, N)` tracks which `(t, i)` positions are valid (1) vs. pre-IPO / missing (0). This mask is threaded through every attention layer.

---

## Stage 1 — Asset Embedding

**File:** `asset_embedding.py`

The first operation is a linear projection of the `C` input channels into the model's internal embedding dimension `D`:

```text
(B, T, N, C) --[Linear(C → D)]--> (B, T, N, D)
```

`C = 6` and `D = 16` throughout the entire backbone (`AssetEmbedding(embed_dim=16, n_input_channels=6)`). This is a **signal-only projection** — there is no per-asset identity embedding (no learned lookup table indexed by stock slot). The design decision is intentional: in multi-sector training, slot `k` maps to a different company in every sector batch, so a slot-indexed embedding table would learn a data-loading artifact rather than any meaningful stock identity. All stock-specific information is already encoded causally in the feature channels themselves (factor loadings, z-scores, residuals), so the projection simply lifts those signals into a higher-dimensional space where attention heads can compose them.

Xavier uniform initialization is used on the projection weight to keep activations well-scaled at the start of training.

---

## Stage 2 — Temporal Attention (Time Axis)

**Files:** `temporal_attention.py`, `alibi.py`

After embedding, the first attention pass runs along the **time axis** — for each asset independently, attending across the T-length history window.

### Folding Assets into the Batch Dimension

Rather than looping over assets in Python, the implementation folds the asset dimension into the batch dimension before calling the attention kernel:

```text
(B, T, N, D) → permute → (B, N, T, D) → reshape → (B·N, T, D)
```

The PyTorch attention kernel sees `B·N` independent sequences of length `T`, each of dimension `D`. All assets are processed in a single GPU kernel call. After attention, the shape is unfolded back to `(B, T, N, D)`.

### Sparse ALiBi Attention

Temporal attention uses **Sparse ALiBi** — a combination of two independent mechanisms that solve different problems.

**ALiBi (Attention with Linear Biases)** solves the position encoding problem for financial time series. Standard positional encodings (sinusoidal or learned) inject an absolute position signal that can conflict with the model's need to treat recent data as more relevant regardless of its absolute calendar position. ALiBi instead adds a **distance penalty** directly to the raw attention scores, with no learned parameters:

```text
Score(i, j) = (Q_i · K_j) / √d  −  m_h · |i − j|
```

where `m_h` is a fixed geometric slope for head `h`: `m_h = 2^(−h)`. Head 1 has slope 1/2 (strong recency preference), head 2 has 1/4, and so on geometrically. This gives each head a different time-scale focus — shorter-memory heads weight recent days heavily, longer-memory heads can still attend to older context. The biases are not learned parameters; they are fixed at construction and registered as buffers. Because the penalty is purely additive and based on distance, the model naturally generalises to sequence lengths it has never seen without any positional extrapolation failure.

**Sparse attention** solves the quadratic cost problem. Full attention is `O(T²)` per asset. The sparse mechanism selects only the `K = sparsity_factor · ln(T)` most "active" query positions — the ones whose attention distribution is most peaked (high max minus mean of sampled attention scores). Only those `K` queries run full attention against all `T` keys. The remaining "lazy" query positions retain their own projected value as a self-attention fallback. With `sparsity_factor = 2.0` and `T = 180`, this gives `K ≈ 10` active queries, reducing the temporal pass to `O(T · K)` ≈ `O(T log T)` per asset.

When computing ALiBi biases for the active (sparse) queries, their original sequence indices are preserved so the distance penalty is computed correctly relative to the full `T`-length sequence — not relative to their position within the sparse selection.

The block finishes with a standard Transformer sub-layer structure: `LayerNorm(x + Attention(x))` followed by `LayerNorm(x + FFN(x))` with GELU activations and dropout.

**Output shape:** `(B, T, N, D)` — same shape as input, each asset's embedding now reflects information from its own past.

---

## Stage 3 — RMT Structural Prior

**File:** `rmt_filter.py`

Before the spatial attention pass, a **Marchenko–Pastur Random Matrix Theory (RMT) filter** computes a noise-cleaned correlation structure from the input return window and injects it as a learned bias into the spatial attention scores. The "return window" fed to the filter is the **trend channel (channel 0, `Wavelet_Trend_Norm`)** of the raw input — `features[:, :, :, 0]`, shape `(B, T, N)` — not the full 6-channel tensor.

### Why RMT?

A raw sample correlation matrix from `N` assets over `T` days is polluted by sampling noise. When `N` is comparable to `T` (30–60 assets over 180 days), a large fraction of the sample eigenvalues are pure noise appearing as spurious structure. The Marchenko–Pastur law gives an exact analytical boundary: for a random matrix with ratio `q = N/T`, all eigenvalues in `[λ−, λ+]` where `λ+ = (1 + √q)²` are consistent with pure noise. Only eigenvalues **above** `λ+` carry genuine cross-asset signal.

### What the Filter Does

For each batch of return windows `(B, T, N)`:

1. Standardize each asset's returns within the window (zero mean, unit variance)
2. Compute the sample correlation matrix `C = (1/T) · X^T X`, shape `(B, N, N)`
3. Eigendecompose `C` via `torch.linalg.eigh` (symmetric, numerically stable)
4. Zero out all eigenvalues at or below the MP bound `λ+ = (1 + √(N/T))²`
5. Reconstruct the cleaned matrix: `C_clean = V · diag(λ_filtered) · V^T`
6. Scale by `exp(log_scale)` — the only trainable parameter in this module

The eigendecomposition runs inside `torch.no_grad()` because the hard threshold (step 4) has zero gradient — it is a deterministic structural operation, not a learned transformation. Only the scale parameter is differentiated through. The model learns **how much weight to give this structural prior** relative to the data-driven attention scores, but the structure of the prior itself is computed analytically from the input.

The resulting `(B, N, N)` bias matrix is added to the spatial attention scores, nudging the attention heads toward pairs of assets that share genuine co-movement and away from spurious short-window correlations.

**Analogy:** ALiBi is to temporal attention what the RMT prior is to spatial attention — a fixed, analytically-motivated inductive bias injected additively into attention scores, with a single learned scale parameter controlling its overall influence.

---

## Stage 4 — Spatial Attention (Asset Axis)

**File:** `spatial_attention.py`

After temporal attention enriches each asset's embedding with its own history, the spatial pass runs attention **across assets at each timestep simultaneously** — letting each asset attend to all other assets in the cross-section.

### Folding Time into the Batch Dimension

The same folding trick used in temporal attention is applied on the time axis:

```text
(B, T, N, D) → reshape → (B·T, N, D)
```

The attention kernel sees `B·T` independent cross-sections of `N` assets. All timesteps are processed in one shot.

### Dual-Channel Architecture

Standard attention computes `Softmax(QK^T)`, which captures **directional correlations** — assets that move together get high positive attention. But the cross-sectional signal also depends on **inverse correlations** — when one asset leads and another lags in opposite directions, that relationship is equally informative. Standard softmax suppresses negative scores, so it cannot learn inverse relationships.

To handle both directions, spatial attention uses a **dual-channel design**:

**Channel A — Directional:**

```text
scores_A = Softmax( Q_A · K_A^T / √d )
```

Standard scaled dot-product attention. Learns which assets move together.

**Channel B — Absolute / Magnitude:**

```text
scores_B = Softmax( |Q_B · K_B^T| / √d )
```

The absolute value is taken before softmax. This gives high attention weight to pairs with strong score magnitude regardless of sign — capturing both co-movement and inverse-movement with equal fidelity.

Each channel uses half the embedding dimension (`D/2`), so their outputs concatenate back to `D`. A final linear projection fuses the two channels:

```text
out = Linear( concat(out_A, out_B) )   →  (B·T, N, D)
```

The RMT bias from Stage 3 is added to **both** channel scores before softmax, giving the analytically-derived structural prior equal influence over both correlation directions.

### Padding Mask

The sector universe has variable size across sectors. A maximum-size `N_max` pad is used in batches, and an `active_mask` boolean tensor `(B, N)` marks which asset slots are real vs. padding. Padding columns are masked out of the attention key set (column mask → `-inf` before softmax) so active assets cannot attend to padding slots. Padding row outputs are zeroed after the FFN, preventing any gradient from flowing through padding nodes.

The block finishes with the same `LayerNorm → FFN → LayerNorm` structure as the temporal block.

**Output shape:** `(B, T, N, D)` — each asset's embedding now reflects both its own temporal history and its relationships with all peers at each timestep.

---

## Stage 5 — Context Aggregator

**File:** `context_aggregator.py`

The final stage compresses the full `(B, T, N, D)` attended history into a compact forecast-ready representation per asset. Rather than pooling or taking the last timestep, the aggregator uses **learnable future query tokens** via cross-attention.

### Learnable Future Tokens

Five query tokens are defined as learnable parameters of shape `(5, D)`. They represent abstract "requests" for information relevant to near-term forecasting. The tokens are not tied to any specific calendar date or horizon — they are learned purely from the training signal.

### Cross-Attention Against History

For each asset independently (again folding `N` into the batch dimension):

```text
Queries Q = project(future_tokens)    →  (B·N, 5, D)
Keys    K = project(history)          →  (B·N, T, D)
Values  V = project(history)          →  (B·N, T, D)

scores   = Q · K^T / √D              →  (B·N, 5, T)
context  = Softmax(scores) · V       →  (B·N, 5, D)
```

Each of the 5 future tokens attends over all `T` timesteps of the asset's attended history and extracts a weighted summary. The token learns which parts of the 180-day window are most predictive for its implicit horizon. After cross-attention, a residual + LayerNorm + FFN block refines the context tokens.

**Output shape:** `(B, N, 5, D)` — five context vectors per asset, each of dimension `D = 16`.

### Flattening to Context Vector

The 5 tokens are flattened into a single per-asset context vector:

```text
(B, N, 5, D) → reshape → (B, N, 5·D) = (B, N, 80)
```

This 80-dimensional vector is the **"situation report"** for each asset — a compressed, dual-axis-attended summary of the full market history, structured around what the model has learned matters for near-term forecasting. It is the output of the backbone and the input to the downstream prediction head (a single MLP; the former MoE gate + expert ensemble were collapsed after the experts were shown to be redundant clones).

---

## Tensor Flow Summary

```text
Input:   (B, T, N, C=6)      raw feature channels (incl. Wavelet_HF_Norm cD1)
  |
  ↓  AssetEmbedding          Linear(C=6 → D=16)
     (B, T, N, 16)
  |
  ↓  TemporalSparseALiBi     sparse (K≈10) + ALiBi attention along T, per asset
     (B, T, N, 16)
  |
  ↓  RMTCorrelationFilter    Marchenko-Pastur cleaned (B, N, N) prior bias
     (built from channel 0 = Wavelet_Trend_Norm; injected into SpatialAttention scores)
  |
  ↓  SpatialAttention        dual-channel (directional + absolute) attention along N
     (B, T, N, 16)
  |
  ↓  ContextAggregator       5 learnable future tokens × cross-attention over T
     (B, N, 5, 16)
  |
  ↓  flatten_context
     (B, N, 80)              ← backbone output / input to the prediction head
```

The `(B, N, 80)` context feeds the downstream prediction head (currently a single MLP — the MoE experts were proven redundant clones and collapsed to one head). Under the anomaly objective the head's σ-rescaled output is a predicted forward `|deviation|` magnitude. Head and loss details live in `TRAIN.md`; they do not affect the backbone.

---

## Phase 3 Module Map

|File|Responsibility|
|----|--------------|
|`asset_embedding.py`|Signal projection `(B,T,N,C) → (B,T,N,16)` via `Linear(C→16)`|
|`alibi.py`|ALiBi slope generation, dense and sparse distance-bias application; `ALiBiAttention` and `SparseALiBiAttention` modules|
|`temporal_attention.py`|Temporal block — folds assets into batch, runs `SparseALiBiAttention`, residual + FFN|
|`rmt_filter.py`|Marchenko–Pastur RMT filter — computes noise-cleaned `(B,N,N)` correlation prior with one learned scale|
|`spatial_attention.py`|Dual-channel spatial block — folds time into batch, Channel A (directional) + Channel B (absolute), RMT prior injection, padding mask|
|`context_aggregator.py`|Cross-attention with 5 learnable future query tokens over T-length history; flattens to `(B,N,80)` backbone output|
