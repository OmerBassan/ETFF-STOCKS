# MLP.md — Single-MLP Prediction Head & Anomaly Objective

## Overview

This document covers **Phase 4** — the prediction head of the forecasting pipeline. It
receives per-asset context vectors from the Phase 3 backbone and produces a single per-asset
forecast of the **5-day cumulative idiosyncratic deviation magnitude** through one MLP head.

> **Direction B (anomaly detection).** The model is no longer a tradeable return forecaster.
> It predicts the **magnitude** of idiosyncratic deviation (`target_column="Residual"`,
> `abs_target=True`) and is scored as an anomaly detector by `src/phase6/anomaly_eval.py`
> against a trailing-vol baseline — **not** by Sharpe. The MoE / regime machinery described
> at the end of this file is **retained in code but disabled**.

---

## Phase 4 — Prediction Head

### Architecture at a Glance

The head takes the backbone's context vectors `(B, N, 80)` and produces a single per-asset
prediction: the expected forward 5-day cumulative deviation magnitude. The current
(deployed) architecture is a **single MLP** — Phase B, `n_experts=1`. There is **no gate,
no expert ensemble, no HMM regime posterior, and no Hurst router** in the active path.

```
Phase 3 backbone  → context (B, N, 80)   # 5 future tokens × 16 dims
                  → Expert MLP [80 → 256 → 128 → 1]
                  → z-score prediction (B, N, 1)
                  → × sigma  (volatility rescale)
                  → prediction (B, 1, N)   # 5d cumulative deviation magnitude
```

**Why a single MLP and not a Mixture-of-Experts?** The prior architecture used 4 sigmoid-gated
experts. Diagnostic A2 proved the four experts were **clones** (pooled Pearson 0.90,
cross-sectional Spearman 0.96, per-expert Rank-IC all ≈ the blend): the MoE was a single MLP
at 4× cost. It was collapsed to one head. The `MoEGate` / `ExpertEnsemble` classes still
exist in [moe_gate.py](src/phase4/moe_gate.py) / [experts.py](src/phase4/experts.py) and
[model.py](src/model.py) selects them only when `n_experts > 1`, kept for backward-compat
checkpoint loading. See the **Legacy MoE** section.

### The Expert MLP

Source: [experts.py](src/phase4/experts.py) `Expert`.

| Layer | Dimensions | Notes |
|-------|-----------|-------|
| Input | 80 | context = 5 future tokens × 16 dims |
| Hidden 1 | 80 → 256 | Linear → LayerNorm → GELU → Dropout |
| Hidden 2 | 256 → 128 | Linear → LayerNorm → GELU → Dropout |
| Output | 128 → 1 | single scalar Z-score |

In single-head mode ([model.py](src/model.py) `single_head`), the model instantiates one
`Expert` as `self.head`; `self.gate` and `self.experts` are `None`. `forward()` still returns
the 4-tuple `(predictions, gate_probs, context, all_expert_preds)` with `gate_probs` and
`all_expert_preds` set to `None`, so every call site (engine, inference, backtest) stays
unchanged.

### Volatility Rescaling

The MLP emits a normalized **Z-score**. It is rescaled back to deviation units by the local
volatility σ (`Residual_Sigma`, scaled by √H for the cumulative target):

```
prediction = z_score_pred × sigma          # rescale_predictions(), experts.py
prediction = prediction.transpose(1, 2)    # → (B, 1, N)
```

---

## The Anomaly Objective

### What the model predicts

`target_column="Residual"`, `abs_target=True`, `cumulative_target=True`, `forecast_horizon=5`
(see [phase5/config.py](src/phase5/config.py)).

The target is built in [phase5/dataset.py](src/phase5/dataset.py):

1. Take the forward per-day residual deviations over the 5-day horizon.
2. `cumsum` them → the 5-day **cumulative** forward deviation; sigma is scaled by √H.
3. `targets = np.abs(targets)` → the **magnitude** of the cumulative deviation.

Only the last horizon slot `targets[:, -1]` (the full H-day cumulative) is read downstream.
The `abs()` is applied **in the dataset**, never in the parquet — the 5 sector parquets carry
signed causal `Residual` / `Residual_Sigma`.

### Why no model surgery was needed — the σ-cancellation insight

The loss z-scores the model's σ-scaled prediction before comparing
([loss.py](src/phase4/loss.py) `z_pred = pred / sigma`). The σ-rescale in the head and the
σ-divide in the loss **cancel**, so training already happens in standardized-surprise space.
Therefore the entire anomaly objective reduces to **setting the target to `|cumulative
deviation|`** — no change to the network.

After the engine z-scores by `sigma_loss = σ·√H`, the target slot becomes `|m_z|` (a
standardized surprise / magnitude), so the head learns deviation **magnitude**, not direction.
At inference the σ-rescaled output is:

```
predicted forward |deviation|  =  (trailing-vol baseline σ)  ×  (model's |m_z| skill)
```

This is exactly the quantity `phase6/anomaly_eval.py` pits against the naive trailing-vol
(`Residual_Sigma`) baseline. **Success criterion:** magnitude ROC-AUC **lift over the vol
baseline turns positive** (currently −0.05..−0.13 for the pre-anomaly checkpoint).

---

## Loss Function

Source: [phase4/loss.py](src/phase4/loss.py) `VectorTrendLoss`; weights from
[phase5/config.py](src/phase5/config.py). All scale-sensitive terms operate in Z-score space
(prediction divided by σ before comparison) so gradient magnitudes are O(1) across calm and
volatile regimes.

### Active components (Rank-IC hybrid engine)

| Component | λ | What it measures | Role under `abs_target=True` |
|-----------|-----|-----------------|------------------------------|
| **L_rank_ic** | **1.5** | Differentiable Spearman rank-IC on the 5d head | **Primary** — trains the cross-sectional ordering of anomaly magnitudes |
| **L_hard** | 0.8 | Huber on the extreme movers | Mines the **top-2k largest magnitudes** (the actual anomalies); no bottom-k mining |
| **L_ccc** | 0.3 | Concordance Correlation Coefficient | Calibrates predicted magnitude to realized magnitude (bias + scale + correlation) |
| **L_dist** | 0.1 | Huber on the single 5d head | Minimal magnitude anchor (demoted from dominant) |

These were re-weighted to resolve the prior Huber↔CCC gradient war: Huber demoted 1.0→0.1,
rank-IC promoted 0→1.5, CCC trimmed 1.0→0.3, hard-mining raised 0.5→0.8. With `abs_target=True`
all four active terms pull the same direction: predict large values for anomalous assets.

**L_hard anomaly mode:** when `abs_target=True`, the full 2k mining budget goes to the
**top-2k largest-magnitude** movers. Signed mode (`abs_target=False`) instead mines k top
winners + k bottom losers. With all-positive targets, bottom-k would land on the quietest
assets (|dev|≈0) and waste λ_hard gradient — hence top-only.

### Off-by-default components (λ=0)

| Component | Why off |
|-----------|---------|
| **L_regime** | MoE expert specialisation — no MoE in current architecture (self-disables when `all_expert_preds`/`gamma` are `None`) |
| **L_diversity** | MoE load-balancing — no MoE |
| **L_trend** | Cosine similarity — degenerate for a 1-D single-head prediction |
| **L_var** | Cross-section spread — subsumed by CCC |
| **L_ic** | Pearson-IC rewarded the magnitude signal that inverted OOS (RunC −1.77) |

---

## Full Pipeline Summary

```
Phase 3 backbone output
  context: (B, N, 80)   per-asset situation report (5 future tokens × 16 dims)

Phase 4: Single-MLP Prediction Head  (n_experts = 1)
  head(context)            → z-score prediction (B, N, 1)
  prediction = z × sigma   → (B, 1, N)   5d cumulative deviation MAGNITUDE
                             σ = Residual_Sigma × √H

Target (dataset, abs_target=True):
  |cumsum(forward 5d residual deviation)|   → magnitude, scored slot = [-1]

Loss (Z-score space):
  1.5·L_rank_ic + 0.8·L_hard + 0.3·L_ccc + 0.1·L_dist   (rest = 0)

Scored by:
  phase6/anomaly_eval.py  — magnitude ROC-AUC LIFT over trailing-vol baseline
  (NOT Sharpe / backtest)
```

---

## Legacy: Mixture-of-Experts (retained in code, disabled)

The components below are **inactive** in the deployed configuration (`n_experts=1`). They are
documented for traceability and remain in the codebase for backward-compat checkpoint loading;
[model.py](src/model.py) builds them only when `n_experts > 1`.

### HMM Regime Detector

A separate 3-state Gaussian HMM is fitted per ticker (Baum-Welch EM, diagonal covariance).
States are sorted by mean return so semantics are fixed — state 0 = Bull (highest mean),
1 = Bear (middle), 2 = Crisis (lowest). At inference it produces a posterior
γ = [P(Bull), P(Bear), P(Crisis)]; tickers with < 100 observations fall back to a uniform
prior. The HMMs are not differentiable and not part of the gradient graph. Source:
[hmm_regime.py](src/phase4/hmm_regime.py).

### MoE Gate (Sigmoid, not Softmax)

The `MoEGate` ([moe_gate.py](src/phase4/moe_gate.py)) uses **sigmoid** activation so experts
do not compete for probability mass — every expert always contributes and gets gradients,
making expert starvation impossible by design. Gate input concatenates context (160 in the
gate's default config), σ, and the HMM posteriors γ, passed through a `Linear → LayerNorm →
GELU → Linear` MLP. Output `gate_probs (B, N, n_experts)` are normalized to sum to 1 before
weighting the experts.

### Hurst Router

`HurstRouter` adds a zero-initialised, learned **additive logit bias** keyed on `H − 0.5`
(trending H>0.5 vs mean-reverting H<0.5), shifting routing without disturbing the
context/σ/γ gate. Starts neutral; the model learns the routing from data.

### Two-Stage Expert Dropout (training only)

Each `(B, N)` position has probability `expert_dropout` of dropping exactly **one** expert
(its logit set to −∞ before the sigmoid). Stage 1: a single coin flip decides whether dropout
happens; Stage 2: one expert index is drawn to drop. The two-stage design prevents all experts
being dropped at once (which would NaN after normalization). Disabled at inference.

### L_regime (MoE specialisation)

When experts and γ are present, L_regime weights expert k's squared error by γ[k], softly
encouraging expert k to specialise on regime k. Off (λ=0) in the single-MLP configuration.
