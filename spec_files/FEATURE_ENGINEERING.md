# FEATURE_ENGINEERING.md — Data Processing & Feature Engineering

## Overview

Phase 2 takes the raw OHLCV Parquet produced by Phase 1 and transforms it into a fully-processed, model-ready feature matrix. Every operation is **causal** — feature values at day `t` depend only on data through day `t`, never future data. The output is a single Parquet with the same `(Date, Ticker)` multi-index and **16 named columns** ready for the training pipeline.

> **Anomaly-detection reframe (as of 2026-06-14).** The project's objective has moved
> from residual-reversion *trading* to **idiosyncratic-deviation anomaly detection**. This
> does **not** change Phase 2's output — the same 16 columns are still written. What
> changed is *downstream*: the training dataset reads the `Residual` column and applies
> `abs()` in-memory (`abs_target=True`, see [§ How the parquet feeds the model](#how-the-parquet-feeds-the-model-and-the-anomaly-objective)),
> so the model predicts deviation **magnitude** rather than signed direction. **No `abs()`
> is ever baked into the parquet.** The `Hedged_Return` columns from the earlier Phase-B
> trading direction remain in the schema but are not the active target. See
> [§ How the parquet feeds the model](#how-the-parquet-feeds-the-model-and-the-anomaly-objective).

**Parquets are already generated for all 5 sectors (16 cols each) and should NOT be
regenerated** — see CLAUDE.md. The notes below document how they were built.

**Invocation:**

```bash
python -m src.phase2.main --sector semiconductors [--causal] [--window 60]
```

`--sector` is required (mirrors Phase 1). `--window` overrides the rolling OLS window. The
look-ahead-free residual target is **now the default** (`config.causal_factor = True`); the
`--causal` flag is retained but redundant for production runs.

---

## Input

```text
data/output/Raw_Market_Data_<sector>.parquet
```

Multi-index `(Date, Ticker)`, columns: `Open`, `Close`, `Adj_Close`, `Volume`. Rectangular panel — all tickers on all NYSE business days, `NaN` where a stock wasn't trading yet.

---

## Processing Steps

The pipeline runs six logical stages in sequence.

### 1. Log Returns & Volume Changes

Two raw signals are computed from the price panel:

- **Log return** — `r(t,i) = ln(P_adj(t,i)) − ln(P_adj(t−1,i))`. Log returns are additive over time, bounded from below (unlike simple returns), and approximately normally distributed for daily equity data.

- **Log volume change** — `v(t,i) = ln(V(t,i)) − ln(V(t−1,i))`. Zero or missing volume (OTC names, non-trading days) is treated as neutral and zero-filled.

### 2. Rolling Z-Score Normalization

Both signals are normalized using a **masked rolling Z-score** over a **30-day** trailing window (minimum 15 valid days):

```
z(t,i) = clip( (x(t,i) − μ_rolling(t,i)) / σ_rolling(t,i),  ±4σ )
```

> The window was compressed 180 → 30 (and min-periods 90 → 15) per IMPROVEMENT_PLAN
> Step 1 so the Z-scores **react to acute volatility-regime shifts** instead of smoothing
> them out over a half-year lookback — the deviation-magnitude objective depends on the
> normalization tracking regime, not averaging it away.

The rolling statistics are computed using only valid (non-NaN) observations — early-IPO assets with sparse history are not penalized by artificially padded windows. `NaN` values after normalization are zero-filled for tensor compatibility. The rolling standard deviation `σ` is also saved as its own column (`Sigma`) — it carries regime information (high Sigma = high-volatility regime). It is fed to the model as the MoE gate's raw-volatility regime input (`sigma_gate`). The single-MLP head used for the Phase-B / anomaly retrain (`n_experts=1`) bypasses the gate (`self.gate = None`), but the column is retained as a regime descriptor.

### 3. Wavelet Frequency Decomposition

A 3-level Discrete Wavelet Transform (DWT) using the **Daubechies-4 (db4)** wavelet decomposes the return series into **four** frequency bands:

| Band | Coefficient | Horizon | Interpretation |
|------|-------------|---------|----------------|
| Trend | cA3 | ~weeks–months | Macro drift |
| Medium | cD3 | ~1–2 weeks | Intermediate cycles |
| Short | cD2 | ~2–5 days | Short-term reversals |
| **HF** | **cD1** | **~1–2 days** | **High-frequency idiosyncratic shocks** |

> **cD1 is no longer excluded.** It was previously dropped as "1-day noise", but per
> IMPROVEMENT_PLAN Step 1 that exclusion is exactly what blinded the sparse ALiBi attention
> to the acute idiosyncratic price shocks it is built to exploit — precisely the events the
> anomaly objective targets. cD1 is now emitted as `Wavelet_HF_Norm` and threaded in as the
> model's 6th input channel.

**Causality fix:** A standard DWT applied to the full series is non-causal — at day `t` the reconstructed band value depends on filter taps that reach forward into `t+1, t+2, ...` (up to ~20 days forward for db4 level 3). This leaks future returns into the feature used at the edge of the training window. The pipeline uses a **causal trailing-window DWT** by default: for each day `t`, the DWT runs on only the trailing 180-day window ending at `t`, and only the last reconstructed sample is kept. Each band is then rolling Z-scored (**30-day** window, ±4 clip).

### 4. Rolling Hurst Exponent

The **Hurst exponent** `H` is computed per asset over a 180-day rolling window using **R/S analysis** (rescaled range):

```
H = log(R/S) / log(N)
```

where `R` is the range of the cumulative mean-adjusted deviation and `S` is the standard deviation of the window.

- `H > 0.5` → trending (momentum / persistent)
- `H < 0.5` → mean-reverting (anti-persistent)
- `H ≈ 0.5` → random walk

Assets with insufficient history (< 90 days) are assigned `H = 0.5` as a neutral prior. The Hurst exponent gives the model a regime descriptor per asset: a stock with `H = 0.35` is strongly mean-reverting and the model can weight the residual signal more aggressively for it.

### 5. Factor Model — Avellaneda–Lee Residuals

This is the core signal construction step. For each asset, the component of its return **explained by common factors** is removed, leaving only the idiosyncratic residual `e(t,i)`. This residual is the actual target the model learns to forecast.

The default method is **SPY-anchored RMT eigenportfolio regression** (the Avellaneda–Lee headline method):

**Stage A — strip the market:**

```
r_i(t) = α_i + β_i · r_SPY(t) + u_i(t)
```

Run as rolling OLS over a trailing 60-day window. `u_i` is the market-neutral return.

**Stage B — RMT-cleaned PCA factors:**

PCA is run on the cross-section of standardized `u_i` values across all fully-observed assets in the window. The **Marchenko–Pastur bound** `λ+ = (1 + √(N/T))²` separates signal eigenvalues from sampling noise. Only eigenvalues above this bound are kept (up to `k_max = 8`). The resulting eigenvectors define sector rotation factors `g_j(t)` that capture within-sector co-movement after the market is removed.

**Stage C — strip the eigen factors:**

```
u_i(t) = Σ_j β_ij · g_j(t) + e_i(t)
```

The residual `e_i(t)` is the part of the return unexplained by both the market and all significant cross-asset factor rotations. This is the cleanest available measure of asset-specific dislocation.

**Causal mode (now the default):** The OLS loadings `(α, β)` are fit on `[t−window, t−1]` and applied to the contemporaneous factors at `t` — no day-t look-ahead. This is the honest, tradeable residual target. `config.causal_factor` defaults to `True` (flipped per IMPROVEMENT_PLAN Step 1 — the old contemporaneous-beta residual was an untradeable look-ahead leak that inflated Rank-IC); the legacy in-window fit is reachable only by setting that flag `False`.

**Three factor methods are available** (for ablation):

| Method | Factors used | Use case |
|--------|-------------|----------|
| `eigen` (default) | SPY + RMT eigenportfolios | Production |
| `sector` | SPY + equal-weight sector peers | Ablation / simpler baseline |
| `market` | SPY only | Single-factor baseline |

### 6. Residual Normalization & Shock Flag

The raw residual is z-scored by its own rolling standard deviation (no mean subtraction — residuals are zero-mean by construction as OLS residuals):

```
Residual_Normalized(t,i) = clip( e(t,i) / σ_resid(t,i),  ±5σ )
```

A binary **shock flag** is also computed:

```
Shock_Resid(t,i) = 1  if |Residual_Normalized(t,i)| ≥ 2
```

A shock flag of 1 means the asset is at least 2 standard deviations from its factor-predicted return — a meaningful cross-sectional dislocation event.

### 7. Drift-Inclusive Hedged Return (`Hedged_Return`)

Alongside the Avellaneda–Lee `Residual`, the factor model emits a second target via the
same `compute_residuals(..., return_hedged=True)` call: the **drift-inclusive hedged
return**

```
Hedged_Return(t,i) = r_i(t) − Σ_j β_ij · f_j(t)   =   Residual(t,i) + (α_i + drift)
```

Only the **factor exposure** `β·f` is removed; the asset's own intercept/drift is kept in
the target (the residual additionally subtracts the rolling intercept). This column was
introduced for the Phase-B *trading* direction after the A4/A7 autopsy showed the residual's
subtracted drift is a structurally-short, unhedgeable position. Its raw value and a rolling
σ (`Hedged_Return_Sigma`, same factor-window scale as `Residual_Sigma`) are written; the
rolling mean is **not** subtracted (the drift must stay in the target).

> **Status under the anomaly reframe:** `Hedged_Return` is retained in the schema for
> traceability but is **not** the active target. The anomaly objective predicts the
> magnitude of the pure idiosyncratic deviation, so the live target is `Residual` with
> `abs_target=True` (`Hedged_Return` mixes in directional drift and is not a clean
> anomaly signal). See [§ How the parquet feeds the model](#how-the-parquet-feeds-the-model-and-the-anomaly-objective).

### 8. Attention Mask

A binary mask `M(t,i) = 1` where the asset has valid data at `t`, `0` where it is `NaN` (pre-IPO, halted). The mask is passed to the transformer attention mechanism so padded positions are ignored and do not contaminate cross-asset attention.

---

## Output

```text
data/output/Processed_Features_<sector>.parquet
```

Multi-index `(Date, Ticker)`. Shape: `(T × N, 16)` where `T` is the number of trading days and `N` is the number of assets in the sector (including SPY).

| Column | Type | Range | Description |
|--------|------|-------|-------------|
| `Return` | float | unbounded, NaN preserved | Raw log return |
| `Return_Normalized` | float | ≈ [−4, 4], NaN→0 | Z-scored return (30d window) |
| `Volume_Normalized` | float | ≈ [−4, 4], NaN→0 | Z-scored log volume change (30d window) |
| `Wavelet_Trend_Norm` | float | ≈ [−4, 4] | DWT cA3 band, Z-scored |
| `Wavelet_Medium_Norm` | float | ≈ [−4, 4] | DWT cD3 band, Z-scored |
| `Wavelet_Short_Norm` | float | ≈ [−4, 4] | DWT cD2 band, Z-scored |
| `Wavelet_HF_Norm` | float | ≈ [−4, 4] | DWT cD1 band (1–2d HF shocks), Z-scored — **6th input channel** |
| `Hurst` | float | [0, 1] | Rolling R/S Hurst exponent |
| `Mask` | int | {0, 1} | Attention mask (1=valid) |
| `Sigma` | float | > 0 | Rolling return std (regime descriptor) |
| `Residual` | float | unbounded, NaN in warm-up | Raw factor-model residual — **active anomaly target (via `abs()`)** |
| `Residual_Sigma` | float | > 0 | Rolling std of residual (loss/rescale scale) |
| `Residual_Normalized` | float | ≈ [−5, 5], NaN→0 | Residual / Residual_Sigma, clipped — **5th input channel** |
| `Shock_Resid` | int | {0, 1} | 1 if \|Residual_Normalized\| ≥ 2 |
| `Hedged_Return` | float | unbounded, NaN in warm-up | Drift-inclusive hedged return `r − β·f` (Phase-B target, inactive) |
| `Hedged_Return_Sigma` | float | > 0 | Rolling std of `Hedged_Return` |

The first ~`FACTOR_WINDOW` rows per ticker are NaN for the residual/hedged columns (warm-up period for the rolling OLS window — 60 days in sector mode, 180 in ETF mode). All NaN positions are masked by `Mask=0` and zero-filled in normalized columns so tensors are contiguous.

### How the parquet feeds the model and the anomaly objective

Of the 16 columns, the training dataset ([dataset.py](../src/phase5/dataset.py)) consumes a fixed set:

- **6 input channels** stacked per timestep: `Wavelet_Trend_Norm`, `Wavelet_Medium_Norm`, `Wavelet_Short_Norm`, `Wavelet_HF_Norm`, `Volume_Normalized`, `Residual_Normalized`.
- **Gate/regime & loss-scale scalars:** `Sigma` (regime), `Hurst`, and `<target_column>_Sigma` (the loss z-scoring / output-rescale scale).
- **Target:** the raw `<target_column>` (default `Residual`).

**Anomaly objective (`abs_target=True`, the default in [phase5/config.py](../src/phase5/config.py)).** The dataset cumulates the H-day forward target, then applies `targets = |targets|` **in-memory** — never in the parquet. Because the loss computes `z_pred = pred / σ`, training happens in standardized-surprise space, so taking the absolute value of the cumulative deviation makes the model predict **deviation magnitude** `|m_z|` rather than signed direction. The σ-rescaled output is then `(vol-baseline σ) × (model's |m_z| skill)` — exactly the quantity scored against the trailing-vol baseline by [anomaly_eval.py](../src/phase6/anomaly_eval.py). `Hedged_Return` is selectable as `target_column` but is not the active anomaly target.

---

## Phase 2 Module Map

| File | Responsibility |
|------|---------------|
| `main.py` | Pipeline orchestrator — wires all stages, handles `--sector`/`--causal`/`--window` CLI args |
| `config.py` | All parameters and path derivation; `activate_sector()` switches the pipeline to sector mode |
| `feature_calculator.py` | Log returns, log volume changes, residual assembly |
| `normalizer.py` | Masked rolling Z-score, Sigma extraction, attention mask |
| `wavelet_calculator.py` | Causal trailing-window DWT (db4, level 3) → 4 bands incl. cD1 HF, band normalization |
| `hurst_calculator.py` | Rolling R/S Hurst exponent |
| `factor_model.py` | Avellaneda–Lee residual engine — eigen (RMT PCA), sector, and market methods; `return_hedged=True` also emits the drift-inclusive `Hedged_Return` |
