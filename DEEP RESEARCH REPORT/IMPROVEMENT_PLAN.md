# Architecture Improvement Plan (from DEEP RESEARCH REPORT)

> ## ⚠️ STATUS (updated 2026-06-14): SUPERSEDED by the Direction-B anomaly pivot
>
> This plan was written for the **trading thesis** (convert residual-reversion Rank-IC into
> portfolio P&L, OOS Sharpe 0.22 → 1.5). That thesis is **exhausted**: the A7b λ-sweep proved
> no static (residual + λ·drift) combination is tradeable at this horizon/universe ("valley of
> death"; net hedged Sharpe negative at every λ). The project has pivoted to **Direction B —
> panel anomaly detection** (predict |idiosyncratic deviation| magnitude; beat the trailing-vol
> baseline), scored by `src/phase6/anomaly_eval.py`, not by Sharpe.
>
> **Implementation status of the three steps below:**
> | Step | Status |
> |---|---|
> | **Step 1 — Data layer** | ✅ **DONE (2026-06-11).** All 5 parquets regenerated: `causal_factor=True`, `ROLLING_WINDOW=30`, `Wavelet_HF_Norm` (cD1) present, 16 columns. **No further regeneration needed for the anomaly retrain** — it reuses the existing `Residual`/`Residual_Sigma` columns. |
> | **Step 2 — Training** | ⚙️ **CODE DONE; retrain pending.** `forecast_horizon=5`, `embargo_days=5`, rank-IC loss pivot, 6th channel + `SequentialBootstrapSampler` all live. **Anomaly amendment:** `target_column="Residual"`, `abs_target=True` (the `abs()` is applied in-dataset, not in the parquet). |
> | **Step 3 — Portfolio** | ✅ Code done (KalmanBeta + dual-beta neutralization). Note: anomaly eval is trading-free, so Phase-6 portfolio execution is no longer the deliverable. |
>
> **THE ONLY REMAINING ACTION:** GPU retrain the 5 folds with the anomaly config, then
> `python -m src.phase6.anomaly_eval --data <sector> --infer` (abs-truth is now the default).
> Success = magnitude ROC-AUC **lift over the naive-vol baseline turns positive** (currently
> −0.05..−0.13 for the pre-anomaly checkpoint). See `memory/project_current_state.md` (2026-06-14)
> for the live state. The detailed sections below are retained as research traceability only.

---

## Source Material
All changes below are directly mandated by the research files in `DEEP RESEARCH REPORT/`:

| Research File | Core Finding | Step Addressed |
|---|---|---|
| `00_intro.md` | OOS Sharpe 0.22 vs 1.5 target; naive baseline beats model (Sharpe 0.40) | All steps |
| `01_horizon_mismatch.md` | 40-day horizon outlives alpha decay (3-10d actionable window); overlapping tranches dilute Kelly bets | Step 2 (horizon), Step 3 (tranches) |
| `02_beta_drift.md` | 60d OLS beta drifts under asymmetric compounding; static estimate cannot track regime breaks | Step 3 (Kalman hedge) |
| `03_rmt_factor_isolation.md` | `causal_factor=False` default strips day-t factor noise using day-t data → untradeable look-ahead leak | Step 1 (causal fix) |
| `04_execution_friction.md` | Confidence gate (pred_spread deadband) is already the right approach; keep and tune it | No new code — existing gate retained |
| `05_information_leakage.md` | Overlapping 40-day labels share 39/40 target days; random batching multiplies macro moves → overconfidence | Step 2 (sequential bootstrapping) |
| `06_loss_function_conflict.md` | Huber↔CCC gradient war destabilizes MoE routing; train/serve scaling skew (~6.3×); pivot to rank-IC engine | Step 2 (loss weights), Step 2 (scaling — already fixed) |
| `07_architectural_audit.md` | 180-day Z-score smoothing + missing cD1 blinds ALiBi to 1-2d idiosyncratic shocks; synthesis roadmap | Step 1 (cD1 + window compression) |

---

## Context

Out-of-sample backtesting shows Sharpe 0.22 vs the 1.5 target. The model has genuine signal (Rank-IC up to 0.49 per `00_intro.md`) but cannot convert it to P&L due to five structural problems diagnosed across `01–07` above. One item is already patched (`06_loss_function_conflict.md` §Train/Serve Scaling — `cumulative_target=True` confirmed in `inference.py`). The remediation is organized into three sequential steps: data foundation → training overhaul → portfolio upgrade.

---

## Step 1 — Data Layer Overhaul
**Research authority:** `03_rmt_factor_isolation.md` (causal integrity), `07_architectural_audit.md` (cD1 + Z-score compression)
**Phase:** 2 only — parquet regeneration, no retraining
**Goal:** Seal the look-ahead leak in the residual target; restore the 1-2 day high-frequency feature the ALiBi transformer needs; compress Z-score windows so the model reacts to acute shocks.

### Changes

**`src/phase2/config.py`**
- `causal_factor = False → True` (**CRITICAL** — per `03_rmt_factor_isolation.md`: currently the default leaks contemporaneous day-t factor loadings into day-t residuals, artificially inflating Rank-IC and making the target untradeable at live inference)
- `ROLLING_WINDOW: 180 → 30` (per `07_architectural_audit.md`: compress return/volume Z-score lookbacks to capture acute volatility regime shifts)

**`src/phase2/wavelet_calculator.py`**
- Per `07_architectural_audit.md`: reintroduce the cD1 band (1-2 day high-frequency detail, coeffs index 3). The comment at line 53 reads "Excludes cD1 (noise level) deliberately" — this exclusion is what blinds sparse ALiBi attention to the idiosyncratic price shocks it is designed to exploit
- Update both `_dwt_bands` and `_causal_bands` to return a 4-tuple `(trend, medium, short, hf)` instead of 3-tuple
- Update `calculate_wavelet_features` to output a new `Wavelet_HF_Norm` column
- Compress `_ROLL_WINDOW` constant (wavelet band normalization) from 180 → 30 days

**Phase 2 pipeline execution**
- Re-run Phase 2 for all 4 sectors (semiconductors, regional_banks, defense, grid)

### Verification
- Confirm `causal_guard.py` assertion passes on new parquets
- Spot-check `Wavelet_HF_Norm` column present
- Run quick Rank-IC diagnostic: IC drop from ~0.49 to lower is expected and correct (removes the leak)

---

## Step 2 — Training Overhaul
**Research authority:** `01_horizon_mismatch.md` (horizon + tranches), `05_information_leakage.md` (sequential bootstrapping), `06_loss_function_conflict.md` (loss pivot)
**Phase:** 5 full retrain
**Goal:** Align prediction horizon with the 3-10d actionable window, break overlapping-label overconfidence, and switch the loss to a rank-IC engine that monetizes tails.

### Changes

**`src/phase5/config.py`**
- `forecast_horizon: 40 → 5` (per `01_horizon_mismatch.md`)
- `embargo_days: 40 → 5` (embargo must equal forecast_horizon)
- Loss weight pivot — **Rank-IC Hybrid Engine** (per `06_loss_function_conflict.md`):
  - `lambda_dist: 1.0 → 0.1` (minimal Huber; no longer dominant)
  - `lambda_rank_ic: 0.0 → 1.5` (enable differentiable Spearman rank-IC — already implemented in `src/phase4/loss.py`, just needs activating)
  - `lambda_ccc: 1.0 → 0.3` (retain calibration for Kelly sizing; resolves Huber↔CCC gradient conflict)
  - `lambda_hard: 0.5 → 0.8` (raise tail focus)
  - `lambda_regime: 0.3` (unchanged)

**`src/phase5/dataset.py`**
- Add `Wavelet_HF_Norm` as 6th input channel: load `self.wavelet_hf` in `__init__`, include in `np.stack(...)` in `__getitem__` → features `(T, N, 5 → 6)`
- Add `SequentialBootstrapSampler` class (per `05_information_leakage.md`): replaces `torch.randperm` within-sector shuffle in `SectorStratifiedSampler._build_batches`. Maintains a per-sample uniqueness score tracking overlap of each sample's target window with already-drawn samples; probability of next draw ∝ inverse accumulated overlap count

**Retrain**
- Full 5-fold walk-forward on all sectors with new config and Step 1 parquets

### Verification
- `l_rank_ic` is dominant loss term and does not collapse to NaN
- Val Rank-IC at 5d horizon: 0.15–0.30 is strong
- Total-return Sharpe substantially above current −0.5

---

## Step 3 — Portfolio Execution Upgrade
**Research authority:** `02_beta_drift.md` (Kalman hedge), `01_horizon_mismatch.md` (abandon 40-day tranches)
**Phase:** 6 only — no retraining
**Goal:** Replace the drifting OLS beta hedge with a Kalman filter; retire the 40-day tranche structure.

### Changes

**New `src/phase6/kalman_hedge.py`**
- Per `02_beta_drift.md` §Remediation: implement `KalmanBeta` class:
  - State: `β_t = β_{t-1} + w_t`, `w_t ~ N(0, Q=1e-4)`
  - Observation: `r_i,t = α_i + β_t · r_mkt,t + ε_t`, `ε_t ~ N(0, R=1e-2)`
  - `fit(market_returns, asset_returns)` → `beta_filtered[t]` for every date
  - `neutralize(weights, beta_filtered)` → same residual logic as `portfolio.py:beta_neutralize` but uses Kalman beta

**`src/phase6/portfolio.py`**
- Import `KalmanBeta` from `kalman_hedge.py`
- Add `use_kalman: bool = False` to `beta_neutralize`; delegate to `KalmanBeta` when True
- Keep OLS path intact for backward compatibility

**`src/phase6/engine.py` + `main_backtest.py`**
- Per `01_horizon_mismatch.md`: update `apply_overlapping_tranches` to use `horizon=5`
- Add `--use-kalman-hedge` CLI flag
- Consider `apply_rebalance_schedule(horizon=1)` for daily rebalance with 5-day signal

### Verification
- Compare total-return Sharpe with/without Kalman flag
- Target: total-return Sharpe > 1.0 on ≥2 sectors, > 1.5 on best sector
- Inspect `beta_filtered` series for stability in crisis windows (2022)

---

## Execution Order

| Step | What changes | Trigger | Approx cost |
|------|-------------|---------|-------------|
| 1 | Phase 2 parquets only | Immediately; CPU only | ~30 min/sector |
| 2 | Phase 5 full retrain | After Step 1 parquets | GPU training run |
| 3 | Phase 6 backtest layer | After Step 2 checkpoint | Minutes; pure Python |

`04_execution_friction.md` confirms the Confidence Gate (existing `pred_spread` deadband in `signal_generator.py`) is already the correct execution filter — no changes needed there.

## Critical Files Summary

| File | Step | Key Change |
|------|------|-----------|
| `src/phase2/config.py` | 1 | `causal_factor=True`, `ROLLING_WINDOW=30` |
| `src/phase2/wavelet_calculator.py` | 1 | Add cD1 4th band, compress `_ROLL_WINDOW` |
| `src/phase5/config.py` | 2 | `forecast_horizon=5`, `embargo_days=5`, loss pivot |
| `src/phase5/dataset.py` | 2 | 6th input channel (cD1), `SequentialBootstrapSampler` |
| `src/phase6/kalman_hedge.py` | 3 | New file — `KalmanBeta` class |
| `src/phase6/portfolio.py` | 3 | Add `use_kalman` path to `beta_neutralize` |
| `src/phase6/engine.py` + `main_backtest.py` | 3 | `horizon=5`, `--use-kalman-hedge` flag |
