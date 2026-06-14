# CLAUDE.md — Project Guidelines

## Current Focus (as of 2026-06-14)

**Direction B — panel anomaly detection.** The trading thesis (convert residual-reversion
Rank-IC into portfolio P&L, OOS Sharpe 0.22 → 1.5) is **exhausted**: the A7b λ-sweep proved
no static (residual + λ·drift) combination is tradeable at this horizon/universe ("valley of
death"). The model is now reframed to predict the **magnitude of idiosyncratic deviation**
(`target_column="Residual"`, `abs_target=True`) and is scored as an anomaly detector by
`src/phase6/anomaly_eval.py` — **not** by Sharpe.

**Success criterion:** magnitude ROC-AUC **lift over the naive trailing-vol baseline turns
positive** (currently −0.05..−0.13 for the pre-anomaly checkpoint). If it stays ≤0 after a
retrain *for this objective*, the architecture genuinely can't beat trailing vol on equities
→ change domain (high-SNR grid/telemetry) or stop. Do NOT revert to backtest/hyperparam tuning.

**Status:** all code shipped, CPU-smoked, tested. **The only remaining action is the GPU
retrain** (5 folds, anomaly config), then per sector:
`python -m src.phase6.anomaly_eval --data <sector> --infer` (abs-truth is the default).

- **Parquets: DONE — do NOT regenerate.** All 5 sector parquets already carry causal
  `Residual`/`Residual_Sigma` + `Wavelet_HF_Norm` (16 cols). The anomaly `abs()` is applied
  in-dataset ([dataset.py](src/phase5/dataset.py) `abs_target`), never in the parquet.
- **Loss:** `lambda_rank_ic=1.5` (primary), `lambda_hard=0.8`, `lambda_ccc=0.3`,
  `lambda_dist=0.1`; `forecast_horizon=5`, `embargo_days=5`. With `abs_target=True` the
  `L_hard` term mines only the top-magnitude anomalies (no wasted budget on quiet assets).

**Live state of record:** `memory/project_current_state.md` (2026-06-14 entry).
**Superseded plan (research traceability only):** [IMPROVEMENT_PLAN.md](IMPROVEMENT_PLAN.md)
carries a SUPERSEDED banner. **Research basis:** [DEEP RESEARCH REPORT/](DEEP RESEARCH REPORT/).

---

## Training Painpoints

Whenever a training issue is observed (bad metrics, signal inversion, loss collapse, routing failure, etc.), **log it in [TRAINING_PAINPOINTS.md](TRAINING_PAINPOINTS.md)** with:

- Fold and epoch number
- The relevant metric snapshot (copy from training output)
- Root cause hypothesis
- Suggested fix

This file is the primary record for improving future training runs. Do not let painpoints go undocumented — they accumulate into the next architectural iteration.
