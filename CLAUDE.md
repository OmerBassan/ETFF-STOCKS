# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

A **panel anomaly-detection system** over a universe of ETFs/stocks grouped into sectors. The model predicts the **magnitude of the idiosyncratic deviation** (`|Residual|`) of each asset — the part of its move *not* explained by the market (SPY) and the dominant RMT-cleaned PCA eigenportfolios (Avellaneda–Lee residual). It is scored as a spatio-temporal anomaly detector via **ROC-AUC lift over a trailing-volatility baseline**, *not* by P&L or Sharpe.

Critical context for reasoning about the code (see `spec_files/THESIS.md`, `RESEARCH_NOTES.md`, `TRAINING_PAINPOINTS.md`):
- The original market-neutral **trading thesis is exhausted** (OOS Sharpe ~0.22, no tradeable λ-combination found). The project pivoted to "Direction B": predict `|Residual|`, score as an anomaly ranker. P&L/backtest code in `phase6` (`main_backtest*.py`, `portfolio*.py`, Kelly/Kalman/factor-hedge) is retained for **historical reproducibility only** — do not treat it as the live objective.
- Training is currently a **single-sector transductive PoC on `semiconductors` (SOXX)**; multi-sector "houses" were rejected for the PoC.

## Environment & commands

There is no build system, packaging, or lint config — it's a plain Python package run via `python -m`. Always run from the repo root so the `src.*` / `phaseN.*` imports resolve.

```bash
pip install -r requirements.txt          # torch>=2.0, pandas, pyarrow, yfinance, PyWavelets, hmmlearn, ...
```

### The pipeline (phases run in order)

```bash
# Phase 1 — raw market data ingestion (per sector; incremental)
python -m src.phase1.main --sector semiconductors

# Phase 2 — feature engineering + causal residual targets. ALWAYS pass --causal.
python -m src.phase2.main --sector semiconductors --causal

# Convenience: Phase 1 (incremental) + Phase 2 (--causal) for sectors at once
python -m src.refresh_sector_data --sectors semiconductors grid
python -m src.refresh_sector_data --phase2-only       # recompute features only

# Phase 5 — training. CONFIG-DRIVEN: edit src/phase5/config.py (TrainingConfig),
# main_train.py takes no CLI args.
python -m src.phase5.main_train

# Phase 6 — anomaly evaluation (the real success metric)
python -m src.phase6.anomaly_eval --data data/output/Processed_Features_semiconductors.parquet --infer
python -m src.phase6.anomaly_eval                      # use precomputed Predictions parquet
```

### Tests

`pytest` is used but there is no config file; tests insert `src/` onto `sys.path` themselves.

```bash
pytest                                   # full suite (tests/)
pytest tests/test_anomaly_metrics.py     # one file
pytest tests/test_anomaly_metrics.py::test_name -q   # one test
```

Tests are **behavioral correctness checks**, often named after the property they pin down (`test_purged_splitter`, `test_nan_aware`, `test_residual_target`, `test_causal`, `test_ortho_flaw`). When you change feature construction, the splitter, the loss, or metrics, the matching test is the spec.

## Architecture

Data flows through numbered phase packages under `src/`. Each phase has a `main.py`/entry point and a `config.py`; later phases import the trained backbone from `model.py`.

- **`src/phase1`** — Data ingestion. `data_fetcher.py` (yfinance), `sanity_checks.py`, `storage.py`. Universe CSVs live in `data/input/sector_stocks/<sector>.csv` (only a `ticker` column is required). Output: `data/output/Raw_Market_Data_<sector>.parquet`.
- **`src/phase2`** — Feature engineering & the causal factor model. `factor_model.py` builds the Avellaneda–Lee residual (SPY market factor + RMT/Marchenko–Pastur-selected eigenportfolios via `phase3/rmt_filter.py`); `normalizer.py` (rolling z-score), `wavelet_calculator.py`, `hurst_calculator.py`. Output: `data/output/Processed_Features_<sector>.parquet` with causal `Residual`/`Residual_Sigma` + 16 feature columns.
- **`src/phase3`** — Backbone. Temporal **ALiBi** attention (`temporal_attention.py`, recency bias, no positional encoding), **spatial** cross-asset attention (`spatial_attention.py`), learnable per-asset **identity embedding** (`asset_embedding.py`), and `context_aggregator.py`.
- **`src/phase4`** — MoE head. Volatility-conditioned `moe_gate.py` (top-2 routing), `experts.py` (experts are blind to raw σ; gate handles scaling via `rescale_predictions`), `loss.py` (the anomaly hybrid loss), plus HMM/regime proxies.
- **`src/phase5`** — Training engine. `config.py` (`TrainingConfig` — the single source of truth for horizon/target/sector), `dataset.py` (Purged walk-forward splitters + the `abs_target` transform), `engine.py` (epoch loop, σ z-scoring), `metrics.py`, `main_train.py`.
- **`src/phase6`** — Inference + evaluation. **`anomaly_eval.py` is the main entry point**; `anomaly_metrics.py` (ROC-AUC, PR-AUC, Precision@K, regime-IC), `baseline.py` (trailing-vol baseline), `causal_guard.py` (leak detection). The `main_backtest*.py` / `portfolio*.py` files are the retired P&L path.
- **`src/model.py`** — `ETFForecaster`, wires phase3 backbone → phase4 MoE engine (~59K params, 180-day window, T+5 horizon).
- **`src/colab_utils`**, `scripts/`, `notebooks/train_colab.ipynb` — Colab/Drive training helpers, diagnostics (`scripts/diag_*.py`), and result summaries.

### Key invariants

- **`TrainingConfig` in `src/phase5/config.py` is the control panel.** It carries heavily-annotated history of pivots (horizon 40→5, `cumulative_target`, `abs_target`, `target_column="Residual"`). Read its comments before changing training behavior — several "obvious" settings were deliberately reverted.
- **Causality is sacred.** Residual targets are built causally in Phase 2 (`--causal`); the `abs()` anomaly transform is applied in-dataset (`dataset.py` `abs_target`), **never** baked into the parquet. Use the purged/embargoed walk-forward splitters (5-fold, 5-day embargo) — never a plain split.
- **Do not regenerate the pre-built sector parquets** unless explicitly asked; the causal construction is finalized. Regenerate via `src.refresh_sector_data` only.
- Reference specs in `spec_files/` (`THESIS.md`, `DATA.md`, `FEATURE_ENGINEERING.md`, `BACKBONE.md`, `MLP.md`, `TRAIN.md`, `Backtest.md`) describe intended design; `DEEP RESEARCH REPORT/` and `TRAINING_PAINPOINTS.md` record diagnosed failures and the improvement plan.
