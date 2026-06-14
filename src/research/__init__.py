"""
Phase 0 research / diagnostics package.

Read-only consumers of the existing pipeline artefacts (Processed_Features.parquet,
Predictions.parquet) plus self-contained statistical tooling. Nothing here trains
a model or mutates pipeline state — these modules exist to *measure* whether a
tradeable signal exists before any expensive retrain or universe rebuild.

Modules:
    deflated_sharpe   — Probabilistic / Deflated Sharpe Ratio (Bailey & Lopez de Prado)
    ic_stats          — per-day IC series, IC t-statistic and stability
    universe_coherence— per-asset/-class factor R^2, OU mean-reversion speed, subset IC
"""
