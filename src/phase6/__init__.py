"""
Phase 6: Event-Driven Backtesting & Evaluation (Statistical Arbitrage)

Translates the trained Spatio-Temporal MoE model's T+1 / T+5 forecasts into
market-neutral statistical-arbitrage signals, filtered to >2σ outlier events,
and evaluates them against HW1's business success criteria:

    1. Conditional predictive accuracy (beats naive mean-reversion baseline)
    2. Profitability / alpha       (Sharpe > 1.5, positive annualised return)
    3. Market neutrality           (Beta ≈ 0 vs the market proxy)
    4. Computational feasibility   (vectorised, seconds-scale backtest)

Pipeline:
    inference.py        checkpoint → per-date [pred_d1, pred_d5] DataFrame
    signal_generator.py predictions + shock events → cross-sectional alpha scores
    portfolio.py        alpha scores → dollar-neutral long/short target weights
    engine.py           weights + realised returns → daily PnL net of costs
    baseline.py         naive >2σ mean-reversion strategy (comparison)
    metrics.py          Sharpe, Beta, drawdown, turnover, hit-rate
    main_backtest.py    orchestrator
"""

from .config import BacktestConfig

__all__ = ["BacktestConfig"]
