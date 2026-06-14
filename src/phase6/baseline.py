"""
Phase 6: Naive Mean-Reversion Baseline

The benchmark the model must beat (HW1 §1.1 criterion 1): a memory-free
strategy that simply fades every >2σ shock — short what spiked up, buy what
crashed — with no learned spatial reaction. Comparing the model's Sharpe and
alpha against this isolates the value added by the Spatio-Temporal MoE.
"""

import pandas as pd

from .signal_generator import naive_reversion_alpha
from .portfolio import top_k_long_short
from .engine import run_backtest, BacktestResult


def run_naive_baseline(z_score: pd.DataFrame,
                       mask: pd.DataFrame,
                       asset_log_returns: pd.DataFrame,
                       market_log_returns: pd.Series,
                       cfg) -> BacktestResult:
    alpha = naive_reversion_alpha(z_score, mask, cfg.sigma_threshold)
    # No rebalance schedule: the naive strategy trades whenever shocks appear.
    # Applying a fixed 40-day cadence degenerates to zero on sectors where no
    # rebalance date coincides with bilateral (both-sided) shocks.
    weights = top_k_long_short(
        alpha,
        top_k=cfg.top_k,
        gross_exposure=cfg.gross_exposure,
        dollar_neutral=cfg.dollar_neutral,
    )
    return run_backtest(
        weights,
        asset_log_returns,
        market_log_returns=market_log_returns,
        transaction_cost_bps=cfg.transaction_cost_bps,
        annualization_factor=cfg.annualization_factor,
    )
