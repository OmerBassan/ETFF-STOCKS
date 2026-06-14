"""
Phase 6: Vectorised Backtest Engine

Given target weights (decided at date t) and realised asset returns, computes
the daily strategy PnL net of transaction costs.

Timing convention (no look-ahead):
    weights w_t are decided using information available at the close of day t.
    They earn the asset return realised over t → t+1.
    ⇒ strategy_return_{t+1} = Σ_i w_{t,i} · r_{t+1,i}
    Trading cost for establishing w_t is charged against the same period.
"""

from dataclasses import dataclass
import numpy as np
import pandas as pd

from . import metrics as M


@dataclass
class BacktestResult:
    daily_returns: pd.Series      # net daily strategy return
    gross_returns: pd.Series      # before costs
    turnover: pd.Series           # Σ|Δw| per rebalance
    weights: pd.DataFrame         # target weights (Date × Ticker)
    equity_curve: pd.Series       # cumulative (1+r).cumprod()
    summary: dict                 # metric bundle

    def __str__(self):
        lines = ["-- Backtest Summary --"]
        for k, v in self.summary.items():
            lines.append(f"  {k:>16}: {v:,.4f}" if isinstance(v, float) else f"  {k:>16}: {v}")
        return "\n".join(lines)


def log_to_simple(log_returns: pd.DataFrame) -> pd.DataFrame:
    """Convert log returns to simple returns for PnL accounting."""
    return np.expm1(log_returns)


def run_backtest(weights: pd.DataFrame,
                 asset_log_returns: pd.DataFrame,
                 market_log_returns: pd.Series = None,
                 transaction_cost_bps: float = 5.0,
                 annualization_factor: int = 252) -> BacktestResult:
    """
    Args:
        weights:           (Date × Ticker) target weights decided at each date.
        asset_log_returns: (Date × Ticker) realised daily LOG returns.
        market_log_returns:(Date,) market-proxy LOG returns for Beta/alpha.
        transaction_cost_bps: one-way cost per unit turnover, in bps.

    Returns:
        BacktestResult
    """
    # Align grids.
    weights, asset_log_returns = weights.align(asset_log_returns, join="inner")
    asset_ret = log_to_simple(asset_log_returns).fillna(0.0)

    # Realised return: yesterday's weights earn today's asset return.
    gross = (weights.shift(1) * asset_ret).sum(axis=1)

    # Turnover & cost charged when positions change.
    dw = (weights - weights.shift(1)).abs().sum(axis=1)
    cost = dw * (transaction_cost_bps / 1e4)
    net = gross - cost.shift(1).fillna(0.0)

    net = net.fillna(0.0)
    equity = (1.0 + net).cumprod()

    market_simple = None
    if market_log_returns is not None:
        market_simple = log_to_simple(market_log_returns).reindex(net.index)

    summary = M.summarize(
        net,
        market_returns=market_simple,
        turnover=dw,
        periods=annualization_factor,
    )

    return BacktestResult(
        daily_returns=net,
        gross_returns=gross,
        turnover=dw,
        weights=weights,
        equity_curve=equity,
        summary=summary,
    )


# ── Standalone smoke test (no trained model required) ───────────────────────────
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2025-01-01", periods=120)
    tickers = [f"A{i}" for i in range(20)]
    rets = pd.DataFrame(rng.normal(0, 0.01, (120, 20)), index=dates, columns=tickers)
    # Random dollar-neutral weights for the smoke test.
    w = pd.DataFrame(rng.normal(0, 1, (120, 20)), index=dates, columns=tickers)
    w = w.sub(w.mean(axis=1), axis=0)
    w = w.div(w.abs().sum(axis=1), axis=0)
    res = run_backtest(w, rets, market_log_returns=rets["A0"])
    print(res)
