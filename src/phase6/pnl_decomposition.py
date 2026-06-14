"""
Phase 6: P&L-Leg Decomposition (Audit B1.1)

Decomposes total-return backtest P&L into three legs:

1. **Alpha leg**: the model's tradeable signal in hedged space
   = hedged_return (the causal reconstructed factor-neutral return)

2. **Market-residual leg**: SPY return not hedged away
   = (SPY return) × (1 - SPY weight in the hedge)

3. **Peer-residual leg**: equal-weight peer return not hedged away
   = (EW peer return) × (1 - peer weight in the hedge)

The decomposition localizes where the tradeable P&L is lost:
- High alpha Sharpe but low total Sharpe => market/peer beta drift
- High alpha Sharpe AND high hedged Sharpe => signal is real and harvestable
- Low alpha Sharpe => signal is weak or regime-dependent

Used by Phase 2 to diagnose whether the hedge-slippage issue (B1) can be
fixed portfolio-side (overlay) or requires re-targeting the model (retrain).
"""

import numpy as np
import pandas as pd


def compute_pnl_legs(hedged_ret: pd.DataFrame, market_ret: pd.Series,
                     market_ticker: str = "SPY") -> dict:
    """
    Decompose hedged P&L into alpha + market-residual + peer-residual legs.

    Args:
        hedged_ret: (dates, tickers) DataFrame of causal hedged returns
        market_ret: (dates,) Series of market proxy (SPY) returns
        market_ticker: the ticker representing the market (e.g., "SPY")

    Returns:
        dict with keys:
          'alpha': hedged return (the model's signal)
          'market_leg': unhedged SPY exposure
          'peer_leg': unhedged peer-basket exposure
          'daily_alpha': per-day P&L from alpha leg
          'daily_market': per-day P&L from market leg
          'daily_peer': per-day P&L from peer leg
    """
    # Alpha leg: the hedged return itself
    # (Per-day P&L is the simple return, not log)
    daily_alpha = hedged_ret.mean(axis=1) if hedged_ret.shape[1] > 0 else pd.Series(0.0, index=hedged_ret.index)

    # Market leg: SPY return (unhedged = the return we chose NOT to hedge)
    # The contemporaneous hedge would remove this, but lagged hedge doesn't perfectly
    daily_market = market_ret

    # Peer leg: equal-weight peer basket return (unhedged)
    # Peers are all non-market tickers
    peer_cols = [c for c in hedged_ret.columns if c != market_ticker]
    if len(peer_cols) > 0:
        ew_peer_ret = hedged_ret[peer_cols].mean(axis=1)
    else:
        ew_peer_ret = pd.Series(0.0, index=hedged_ret.index)
    daily_peer = ew_peer_ret

    return {
        'alpha': daily_alpha,
        'market_leg': daily_market,
        'peer_leg': daily_peer,
        'daily_alpha': daily_alpha,
        'daily_market': daily_market,
        'daily_peer': daily_peer,
    }


def sharpe_by_leg(legs: dict, periods: int = 252) -> dict:
    """
    Compute Sharpe ratio for each leg.

    Args:
        legs: dict from compute_pnl_legs()
        periods: annualization factor (default 252)

    Returns:
        dict with 'alpha_sharpe', 'market_sharpe', 'peer_sharpe'
    """
    def _sharpe(returns_series):
        if len(returns_series) == 0 or returns_series.std() == 0:
            return 0.0
        return float(returns_series.mean() / returns_series.std(ddof=1) * np.sqrt(periods))

    return {
        'alpha_sharpe': _sharpe(legs['daily_alpha'].dropna()),
        'market_sharpe': _sharpe(legs['daily_market'].dropna()),
        'peer_sharpe': _sharpe(legs['daily_peer'].dropna()),
    }
