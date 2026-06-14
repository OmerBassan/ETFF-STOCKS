"""
Phase 2.2 — Frozen-beta portfolio overlay (audit B1 diagnostic)

Post-processes return-space strategy P&L with a portfolio-level factor hedge:

    r_overlay(s) = r_strat(s) - B_mkt(t) * r_SPY(s) - B_peer(t) * r_peer_EW(s)

where B_mkt(t) and B_peer(t) are the portfolio-level factor betas, snapshotted at
each rebalance date t and held frozen for the full hold window.

This is strictly a diagnostic — it quantifies how much alpha would survive if a
*portfolio-level* (rather than per-name) factor hedge were executed at each
rebalance. It does not require SPY / peer to be listed in the trading universe:
the factor returns are subtracted from the existing daily P&L stream.

Interpretation guide
--------------------
  overlay Sharpe >> return Sharpe  → factor drag is recoverable via portfolio hedge;
                                    go to per-name hedging or model re-targeting (B1.2)
  overlay Sharpe ≈ return Sharpe   → factor drag is NOT recoverable at portfolio level;
                                    the per-name betas are too dispersed / regime-dependent
  overlay Sharpe ≈ hedged Sharpe   → portfolio hedge and per-name hedge agree — hedge
                                    mechanics are consistent; any remaining gap is signal
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_portfolio_betas(
    weights: pd.DataFrame,
    beta_mkt: pd.DataFrame,
    beta_peer: pd.DataFrame,
    rebalance_horizon: int,
) -> pd.DataFrame:
    """Portfolio-level factor betas, frozen at rebalance dates.

    At each rebalance date (every ``rebalance_horizon``-th row), compute:
        B_mkt(t) = Σ_i  w_i(t) * β_mkt_i(t)
        B_peer(t) = Σ_i w_i(t) * β_peer_i(t)

    Freeze those values for every day in the subsequent hold window, then
    advance to the next rebalance date.  Mirrors the freeze-betas logic in
    ``factor_hedge._freeze_betas_on_schedule`` but at portfolio level.

    Args:
        weights:           (Date × Ticker) target weights (not yet shifted).
        beta_mkt:          (Date × Ticker) trailing market betas.
        beta_peer:         (Date × Ticker) trailing sector/peer betas.
        rebalance_horizon: days per hold window (matches cfg.rebalance_horizon).

    Returns:
        DataFrame indexed like ``weights`` with columns ['B_mkt', 'B_peer'].
    """
    # Align betas to the weight grid; fill NaN with cross-sectional mean per day.
    bm = beta_mkt.reindex(index=weights.index, columns=weights.columns)
    bp = beta_peer.reindex(index=weights.index, columns=weights.columns)
    bm = bm.apply(lambda row: row.fillna(row.mean()), axis=1)
    bp = bp.apply(lambda row: row.fillna(row.mean()), axis=1)

    # Dot product: (n_dates,)
    B_mkt = (weights * bm).sum(axis=1)
    B_peer = (weights * bp).sum(axis=1)

    port = pd.DataFrame({"B_mkt": B_mkt, "B_peer": B_peer})

    # Freeze: snapshot every rebalance_horizon-th date, carry forward.
    frozen = port.copy()
    n = len(port)
    for i in range(1, n):
        if i % rebalance_horizon != 0:
            snap_i = (i // rebalance_horizon) * rebalance_horizon
            frozen.iloc[i] = frozen.iloc[snap_i]

    return frozen


def apply_overlay(
    daily_returns: pd.Series,
    portfolio_betas: pd.DataFrame,
    spy_returns: pd.Series,
    peer_ew_returns: pd.Series,
) -> pd.Series:
    """Subtract frozen portfolio-level factor exposure from daily strategy P&L.

    Timing: weights decided at t earn returns at t+1.  The betas snapshotted at
    t therefore apply to day t+1 — so we shift ``portfolio_betas`` forward by
    one day before multiplying against factor returns.

    Args:
        daily_returns:    Net daily strategy returns (from engine.run_backtest).
        portfolio_betas:  Output of ``compute_portfolio_betas`` (not yet shifted).
        spy_returns:      Daily SPY simple returns, indexed like daily_returns.
        peer_ew_returns:  Daily EW-peer simple returns, indexed like daily_returns.

    Returns:
        Series of overlay-adjusted daily returns.
    """
    idx = daily_returns.index
    # shift(1): betas decided at t-1 hedge the exposure on day t
    B_mkt  = portfolio_betas["B_mkt"].reindex(idx).shift(1).fillna(0.0)
    B_peer = portfolio_betas["B_peer"].reindex(idx).shift(1).fillna(0.0)
    spy    = spy_returns.reindex(idx).fillna(0.0)
    peer   = peer_ew_returns.reindex(idx).fillna(0.0)

    hedge = B_mkt * spy + B_peer * peer
    return (daily_returns - hedge).rename("overlay_net")


def run_overlay(
    model_result,
    weights: pd.DataFrame,
    asset_ret_simple: pd.DataFrame,
    beta_mkt: pd.DataFrame,
    beta_peer: pd.DataFrame,
    market_ticker: str,
    rebalance_horizon: int,
    annualization_factor: int = 252,
) -> dict:
    """End-to-end overlay runner: compute betas → hedge → re-score metrics.

    Args:
        model_result:        BacktestResult from engine.run_backtest (return space).
        weights:             The same weights DataFrame passed to run_backtest.
        asset_ret_simple:    (Date × Ticker) simple returns (engine uses log→simple).
        beta_mkt:            (Date × Ticker) market beta panel.
        beta_peer:           (Date × Ticker) sector/peer beta panel.
        market_ticker:       E.g. 'SPY'.
        rebalance_horizon:   Days per hold window.
        annualization_factor:

    Returns:
        dict with keys 'sharpe', 'annual_return', 'annual_vol', 'n_active_days',
        'B_mkt_mean', 'B_peer_mean' and the full 'daily_returns' Series.
    """
    from phase6.metrics import summarize

    spy_ret = asset_ret_simple.get(market_ticker, pd.Series(0.0, index=weights.index))
    peer_cols = [c for c in asset_ret_simple.columns if c != market_ticker]
    peer_ew = asset_ret_simple[peer_cols].mean(axis=1) if peer_cols else pd.Series(0.0, index=weights.index)

    port_betas = compute_portfolio_betas(weights, beta_mkt, beta_peer, rebalance_horizon)
    adj_returns = apply_overlay(model_result.daily_returns, port_betas, spy_ret, peer_ew)

    summary = summarize(adj_returns, market_returns=spy_ret, periods=annualization_factor)
    summary["B_mkt_mean"]  = float(port_betas["B_mkt"].mean())
    summary["B_peer_mean"] = float(port_betas["B_peer"].mean())
    summary["daily_returns"] = adj_returns
    return summary
