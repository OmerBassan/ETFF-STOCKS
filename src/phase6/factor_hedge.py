"""
Factor-hedged return reconstruction for Phase 6.

The model's signal lives in RESIDUAL space (phase2 removes SPY + the equal-weight
sub-sector peer factor via trailing 60d OLS). The deployed book trades total returns
and only hedges SPY beta, leaving the peer factor unhedged — which destroys the
residual alpha out-of-sample (see TRAINING_PAINPOINTS 2026-06-07).

This module reconstructs a *tradeable, causal* factor-neutral return per name:

    hedged_ret_t = ret_t  -  beta_mkt_{t-1} * SPY_t  -  beta_peer_{t-1} * peer_t

where (beta_mkt, beta_peer) are the trailing-`window` OLS loadings estimated on data
up to t-1 (decision date), applied to the factor returns realized at t. We deliberately
KEEP the intercept (alpha) in the P&L — it is the expected residual edge, not hedgeable.

Mirrors phase2.factor_model._factor_regression_residuals (factor_method="sector"):
same [SPY, equal-weight peer] design and grouping (load_sector_grouping +
build_group_factors), but exposes betas so we can hedge realized forward returns.

Two structural fix options (both activated by default):

  leave_one_out=True (Step 5A):
    Compute the peer factor excluding stock i from its own group mean:
        peer_i_t = (group_sum_t - ret_i_t) / (N - 1)
    Prevents the alpha move of the long book from being absorbed into the
    peer factor and then subtracted back via the hedge. Critical for small
    universes (N=21) where the long book is ~47% of the sector.

  freeze_betas_at (Step 5B):
    Accept a DatetimeIndex of rebalance dates. Beta estimates are frozen at
    each rebalance entry date and held constant for the full hold period,
    rather than updating daily. Prevents accumulated tracking error from beta
    drift over the 40-day hold (each daily re-estimate is a small mismatch
    that compounds over 40 steps).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from phase2.factor_model import (
    load_sector_grouping,
    build_group_factors,
    _group_member_counts,
)

MARKET_TICKER = "SPY"


def _rolling_ols_betas(y: pd.Series, factors: pd.DataFrame,
                       window: int, min_periods: int) -> pd.DataFrame:
    """Trailing-window OLS betas (with intercept) of y on `factors`, per date.

    Returns a DataFrame indexed like y with columns ['const'] + factors.columns,
    holding the coefficients estimated on the window ENDING at each date (inclusive).
    """
    X = factors.copy()
    X.insert(0, "const", 1.0)
    idx = y.index
    yv = y.to_numpy(dtype=float)
    Xv = X.to_numpy(dtype=float)
    n, k = Xv.shape
    out = np.full((n, k), np.nan)
    for i in range(n):
        lo = max(0, i - window + 1)
        ys = yv[lo:i + 1]
        Xs = Xv[lo:i + 1]
        m = ~np.isnan(ys) & ~np.isnan(Xs).any(axis=1)
        if m.sum() < min_periods:
            continue
        try:
            b, *_ = np.linalg.lstsq(Xs[m], ys[m], rcond=None)
        except np.linalg.LinAlgError:
            continue
        out[i] = b
    return pd.DataFrame(out, index=idx, columns=X.columns)


def _freeze_betas_on_schedule(betas: pd.DataFrame,
                              rebalance_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Hold betas constant from each rebalance date until the next one.

    At each date in `rebalance_dates`, the beta row is captured and carried
    forward until the next rebalance date. Dates before the first rebalance
    date are left as-is (no freeze window applies yet).
    """
    frozen = betas.copy()
    sched = pd.DatetimeIndex(sorted(rebalance_dates))
    idx = betas.index

    for i, rb_date in enumerate(sched):
        # Window: from rb_date up to (but not including) the next rebalance date.
        next_rb = sched[i + 1] if i + 1 < len(sched) else idx[-1] + pd.Timedelta(days=1)
        mask = (idx >= rb_date) & (idx < next_rb)
        if not mask.any():
            continue
        # Use the beta value AT rb_date (or nearest prior if rb_date not in index).
        prior = idx[idx <= rb_date]
        if len(prior) == 0:
            continue
        snap_date = prior[-1]
        snap = betas.loc[snap_date]
        frozen.loc[mask] = snap.values  # broadcast scalar row across the window

    return frozen


def compute_hedged_returns(returns_wide: pd.DataFrame,
                           sector_csv: str | Path,
                           sector_name: str,
                           market_ticker: str = MARKET_TICKER,
                           window: int = 60,
                           min_periods: int = 30,
                           sub_sector_column: str | None = "sub_sector",
                           lag_betas: bool = True,
                           leave_one_out: bool = True,
                           freeze_betas_at: Optional[pd.DatetimeIndex] = None,
                           ) -> pd.DataFrame:
    """Causal factor-hedged return panel (Date x Ticker).

    For each stock: subtract the trailing-beta exposure to [SPY, its peer-group mean],
    using betas lagged one day so only information available at the decision date is
    used. Singleton groups (or SPY) fall back to a SPY-only hedge. Alpha is retained.

    Args:
        returns_wide:    (Date × Ticker) log return panel, including market_ticker.
        sector_csv:      Path to sector stocks CSV (for grouping).
        sector_name:     Sector label string.
        market_ticker:   Ticker for the market factor (SPY).
        window:          Rolling OLS window length in days.
        min_periods:     Minimum observations before betas are computed.
        sub_sector_column: CSV column for sub-group labels; None = uniform sector.
        lag_betas:       If True, use betas from t-1 (causal). False = contemporaneous
                         (diagnostic only — reproduces phase2 residuals at corr≈1.0).
        leave_one_out:   If True, exclude stock i from its own peer mean before
                         estimating betas. Prevents the alpha move of the long book
                         from self-cancelling via the peer hedge (Step 5A fix).
        freeze_betas_at: DatetimeIndex of rebalance dates. When provided, betas are
                         frozen at each rebalance date and held constant for the hold
                         period (Step 5B fix for beta drift over 40-day holds).
    """
    grouping = load_sector_grouping(sector_csv, sector_name, market_ticker, sub_sector_column)
    grouping = grouping.reindex(returns_wide.columns)
    member_counts = _group_member_counts(grouping)
    group_factors = build_group_factors(returns_wide, grouping)   # Date x group label

    # Pre-compute group sums for leave-one-out: sum = mean * N per group.
    # Used inside the ticker loop to subtract stock i before dividing by (N-1).
    group_sizes: dict[str, int] = {}
    group_sums: dict[str, pd.Series] = {}
    if leave_one_out:
        for cls in group_factors.columns:
            n_members = int((grouping == cls).sum())
            group_sizes[cls] = n_members
            group_sums[cls] = group_factors[cls] * n_members  # element-wise sum

    mkt = returns_wide[market_ticker] if market_ticker in returns_wide.columns else None
    hedged = pd.DataFrame(index=returns_wide.index, columns=returns_wide.columns, dtype=float)

    for ticker in returns_wide.columns:
        y = returns_wide[ticker]
        cls = grouping.get(ticker)
        has_grp = (cls is not None) and (cls in group_factors.columns) and (member_counts.get(ticker, 0) >= 2)

        cols = {}
        if mkt is not None:
            cols["mkt"] = mkt
        if has_grp:
            if leave_one_out and cls in group_sums and group_sizes.get(cls, 0) >= 2:
                n = group_sizes[cls]
                if n > 1:
                    # peer mean excluding self: (sum - ret_i) / (N - 1)
                    cols["grp"] = (group_sums[cls] - y) / (n - 1)
                else:
                    cols["grp"] = group_factors[cls]
            else:
                cols["grp"] = group_factors[cls]
        if not cols:
            hedged[ticker] = y          # nothing to hedge against
            continue

        factors = pd.concat(cols, axis=1)
        betas = _rolling_ols_betas(y, factors, window, min_periods)
        # Causal hedge uses betas known at t-1 (lag). lag_betas=False reproduces the
        # CONTEMPORANEOUS orthogonalization phase2 uses to build the residual — a
        # diagnostic upper bound that is NOT achievable live.
        betas_lag = betas.shift(1) if lag_betas else betas

        if freeze_betas_at is not None:
            betas_lag = _freeze_betas_on_schedule(betas_lag, freeze_betas_at)

        hedge = pd.Series(0.0, index=y.index)
        if "mkt" in cols:
            hedge = hedge + betas_lag["mkt"] * cols["mkt"]
        if "grp" in cols:
            hedge = hedge + betas_lag["grp"] * cols["grp"]
        hedged[ticker] = y - hedge      # alpha (intercept) intentionally retained

    return hedged


def sector_name_from_path(data_path: str | Path) -> str | None:
    """Derive 'grid' from '.../Processed_Features_grid.parquet' (None if not a sector file)."""
    stem = Path(data_path).stem
    prefix = "Processed_Features_"
    return stem[len(prefix):] if stem.startswith(prefix) and len(stem) > len(prefix) else None
