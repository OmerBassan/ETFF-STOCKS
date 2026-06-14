"""
Factor model for Phase 2 — Avellaneda–Lee residual engine.

Computes, per asset, the part of its return NOT explained by common factors,
over a trailing rolling window ending at t (inclusive). This is a
*contemporaneous* factor regression: the residual is a measurement at t, never a
forecast, so using the factor values at t is not look-ahead. No future returns
ever enter the window.

Three factor definitions are available via `factor_method`:

  "eigen"  (DEFAULT) — SPY market anchor + RMT-cleaned PCA eigenportfolios of the
      whole universe (Avellaneda–Lee's headline method). Two-stage so the eigen
      factors are orthogonal to SPY:
        Stage A: r_i = a_i + b_i·r_SPY + u_i         (remove the market)
        Stage B: PCA on standardized u across assets; keep eigenvalues above the
                 Marchenko–Pastur bound λ+ = (1+√(N/W))² (≤ k_max) → factor
                 returns g_j  (non-equal, *signed* weights from the correlation
                 matrix — captures cross-class rotation & anti-correlation)
        Stage C: u_i = Σ_j β_ij·g_j + e_i            (remove those modes)
      Reuses the Marchenko–Pastur math from phase3/rmt_filter.py.

  "asset_class" — SPY + equal-weight mean of the asset's asset_class (legacy;
      kept for ablation). Silos classes and washes out within-class
      anti-correlation; see the RMT plan for why this was replaced as default.

  "market" — SPY only (single-factor Avellaneda–Lee).

Residual is invariant to eigenvector sign (β flips with V → same fit) and windows
are independent, so per-window sign/rotation instability is a non-issue.
"""

import logging
from typing import Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

MARKET_TICKER = "SPY"
STD_FLOOR = 1e-8  # guards zero-variance columns when standardizing residuals


def build_group_factors(returns_wide: pd.DataFrame,
                        asset_class: pd.Series) -> pd.DataFrame:
    """
    Equal-weight mean log return of each asset_class, per date.

    Args:
        returns_wide: (Date × Ticker) log returns.
        asset_class:  Series indexed by Ticker → asset_class label.

    Returns:
        (Date × asset_class) DataFrame of group factor returns. Groups are
        computed only over assets present (non-NaN) on that date.
    """
    # Align labels to the columns we actually have.
    labels = asset_class.reindex(returns_wide.columns)
    groups: Dict[str, pd.Series] = {}
    for cls, tickers in labels.groupby(labels).groups.items():
        members = list(tickers)
        # Equal-weight cross-sectional mean, skipping missing assets.
        groups[cls] = returns_wide[members].mean(axis=1, skipna=True)
    group_df = pd.DataFrame(groups)
    logger.info(f"  Built {group_df.shape[1]} asset_class factors: "
                f"{', '.join(f'{c}({(labels == c).sum()})' for c in group_df.columns)}")
    return group_df


def _group_member_counts(asset_class: pd.Series) -> pd.Series:
    """Number of tickers in each asset_class (used to detect singletons)."""
    return asset_class.groupby(asset_class).transform("count")


def _rolling_ols_residual(y: pd.Series,
                          factors: pd.DataFrame,
                          window: int,
                          min_periods: int,
                          causal: bool = False) -> pd.Series:
    """
    Rolling multivariate OLS with intercept; return (residual, hedged) at each t.

    Estimates b = (α, β_1, …, β_k) on the trailing window and forms:
      residual e(t) = y(t) − [1, f(t)]·b          (drift removed: nets out α too)
      hedged   h(t) = y(t) − Σⱼ βⱼ·fⱼ(t) = e(t)+α (drift KEPT: only factor exposure
                                                    removed — the tradeable P&L)
    Dates with < min_periods valid rows yield NaN in both.

    causal=False (legacy): b is fit on [t-window+1, t] INCLUSIVE — the loadings see
        day t, so e(t) carries a small look-ahead (it removes day-t factor noise using
        day-t data). This inflates in-sample/validation IC; see TRAINING_PAINPOINTS
        2026-06-07 (the t≈5 IC was largely this leak).
    causal=True: b is fit on [t-window, t-1] (loadings known at the decision date),
        then applied to the contemporaneous factors f(t). No day-t look-ahead — the
        honest, tradeable residual.

    Vectorised via rolling sums of the normal-equation cross-products
    (X'X and X'y), then a batched (k+1)×(k+1) solve.
    """
    k = factors.shape[1]
    # Design columns: intercept + factors. Build the full set of products we
    # need for X'X and X'y as aligned columns, then roll-sum them at once.
    design = pd.DataFrame({"_ones": 1.0}, index=y.index)
    for j, col in enumerate(factors.columns):
        design[f"f{j}"] = factors[col].values
    fcols = ["_ones"] + [f"f{j}" for j in range(k)]

    # Row is usable only if y and all factors are present.
    valid = y.notna() & factors.notna().all(axis=1)
    design = design.where(valid, other=np.nan)
    y_v = y.where(valid, other=np.nan)

    p = len(fcols)  # = k + 1
    # Cross-product columns for X'X (upper triangle) and X'y.
    prod = pd.DataFrame(index=y.index)
    xtx_keys = []
    for a in range(p):
        for b in range(a, p):
            key = f"xtx_{a}_{b}"
            prod[key] = design[fcols[a]] * design[fcols[b]]
            xtx_keys.append((a, b, key))
    xty_keys = []
    for a in range(p):
        key = f"xty_{a}"
        prod[key] = design[fcols[a]] * y_v
        xty_keys.append((a, key))
    prod["_n"] = valid.astype(float)

    # Trailing rolling sums (inclusive of t). min_periods handled afterwards via _n.
    roll = prod.rolling(window=window, min_periods=1).sum()
    if causal:
        # Use cross-products through t-1 only, so the OLS loadings are known at the
        # decision date; applied below to the contemporaneous design f(t). This removes
        # the day-t look-ahead in the factor-loading estimate (honest, tradeable target).
        roll = roll.shift(1)

    n_obs = roll["_n"].values
    T = len(y)
    # Assemble batched normal equations.
    XtX = np.zeros((T, p, p))
    Xty = np.zeros((T, p))
    for a, b, key in xtx_keys:
        XtX[:, a, b] = roll[key].values
        if a != b:
            XtX[:, b, a] = roll[key].values
    for a, key in xty_keys:
        Xty[:, a] = roll[key].values

    resid = np.full(T, np.nan)
    hed = np.full(T, np.nan)            # drift-INCLUSIVE hedged return: r − Σβⱼfⱼ (keeps α)
    f_now = design[fcols].values        # contemporaneous design at t (NaN if invalid)
    y_now = y.values

    enough = n_obs >= min_periods
    # Solve only where we have enough data and a current valid observation.
    rows = np.where(enough & valid.values)[0]
    if rows.size:
        A = XtX[rows]
        rhs = Xty[rows]
        # Tikhonov nudge keeps near-singular windows (flat factors) invertible.
        A = A + np.eye(p)[None, :, :] * 1e-10
        try:
            beta = np.linalg.solve(A, rhs[..., None])[..., 0]   # (m, p)
        except np.linalg.LinAlgError:
            beta = np.full((rows.size, p), np.nan)
        fitted = np.einsum("mp,mp->m", f_now[rows], beta)
        resid[rows] = y_now[rows] - fitted
        # Hedged return keeps the asset's own drift: add back the intercept (beta[:,0],
        # the design's _ones column) so only the FACTOR exposure Σβⱼfⱼ is removed.
        # = the tradeable P&L of shorting β·factors; residual additionally nets out α.
        hed[rows] = resid[rows] + beta[:, 0]

    return pd.Series(resid, index=y.index), pd.Series(hed, index=y.index)


# ── RMT eigenportfolio factors (default method) ──────────────────────────────

def _mp_threshold(n_assets: int, window: int) -> float:
    """Marchenko–Pastur upper edge λ+ = (1 + sqrt(N/T))² (σ²=1).

    Ported from phase3/rmt_filter.py — eigenvalues above this are signal, the
    bulk below is sampling noise.
    """
    q = n_assets / window
    return (1.0 + np.sqrt(q)) ** 2


def _mp_num_factors(std_panel: np.ndarray, k_max: int) -> int:
    """Number of RMT-significant factors in a standardized (W × N) panel.

    Counts correlation-matrix eigenvalues above the MP edge, capped at k_max.
    """
    w, n = std_panel.shape
    if n < 2:
        return 0
    corr = (std_panel.T @ std_panel) / w          # unit-diagonal correlation
    eigvals = np.linalg.eigvalsh(corr)
    k = int((eigvals > _mp_threshold(n, w)).sum())
    return min(k, k_max)


def _eigen_residuals(returns_wide: pd.DataFrame,
                     market_ticker: str,
                     window: int,
                     min_periods: int,
                     k_max: int,
                     ridge: float,
                     min_pca_assets: int) -> pd.DataFrame:
    """Two-stage SPY-anchored RMT-eigenportfolio residual (see module docstring).

    Per trailing window of length `window` ending at t: regress out SPY (Stage A),
    PCA the standardized market-residuals of the *fully-observed, non-SPY* assets
    (Stage B, RMT-cleaned), then regress those eigen factors out (Stage C). The
    residual is taken at the window's last day. Assets that incepted mid-window
    (partial data, ≥ min_periods rows, present at t) are handled in a small loop;
    everything else is NaN (warm-up / pre-inception).
    """
    dates = returns_wide.index
    cols = list(returns_wide.columns)
    R = returns_wide.values                         # (n_dates, N)
    n_dates, n_cols = R.shape
    spy_i = cols.index(market_ticker)
    out = np.full((n_dates, n_cols), np.nan)
    hed = np.full((n_dates, n_cols), np.nan)        # drift-inclusive (keeps both stage α's)

    kf_hist = []
    for t in range(window - 1, n_dates):
        block = R[t - window + 1: t + 1]            # (W, N), calendar window
        spy_win = block[:, spy_i]
        row_ok = ~np.isnan(spy_win)                 # rows where the market is present
        if not row_ok[-1] or row_ok.sum() < min_periods:
            continue                                # no market at t, or too few rows
        bv = block[row_ok]                          # (M, N), market-present rows; last = t
        spv = bv[:, spy_i]                          # (M,) clean market returns
        M = bv.shape[0]

        valid_full = ~np.isnan(bv).any(axis=0)      # assets present on every kept row
        full_idx = np.where(valid_full)[0]
        if full_idx.size == 0:
            continue
        Rf = bv[:, full_idx]                         # (M, Nf)

        # Stage A — remove the market (shared design for all fully-observed assets).
        Xm = np.column_stack([np.ones(M), spv])                    # (M, 2)
        Bm = np.linalg.solve(Xm.T @ Xm, Xm.T @ Rf)                 # (2, Nf)
        u_full = Rf - Xm @ Bm                                       # (M, Nf)

        # Stage B — RMT-cleaned PCA on the market-residuals (exclude SPY: its u≈0).
        pca_sel = full_idx != spy_i
        Upanel = u_full[:, pca_sel]                                 # (M, Np)
        g = None
        if Upanel.shape[1] >= min_pca_assets:
            std = np.clip(Upanel.std(axis=0), STD_FLOOR, None)
            Z = (Upanel - Upanel.mean(axis=0)) / std               # standardized
            corr = (Z.T @ Z) / M
            eigvals, eigvecs = np.linalg.eigh(corr)                # ascending
            kf = min(int((eigvals > _mp_threshold(Z.shape[1], M)).sum()), k_max)
            if kf > 0:
                g = Z @ eigvecs[:, -kf:]                            # (M, kf) factor returns
                kf_hist.append(kf)

        # Stage C — remove the eigen factors (or just an intercept if none).
        Xg = np.column_stack([np.ones(M), g]) if g is not None else np.ones((M, 1))
        XtXg = Xg.T @ Xg + ridge * np.eye(Xg.shape[1])
        Bc = np.linalg.solve(XtXg, Xg.T @ u_full)                  # (p, Nf)
        resid_full = u_full[-1] - Xg[-1] @ Bc                      # residual at t (Nf,)
        out[t, full_idx] = resid_full
        # Hedged return keeps drift: add back BOTH stage intercepts (Stage-A market
        # intercept Bm[0] and Stage-C eigen intercept Bc[0]) so only factor exposure
        # (β_mkt·SPY + β_eigen·g) is removed.
        hed[t, full_idx] = resid_full + Bm[0] + Bc[0]

        # Partial assets: incepted within the window but trading at t.
        for j in np.where(~valid_full)[0]:
            col = bv[:, j]
            v = ~np.isnan(col)
            if not v[-1] or v.sum() < min_periods:
                continue
            sp, rj = spv[v], col[v]
            Xmp = np.column_stack([np.ones(sp.size), sp])
            try:
                Bmp = np.linalg.solve(Xmp.T @ Xmp, Xmp.T @ rj)     # (2,) [α_mkt, β_mkt]
                uj = rj - Xmp @ Bmp
                Xgp = (np.column_stack([np.ones(uj.size), g[v]])
                       if g is not None else np.ones((uj.size, 1)))
                Bcp = np.linalg.solve(Xgp.T @ Xgp + ridge * np.eye(Xgp.shape[1]), Xgp.T @ uj)
                resid_j = uj[-1] - Xgp[-1] @ Bcp
                out[t, j] = resid_j
                hed[t, j] = resid_j + Bmp[0] + Bcp[0]
            except np.linalg.LinAlgError:
                continue

    if kf_hist:
        logger.info(f"  Eigen factors per window: mean={np.mean(kf_hist):.1f} "
                    f"min={min(kf_hist)} max={max(kf_hist)} (cap {k_max}).")
    return (pd.DataFrame(out, index=dates, columns=cols),
            pd.DataFrame(hed, index=dates, columns=cols))


def _factor_regression_residuals(returns_wide: pd.DataFrame,
                                 asset_class: pd.Series,
                                 window: int,
                                 min_periods: int,
                                 use_group_factor: bool,
                                 market_ticker: str,
                                 causal: bool = False) -> pd.DataFrame:
    """Legacy SPY + equal-weight asset_class (or market-only) residual.

    Kept for the `factor_method` ablation; see module docstring for the caveats
    that motivated the eigen default.
    """
    r_mkt = returns_wide[market_ticker]
    member_counts = _group_member_counts(asset_class.reindex(returns_wide.columns))
    group_factors = build_group_factors(returns_wide, asset_class) if use_group_factor else None

    residuals = pd.DataFrame(index=returns_wide.index, columns=returns_wide.columns, dtype=float)
    hedged = pd.DataFrame(index=returns_wide.index, columns=returns_wide.columns, dtype=float)

    n_market_only = 0
    for ticker in returns_wide.columns:
        y = returns_wide[ticker]
        cls = asset_class.get(ticker)
        singleton = (not use_group_factor) or member_counts.get(ticker, 0) < 2

        if use_group_factor and not singleton:
            grp = group_factors[cls]
            factors = pd.concat({"mkt": r_mkt, "grp": grp}, axis=1)
        else:
            factors = pd.concat({"mkt": r_mkt}, axis=1)
            n_market_only += 1

        resid_s, hed_s = _rolling_ols_residual(y, factors, window, min_periods, causal=causal)
        residuals[ticker] = resid_s
        hedged[ticker] = hed_s

    if n_market_only:
        logger.info(f"  {n_market_only} asset(s) used market-only residual "
                    f"(singleton/degenerate asset_class).")
    return residuals, hedged


def compute_residuals(returns_wide: pd.DataFrame,
                      asset_class: pd.Series,
                      window: int,
                      min_periods: int,
                      factor_method: str = "eigen",
                      use_group_factor: bool = True,
                      market_ticker: str = MARKET_TICKER,
                      k_max: int = 8,
                      ridge: float = 1e-6,
                      min_pca_assets: int = 20,
                      causal: bool = False,
                      return_hedged: bool = False):
    """
    Compute the residual matrix e(t,i) for all assets.

    Args:
        returns_wide:  (Date × Ticker) log returns.
        asset_class:   Series Ticker → asset_class label (used by "asset_class").
        window:        Rolling window (trailing, inclusive of t).
        min_periods:   Minimum valid rows in a window to emit a residual.
        factor_method: "eigen" (SPY + RMT eigenportfolios, DEFAULT) |
                       "asset_class" (SPY + equal-weight class) | "market" (SPY only).
        use_group_factor: legacy toggle for the "asset_class" path.
        market_ticker: column used as the market factor / anchor.
        k_max, ridge, min_pca_assets: eigen-method controls.
        causal: when True, factor loadings are fit on [t-window, t-1] (no day-t
                look-ahead) — the honest, tradeable residual. Supported by the OLS
                methods (sector/asset_class/market); not yet by "eigen".
        return_hedged: when True, also return the drift-INCLUSIVE hedged return
                (r − Σβⱼfⱼ, keeping the asset's own drift — the tradeable target for
                the Phase-B retrain). See _rolling_ols_residual / _eigen_residuals.

    Returns:
        residual DataFrame (Date × Ticker), or (residual, hedged) when
        return_hedged=True. NaN where undefined (warm-up, missing market, or
        insufficient data).
    """
    if market_ticker not in returns_wide.columns:
        raise ValueError(
            f"Market ticker '{market_ticker}' not in returns; cannot build factor model."
        )

    if factor_method == "eigen":
        if causal:
            raise NotImplementedError(
                "causal=True is not yet implemented for factor_method='eigen'. "
                "Use the OLS methods (sector/asset_class/market) for the causal target."
            )
        logger.info(f"  Residual method: eigen (SPY + RMT eigenportfolios, k_max={k_max}).")
        residual, hedged = _eigen_residuals(returns_wide, market_ticker, window, min_periods,
                                            k_max=k_max, ridge=ridge, min_pca_assets=min_pca_assets)
    elif factor_method == "asset_class":
        logger.info(f"  Residual method: asset_class (SPY + equal-weight class) [legacy]"
                    f"{' [CAUSAL]' if causal else ''}.")
        residual, hedged = _factor_regression_residuals(
            returns_wide, asset_class, window, min_periods,
            use_group_factor=True, market_ticker=market_ticker, causal=causal)
    elif factor_method == "sector":
        # Intra-sector: R_i = α + β_mkt·SPY + β_sector·equal-weight-peers + ε_i.
        # The sector grouping is passed via `asset_class` — all tradeable stocks share
        # one group label; the market ticker is a singleton and falls back to SPY-only.
        logger.info(f"  Residual method: sector (SPY + equal-weight sector factor)"
                    f"{' [CAUSAL]' if causal else ''}.")
        residual, hedged = _factor_regression_residuals(
            returns_wide, asset_class, window, min_periods,
            use_group_factor=True, market_ticker=market_ticker, causal=causal)
    elif factor_method == "market":
        logger.info(f"  Residual method: market (SPY only){' [CAUSAL]' if causal else ''}.")
        residual, hedged = _factor_regression_residuals(
            returns_wide, asset_class, window, min_periods,
            use_group_factor=False, market_ticker=market_ticker, causal=causal)
    else:
        raise ValueError(f"Unknown factor_method '{factor_method}' "
                         f"(expected 'eigen' | 'asset_class' | 'sector' | 'market').")

    return (residual, hedged) if return_hedged else residual


def load_asset_class(assets_csv_path) -> pd.Series:
    """Read assets.csv → Series indexed by ticker giving its asset_class."""
    meta = pd.read_csv(assets_csv_path)
    return meta.set_index("ticker")["asset_class"]


def load_sector_grouping(sector_csv_path,
                         sector_name: str,
                         market_ticker: str = MARKET_TICKER,
                         sub_sector_column: str | None = None) -> pd.Series:
    """
    Build the grouping Series for the "sector" factor method.

    When `sub_sector_column` is None (default), all tradeable stocks get the
    uniform label `sector_name` and share one equal-weight sector factor.

    When `sub_sector_column` is set (e.g. "sub_sector"), each stock receives
    the label from that CSV column — creating tighter peer groups (fabless,
    equipment, idm_foundry, …) so each stock's factor is the equal-weight mean
    of only its immediate peers.  The market ticker is always overridden to
    "market_only" so it falls back to SPY-only regression.

    Args:
        sector_csv_path:   Path to e.g. sector_stocks/semiconductors.csv.
                           Must have a 'ticker' column and, when
                           sub_sector_column is set, that column too.
        sector_name:       Uniform label used when sub_sector_column is None.
        market_ticker:     Ticker overridden to "market_only" (no peer group).
        sub_sector_column: Optional CSV column name supplying per-stock labels.

    Returns:
        Series indexed by ticker → group label.
    """
    meta = pd.read_csv(sector_csv_path).set_index("ticker")
    if sub_sector_column is not None:
        if sub_sector_column not in meta.columns:
            raise ValueError(
                f"sub_sector_column '{sub_sector_column}' not found in "
                f"{sector_csv_path}. Available columns: {list(meta.columns)}"
            )
        grouping = meta[sub_sector_column].rename("sector")
    else:
        grouping = pd.Series(sector_name, index=meta.index, name="sector")
    grouping[market_ticker] = "market_only"
    return grouping
