"""
Phase 6: Portfolio Construction

Converts a cross-sectional alpha matrix into dollar-neutral target weights.

Convention: weights are fractions of gross capital. With gross_exposure = 1.0
and dollar_neutral = True, each row sums to ~0 and Σ|w| ≈ 1 (≈0.5 long, 0.5
short), which keeps market Beta near zero (HW1 §1.1 criterion 3).
"""

import numpy as np
import pandas as pd


def top_k_long_short(alpha: pd.DataFrame,
                     top_k: int = 10,
                     gross_exposure: float = 1.0,
                     dollar_neutral: bool = True) -> pd.DataFrame:
    """
    Per date: long the top-k alpha assets, short the bottom-k, equal weight.

    Returns:
        weights: DataFrame (Date × Ticker), 0 where not selected / inactive.
    """
    weights = pd.DataFrame(0.0, index=alpha.index, columns=alpha.columns)

    arr = alpha.values
    n_dates, n_assets = arr.shape
    k = min(top_k, n_assets // 2)
    if k < 1:
        return weights

    long_leg = gross_exposure / 2.0 / k
    short_leg = gross_exposure / 2.0 / k

    w = weights.values
    for t in range(n_dates):
        row = arr[t]
        if not np.any(row != 0):       # inactive date (gated out / all-zero)
            continue
        order = np.argsort(row)        # ascending
        shorts = order[:k]
        longs = order[-k:]
        # Only short genuinely negative and long genuinely positive alpha.
        for j in longs:
            if row[j] > 0:
                w[t, j] = long_leg
        for j in shorts:
            if row[j] < 0:
                w[t, j] = -short_leg

    weights = pd.DataFrame(w, index=alpha.index, columns=alpha.columns)

    if dollar_neutral:
        # Remove any residual net exposure created by the >0 / <0 guards.
        net = weights.sum(axis=1)
        nonzero = (weights != 0).sum(axis=1).replace(0, np.nan)
        weights = weights.sub((net / nonzero).fillna(0.0), axis=0)
        weights = weights.where(w != 0, 0.0)   # keep un-selected names flat

    return weights


def kelly_long_short(alpha: pd.DataFrame,
                     sigma: pd.DataFrame,
                     gross_exposure: float = 1.0,
                     dollar_neutral: bool = True,
                     max_weight: float = 0.20,
                     sigma_floor: float = 1e-6) -> pd.DataFrame:
    """
    Continuous Kelly-spirit sizing: size every active name by conviction instead
    of top-k bucketing.

    The model emits forecasts in RESIDUAL space, so `alpha` here is ε̂_i (the
    event-gated, masked predicted residual). The continuous Kelly weight for
    independent post-factor residuals is the expected residual scaled by inverse
    idiosyncratic variance:

        w_i ∝ ε̂_i / σ_i²          (≡ Ẑ_i / σ_i, since Ẑ_i = ε̂_i / σ_i)

    so a huge forecast on a very noisy name is shrunk automatically — the
    idiosyncratic-variance trap that sinks rank-only top-decile books.

    Unlike `top_k_long_short`, this keeps the continuous magnitude information the
    model worked to estimate (rank would collapse it). The book is made
    dollar-neutral by cross-sectional de-meaning of the tilts, scaled to
    `gross_exposure`, and each name is bounded by `max_weight` so one or two
    high-conviction (low-σ) names cannot dominate.

    Note: `max_weight` is a SOFT cap (target). A hard simultaneous cap +
    dollar-neutral + gross constraint requires the convex MVO solve (later step);
    here the cap is enforced by clip-then-renormalise, which can leave marginal
    overshoot after the final gross rescale.

    Args:
        alpha:          (Date × Ticker) event-gated predicted residual ε̂_i.
        sigma:          (Date × Ticker) idiosyncratic vol σ_i (Residual_Sigma).
        gross_exposure: target Σ|w| per active date.
        dollar_neutral: de-mean tilts so Σw ≈ 0 (Beta → 0).
        max_weight:     soft per-name cap as a fraction of gross.
        sigma_floor:    σ below this is treated as invalid (weight 0) to avoid the
                        1/σ² blow-up on warm-up / padded names.

    Returns:
        weights: DataFrame (Date × Ticker), 0 where inactive / invalid.
    """
    # Align sigma onto the alpha grid; defend against missing cells.
    sig = sigma.reindex(index=alpha.index, columns=alpha.columns).values
    a = alpha.values

    # Inverse-variance tilt. Names with σ below the floor (warm-up / padding) are
    # zeroed rather than amplified by 1/σ².
    sig_ok = sig >= sigma_floor
    inv_var = np.where(sig_ok, 1.0 / np.square(np.where(sig_ok, sig, 1.0)), 0.0)
    tilt = a * inv_var

    w = np.zeros_like(tilt)
    n_dates = tilt.shape[0]
    for t in range(n_dates):
        row = tilt[t]
        active = row != 0
        if not np.any(active):             # inactive date (gated out / all-zero)
            continue
        r = row.copy()

        if dollar_neutral:
            r[active] -= r[active].mean()  # Σw = 0 over the active book

        gross = np.abs(r).sum()
        if gross < 1e-12:
            continue
        r *= gross_exposure / gross        # Σ|w| = gross_exposure

        # Concentration cap, then restore neutrality + gross (soft cap).
        r = np.clip(r, -max_weight, max_weight)
        if dollar_neutral:
            r[active] -= r[active].mean()
        gross = np.abs(r).sum()
        if gross > 1e-12:
            r *= gross_exposure / gross

        w[t] = r

    return pd.DataFrame(w, index=alpha.index, columns=alpha.columns)


def compute_rolling_beta(asset_ret: pd.DataFrame,
                         market: pd.Series,
                         lookback: int = 60,
                         min_periods: int = 20) -> pd.DataFrame:
    """
    Trailing market beta per (date, asset): β_{i,t} = Cov(r_i, r_mkt) / Var(r_mkt)
    over the `lookback` window ending at t.

    The window ends AT the decision date t (returns through t are known when the
    position is set), so there is no look-ahead — weights chosen at t are applied
    to forward returns. Pass the FULL return history (not just the test slice) so
    early test dates still get a populated trailing window.

    Returns:
        beta: DataFrame (Date × Ticker); NaN where the window is too short.
    """
    cov = asset_ret.rolling(lookback, min_periods=min_periods).cov(market)
    var = market.rolling(lookback, min_periods=min_periods).var()
    return cov.div(var, axis=0)


def beta_neutralize(weights: pd.DataFrame,
                    beta: pd.DataFrame = None,
                    beta_sector: pd.DataFrame = None,
                    gross_exposure: float = 1.0,
                    mode: str = "auto",
                    use_kalman: bool = False,
                    market_returns: pd.Series = None,
                    asset_returns: pd.DataFrame = None,
                    sector_returns: pd.Series = None,
                    diag_out: dict = None) -> pd.DataFrame:
    """
    Strip net factor-beta from a dollar-neutral book.

    Per date, regress the weight vector on the design X over the active names and
    keep the RESIDUAL: w_neutral = w - X(XᵀX)⁻¹Xᵀw. The residual is orthogonal to
    every design column, so the result is simultaneously dollar-neutral and
    beta-neutral against each included factor.

    mode selects the design matrix:
        "auto"   — legacy behavior: X = [1, β_sector] when beta_sector is provided,
                   else X = [1, β_mkt] (Approach B, single beta column).
        "market" — X = [1, β_mkt].
        "sector" — X = [1, β_sector].
        "dual"   — X = [1, β_mkt, β_sector]. A4 diagnosis (2026-06-12): the topk
                   book carries a persistent net-negative PEER-factor beta bleeding
                   −17.7%/yr while corr(alpha, hedge-leg) ≈ 0 — the tilt, not the
                   signal, destroys tradeable PnL. β_mkt/β_sector are collinear
                   cross-sectionally; lstsq's least-norm solution still yields the
                   correct orthogonal projection, but ill-conditioned dates are
                   counted (and reported via diag_out) so alpha retention there
                   can be monitored.

    Names with an undefined β (warm-up window) are filled with the active-set mean
    per column; a column with no defined β at all that date is dropped from the
    design for that date only. Dates with too few active names (≤ n design columns),
    or where the projection annihilates the book (weights entirely in span(X)),
    are returned unchanged and counted.

    Args:
        weights:        (Date × Ticker) dollar-neutral weights.
        beta:           (Date × Ticker) trailing market betas (compute_rolling_beta).
        beta_sector:    (Date × Ticker) trailing sector betas.
        gross_exposure: target Σ|w| per active date after neutralisation.
        mode:           design selection, see above.
        use_kalman:     IMPROVEMENT_PLAN Step 3 — when True, each β column the design
                        ACTUALLY uses is replaced with a Kalman-filtered estimate
                        (KalmanBeta), tracking regime breaks without the lag of a
                        fixed lookback (audit C3: the filter must feed the column the
                        regression uses). mode="dual" filters BOTH columns — two
                        independent univariate filters (innovation covariance between
                        market and sector betas is ignored; sufficient at the 60d
                        smoothing scale). The OLS path (use_kalman=False) is unchanged.
        market_returns: (Date,) market returns — required when use_kalman=True and the
                        design uses the market beta.
        asset_returns:  (Date × Ticker) asset returns — required when use_kalman=True.
                        Pass FULL history so the filtered beta is warmed up before the book.
        sector_returns: (Date,) sector-proxy returns (e.g. equal-weight peer mean) —
                        required when use_kalman=True and a sector-beta design is in
                        effect.
        diag_out:       optional dict; when given, filled with a per-active-date
                        'records' list ({date, status, high_cond, max_abs_w}) for
                        downstream joins (e.g. alpha retention on high-cond days).

    Returns:
        weights: DataFrame (Date × Ticker), neutralised and rescaled.
    """
    if mode not in ("auto", "market", "sector", "dual"):
        raise ValueError(f"beta_neutralize: unknown mode '{mode}'")

    if use_kalman:
        if asset_returns is None:
            raise ValueError("beta_neutralize(use_kalman=True) requires asset_returns.")
        from phase6.kalman_hedge import KalmanBeta
        sector_design = (mode in ("sector", "dual")) or (
            mode == "auto" and (beta_sector is not None or sector_returns is not None))
        market_design = (mode in ("market", "dual")) or (
            mode == "auto" and not sector_design)
        if sector_design:
            # The Kalman filter must replace the column the regression actually
            # uses (audit C3). Fail loud rather than silently falling back to the
            # stale OLS sector beta.
            if sector_returns is None:
                raise ValueError(
                    "beta_neutralize(use_kalman=True) with a sector-beta design "
                    "requires sector_returns (the proxy series the betas are vs)."
                )
            beta_sector = KalmanBeta().fit(sector_returns, asset_returns)
        if market_design:
            if market_returns is None:
                raise ValueError(
                    "beta_neutralize(use_kalman=True) with a market-beta design "
                    "requires market_returns."
                )
            beta = KalmanBeta().fit(market_returns, asset_returns)

    # Resolve the design beta columns for the requested mode.
    if mode == "dual":
        if beta is None or beta_sector is None:
            raise ValueError("beta_neutralize(mode='dual') requires BOTH `beta` "
                             "and `beta_sector`.")
        design_cols = [beta, beta_sector]
    elif mode == "market":
        if beta is None:
            raise ValueError("beta_neutralize(mode='market') requires `beta`.")
        design_cols = [beta]
    elif mode == "sector":
        if beta_sector is None:
            raise ValueError("beta_neutralize(mode='sector') requires `beta_sector`.")
        design_cols = [beta_sector]
    else:  # "auto" — legacy: sector when available, else market.
        if beta is None and beta_sector is None:
            raise ValueError("beta_neutralize requires `beta` or `beta_sector` "
                             "(or use_kalman=True with the matching returns).")
        design_cols = [beta_sector if beta_sector is not None else beta]

    bs = [c.reindex(index=weights.index, columns=weights.columns).values
          for c in design_cols]
    w = weights.values
    out = np.zeros_like(w)
    n_cols_max = 1 + len(bs)                 # ones column + beta columns

    counters = {"min_names": 0, "annihilated": 0, "high_cond": 0,
                "col_dropped": 0, "no_beta": 0}
    records = [] if diag_out is not None else None

    def _record(t, status, high_cond=False, max_abs_w=np.nan):
        if records is not None:
            records.append({"date": weights.index[t], "status": status,
                            "high_cond": bool(high_cond),
                            "max_abs_w": float(max_abs_w)})

    for t in range(w.shape[0]):
        row = w[t]
        active = row != 0
        na = int(active.sum())
        if na == 0:                          # inactive day — not an event
            out[t] = row
            continue
        if na <= n_cols_max:                 # too few names for a non-trivial residual
            out[t] = row
            counters["min_names"] += 1
            _record(t, "passthrough_min_names")
            continue

        wa = row[active]
        cols = [np.ones(na)]
        for b in bs:
            ba = b[t, active].astype(float)
            if np.isnan(ba).any():
                m = np.nanmean(ba)
                if np.isnan(m):              # column has no beta at all this date
                    counters["col_dropped"] += 1
                    continue
                ba = np.where(np.isnan(ba), m, ba)
            cols.append(ba)
        if len(cols) == 1:                   # every beta column dropped → skip
            out[t] = row
            counters["no_beta"] += 1
            _record(t, "passthrough_no_beta")
            continue

        X = np.column_stack(cols)
        high_cond = np.linalg.cond(X) > 1e8
        if high_cond:
            counters["high_cond"] += 1

        coef, *_ = np.linalg.lstsq(X, wa, rcond=None)
        resid = wa - X @ coef

        gross = np.abs(resid).sum()
        if gross < 1e-12:                    # weights entirely in span(X) → keep original
            out[t] = row
            counters["annihilated"] += 1
            _record(t, "passthrough_annihilated", high_cond)
            continue
        scaled = resid * (gross_exposure / gross)
        out[t, active] = scaled
        _record(t, "neutralized", high_cond, np.abs(scaled).max())

    if any(counters.values()):
        print(f"[beta_neutralize mode={mode}] "
              f"passthrough<min-names: {counters['min_names']} | "
              f"annihilated: {counters['annihilated']} | "
              f"cond>1e8: {counters['high_cond']} | "
              f"col-dropped: {counters['col_dropped']} | "
              f"no-beta: {counters['no_beta']}")
    if diag_out is not None:
        diag_out["records"] = records
        diag_out["counters"] = counters

    return pd.DataFrame(out, index=weights.index, columns=weights.columns)


def apply_overlapping_tranches(daily_signals: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Portfolio = rolling mean of daily signals over the past `horizon` days.

    Each day T's signal is a mini-portfolio (tranche) held for `horizon` days.
    The live portfolio at T is the equal-weight average of all tranches T-horizon+1..T.
    Zero-signal days (gate fired) contribute 0 to the average, scaling total exposure
    down naturally during low-conviction regimes.
    """
    if horizon <= 1:
        return daily_signals
    return daily_signals.rolling(window=horizon, min_periods=1).mean()


def apply_rebalance_schedule(weights: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """
    Hold positions for `horizon` days: weights are refreshed every `horizon`
    rows and carried forward in between (overlapping holds collapse to the most
    recent decision). horizon=1 ⇒ daily rebalancing (no-op).
    """
    if horizon <= 1:
        return weights
    held = weights.copy()
    last = None
    for i, (idx, row) in enumerate(weights.iterrows()):
        if i % horizon == 0:
            last = row
        held.loc[idx] = last
    return held
