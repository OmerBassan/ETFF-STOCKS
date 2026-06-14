"""
Phase 6: Signal Generation

Turns the model's per-date forecasts into a cross-sectional alpha matrix
(Date × Ticker), optionally gated to >2σ market-stress events.

Inputs are wide matrices aligned on a common (Date × Ticker) grid:
    pred        : predicted forward return used for ranking (signal_horizon)
    z_score     : Return_Normalized (used for shock detection)
    mask        : 1 = valid/tradeable, 0 = missing (pre-inception / gap)
"""

import numpy as np
import pandas as pd


def detect_shock_days(z_score: pd.DataFrame, threshold: float,
                      min_shocks: int) -> pd.Series:
    """
    Boolean per-date flag: True when ≥ min_shocks assets breach ±threshold σ.

    Returns a Series indexed by Date.
    """
    shocks_per_day = (z_score.abs() >= threshold).sum(axis=1)
    return shocks_per_day >= min_shocks


def build_alpha(pred: pd.DataFrame,
                z_score: pd.DataFrame,
                mask: pd.DataFrame,
                sigma_threshold: float = 2.0,
                event_gating: bool = True,
                min_shocks: int = 1,
                demean: bool = False) -> pd.DataFrame:
    """
    Produce the per-date alpha matrix from the model's forecasts.

    In **residual space** (PLAN.md §3 Option 1) the prediction is the forecast
    *residual* — already market/peer-neutral — so alpha is just the (masked,
    event-gated) predicted residual and `demean=False`. Neutrality comes from the
    residual itself plus the dollar-neutral portfolio construction downstream.

    Set `demean=True` to recover the legacy raw-return behaviour, where each row
    is cross-sectionally de-meaned to force a dollar-neutral signal.

    When event_gating is on, rows that are not part of a market-stress event
    (≥ min_shocks assets breaching ±sigma_threshold on `z_score`) are zeroed —
    the strategy only trades around >2σ residual dislocations (HW1 §1.1).

    Returns:
        alpha: DataFrame (Date × Ticker), NaN-free, 0 on inactive dates.
    """
    pred = pred.copy()

    # Mask out untradeable cells (missing data, or excluded tickers like SPY) so
    # they never enter the ranking.
    valid = mask.astype(bool)
    pred = pred.where(valid)

    if demean:
        # Cross-sectional de-mean (row-wise) → dollar-neutral raw signal.
        row_mean = pred.mean(axis=1)
        alpha = pred.sub(row_mean, axis=0)
    else:
        # Residual is already factor-neutral; trade the predicted residual directly.
        alpha = pred

    alpha = alpha.where(valid)            # keep invalid cells as NaN
    alpha = alpha.fillna(0.0)

    if event_gating:
        active = detect_shock_days(z_score, sigma_threshold, min_shocks)
        alpha = alpha.mul(active.astype(float), axis=0)

    return alpha


def apply_confidence_gate(
    alpha: pd.DataFrame,
    z_score: pd.DataFrame,
    confidence_metric: str = "pred_spread",
    confidence_threshold: float = 0.0,
    dispersion_lookback: int = 20,
) -> pd.DataFrame:
    """Zero alpha rows on low-conviction days for overlapping-tranche execution.

    confidence_metric:
        "pred_spread" — cross-sectional std of active (non-zero) alpha per day.
        "dispersion"  — rolling mean of cross-sectional std(Residual_Normalized).
        "both"        — both metrics must exceed their respective thresholds.

    confidence_threshold:
        Percentile [0, 1). 0.0 = disabled. 0.25 = trade only top-75% of days.
        Threshold computed over all test-window dates (mild in-sample look-ahead,
        acceptable for hyperparameter calibration).
    """
    if confidence_threshold <= 0.0:
        return alpha

    alpha = alpha.copy()

    def _active_std(row):
        v = row[row != 0].dropna()
        return float(v.std()) if len(v) >= 2 else 0.0

    scores_spread = alpha.apply(_active_std, axis=1)
    daily_disp = z_score.std(axis=1)
    scores_disp = (
        daily_disp
        .rolling(window=dispersion_lookback, min_periods=1)
        .mean()
        .reindex(alpha.index)
        .fillna(0.0)
    )

    # Expanding quantile: threshold at date t uses only scores[0..t-1].
    # shift(1) prevents same-day look-ahead (today's score doesn't set today's bar).
    # First 4 days have no history → fillna(0.0) so the gate always passes.
    thr_spread = (
        scores_spread
        .expanding(min_periods=5)
        .quantile(confidence_threshold)
        .shift(1)
        .fillna(0.0)
    )
    thr_disp = (
        scores_disp
        .expanding(min_periods=5)
        .quantile(confidence_threshold)
        .shift(1)
        .fillna(0.0)
    )

    if confidence_metric == "pred_spread":
        gate_mask = scores_spread >= thr_spread
    elif confidence_metric == "dispersion":
        gate_mask = scores_disp >= thr_disp
    else:  # "both"
        gate_mask = (scores_spread >= thr_spread) & (scores_disp >= thr_disp)

    alpha.loc[~gate_mask] = 0.0
    return alpha


def naive_reversion_alpha(z_score: pd.DataFrame,
                          mask: pd.DataFrame,
                          sigma_threshold: float = 2.0) -> pd.DataFrame:
    """
    Baseline alpha: fade the shock. An asset that spiked up (z ≥ +2) is shorted,
    one that crashed (z ≤ −2) is bought, expecting mean reversion. Assets with
    no shock get 0. This is the naive benchmark the model must beat (criterion 1).
    """
    valid = mask.astype(bool)
    z = z_score.where(valid).fillna(0.0)
    shock = z.abs() >= sigma_threshold
    alpha = (-np.sign(z)).where(shock, 0.0)
    return alpha
