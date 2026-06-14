"""
Wavelet feature calculator for Phase 2.
Decomposes per-asset return series into 4 frequency bands via DWT.

IMPROVEMENT_PLAN Step 1 (07_architectural_audit.md): the cD1 (1-2 day high-frequency
detail) band was previously dropped as "noise". That exclusion is exactly what blinded
the sparse ALiBi attention to the idiosyncratic price shocks it is built to exploit, so
cD1 is reintroduced as the `Wavelet_HF_Norm` feature.

CAUSALITY (read this before touching the defaults)
---------------------------------------------------
A decimated DWT reconstructed with ``pywt.waverec`` over the *whole* series is
**non-causal and shift-variant**: the reconstructed band value at day t depends on
filter taps that straddle t on both sides, so it leaks ``returns[t+1], returns[t+2], …``
into the feature at t. For db4 at level 3 the leak reaches ~20-25 days into the future.

Because the prediction edge (last day of the input window) sits right next to the
T+1..T+5 target, the non-causal band at that edge smears the answer into the feature
during training, then is computed from a one-sided boundary at live inference — a
train/serve distribution skew that matches the documented OOS signal inversion.

`calculate_wavelet_features(..., causal=True)` (the default) fixes this by decomposing
only the trailing window ending at t and taking the last reconstructed sample, so the
feature at t depends on no data after t. `causal=False` keeps the legacy full-series
path for A/B comparison and for the leak-detection test (`tests/test_wavelet_causal.py`).
"""

import numpy as np
import pandas as pd
import logging
import warnings
import pywt

logger = logging.getLogger(__name__)

_WAVELET = 'db4'
_LEVEL = 3
# IMPROVEMENT_PLAN Step 1 (07_architectural_audit.md): compressed 180 → 30 so the band
# Z-scores track acute regime shifts rather than smoothing them over a half-year.
_ROLL_WINDOW = 30
_ROLL_MIN_PERIODS = 30
_CLIP = 4.0

# Causal sliding-DWT window (trailing days used to estimate the band at each day t).
_CAUSAL_WINDOW = 180
_CAUSAL_MIN_PERIODS = 30


def _reconstruct_band(coeffs: list, band_idx: int, wavelet: str, n: int) -> np.ndarray:
    """Reconstruct a single frequency band from DWT coefficients."""
    zeroed = [np.zeros_like(c) for c in coeffs]
    zeroed[band_idx] = coeffs[band_idx]
    rec = pywt.waverec(zeroed, wavelet)
    return rec[:n]


def _dwt_bands(
    series: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply 3-level DWT and return (trend, medium, short, hf) reconstructions.

    cD1 (1-2 day high-frequency detail) is now retained as `hf` per IMPROVEMENT_PLAN
    Step 1 — it carries the idiosyncratic shocks the ALiBi attention exploits.

    NON-CAUSAL: decomposes the full series, so band[t] depends on future samples.
    Retained only for the legacy `causal=False` path and the leak-detection test.
    """
    coeffs = pywt.wavedec(series, _WAVELET, level=_LEVEL)
    # coeffs = [cA3, cD3, cD2, cD1]
    n = len(series)
    trend = _reconstruct_band(coeffs, 0, _WAVELET, n)   # cA3 — macro trend
    medium = _reconstruct_band(coeffs, 1, _WAVELET, n)  # cD3 — medium cycles
    short = _reconstruct_band(coeffs, 2, _WAVELET, n)   # cD2 — short cycles
    hf = _reconstruct_band(coeffs, 3, _WAVELET, n)      # cD1 — 1-2 day HF shocks
    return trend, medium, short, hf


def _causal_bands(
    series: np.ndarray,
    window: int = _CAUSAL_WINDOW,
    min_periods: int = _CAUSAL_MIN_PERIODS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Causal per-day DWT band values.

    For each day t, run the DWT on ONLY ``series[max(0, t-window+1) : t+1]`` and keep
    the **last** reconstructed sample of each band. The feature at t therefore depends
    on no data after t — and it reproduces the exact one-sided boundary present at live
    inference, eliminating the train/serve skew of the full-series transform.

    NaN handling: gaps inside the trailing window are linearly interpolated using only
    in-window (≤ t) values; days where t itself is NaN, or where the window holds fewer
    than max(min_periods, 2**level) valid points, emit 0 (masked downstream).

    Cost is O(n_days · window) DWTs per asset — heavier than the one-shot transform, but
    this is a one-time Phase-2 precompute and correctness dominates here.
    """
    n = len(series)
    trend = np.zeros(n, dtype=np.float64)
    medium = np.zeros(n, dtype=np.float64)
    short = np.zeros(n, dtype=np.float64)
    hf = np.zeros(n, dtype=np.float64)

    valid = ~np.isnan(series)
    floor = max(min_periods, 2 ** _LEVEL)

    for t in range(n):
        if not valid[t]:
            continue  # current day missing → 0 (masked)
        lo = max(0, t - window + 1)
        win = series[lo:t + 1]
        win_valid = ~np.isnan(win)
        if int(win_valid.sum()) < floor:
            continue

        if win_valid.all():
            filled = win  # fast path: no gaps, avoid pandas overhead
        else:
            # interpolate using only in-window (≤ t) values — never reaches past t
            filled = (
                pd.Series(win)
                .interpolate(method='linear', limit_direction='both')
                .fillna(0.0)
                .values
            )

        # Warm-up windows (length near the floor) legitimately hit boundary effects;
        # the value is normalized/masked downstream, so silence the expected warning.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Level value of .* is too high")
            coeffs = pywt.wavedec(filled, _WAVELET, level=_LEVEL)
        m = len(filled)
        trend[t] = _reconstruct_band(coeffs, 0, _WAVELET, m)[-1]
        medium[t] = _reconstruct_band(coeffs, 1, _WAVELET, m)[-1]
        short[t] = _reconstruct_band(coeffs, 2, _WAVELET, m)[-1]
        hf[t] = _reconstruct_band(coeffs, 3, _WAVELET, m)[-1]  # cD1 — 1-2 day HF shocks

    return trend, medium, short, hf


def _normalize_band(wide: pd.DataFrame) -> pd.DataFrame:
    """Rolling (causal) Z-score normalization. Wavelet bands have no NaN here."""
    roll_mean = wide.rolling(_ROLL_WINDOW, min_periods=_ROLL_MIN_PERIODS).mean()
    roll_std = (
        wide.rolling(_ROLL_WINDOW, min_periods=_ROLL_MIN_PERIODS)
        .std()
        .fillna(1e-6)
        .replace(0, 1e-6)
    )
    return ((wide - roll_mean) / roll_std).clip(-_CLIP, _CLIP).fillna(0)


def calculate_wavelet_features(
    returns_df: pd.DataFrame,
    causal: bool = True,
) -> pd.DataFrame:
    """
    Compute DWT-based frequency features per asset.

    Args:
        returns_df: Multi-index (Date, Ticker) DataFrame with 'Return' column.
        causal:     True (default) → leak-free trailing-window DWT (production).
                    False          → legacy full-series transform (non-causal; for
                                     A/B and the leak-detection test only).

    Returns:
        Multi-index DataFrame with columns:
            Wavelet_Trend_Norm, Wavelet_Medium_Norm, Wavelet_Short_Norm, Wavelet_HF_Norm
    """
    mode = "causal trailing-window" if causal else "NON-CAUSAL full-series (legacy)"
    logger.info(f"Calculating wavelet features (db4, level=3, {mode})...")
    prices_wide = returns_df['Return'].unstack()  # (Date × Ticker)
    n_days, n_tickers = prices_wide.shape

    trend_mat = np.zeros((n_days, n_tickers), dtype=np.float32)
    medium_mat = np.zeros((n_days, n_tickers), dtype=np.float32)
    short_mat = np.zeros((n_days, n_tickers), dtype=np.float32)
    hf_mat = np.zeros((n_days, n_tickers), dtype=np.float32)

    for i, ticker in enumerate(prices_wide.columns):
        raw = prices_wide[ticker].values.astype(np.float64)
        valid = ~np.isnan(raw)

        if valid.sum() < 2 ** _LEVEL:
            logger.warning(f"  {ticker}: insufficient data, skipping wavelet")
            continue

        if causal:
            # Each day uses only its trailing window → no future leakage.
            trend, medium, short, hf = _causal_bands(raw)
        else:
            # Legacy: interpolate NaN for DWT computation, zero-out afterward.
            filled = pd.Series(raw).interpolate(method='linear', limit_direction='both').fillna(0).values
            trend, medium, short, hf = _dwt_bands(filled)
            trend[~valid] = 0.0
            medium[~valid] = 0.0
            short[~valid] = 0.0
            hf[~valid] = 0.0

        trend_mat[:, i] = trend
        medium_mat[:, i] = medium
        short_mat[:, i] = short
        hf_mat[:, i] = hf

    idx = prices_wide.index
    cols = prices_wide.columns

    trend_wide = pd.DataFrame(trend_mat, index=idx, columns=cols)
    medium_wide = pd.DataFrame(medium_mat, index=idx, columns=cols)
    short_wide = pd.DataFrame(short_mat, index=idx, columns=cols)
    hf_wide = pd.DataFrame(hf_mat, index=idx, columns=cols)

    logger.info("  Normalizing wavelet bands...")
    trend_norm = _normalize_band(trend_wide)
    medium_norm = _normalize_band(medium_wide)
    short_norm = _normalize_band(short_wide)
    hf_norm = _normalize_band(hf_wide)

    result = pd.concat([
        trend_norm.stack().to_frame('Wavelet_Trend_Norm'),
        medium_norm.stack().to_frame('Wavelet_Medium_Norm'),
        short_norm.stack().to_frame('Wavelet_Short_Norm'),
        hf_norm.stack().to_frame('Wavelet_HF_Norm'),
    ], axis=1)

    logger.info(f"✓ Wavelet features computed: {result.shape}")
    return result
