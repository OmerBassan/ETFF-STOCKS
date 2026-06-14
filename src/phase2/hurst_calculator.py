"""
Rolling Hurst exponent calculator for Phase 2.
Uses R/S analysis per asset over a rolling window.
H > 0.5 → trending (persistent)
H < 0.5 → mean-reverting (anti-persistent)
H ≈ 0.5 → random walk
"""

import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)

_WINDOW = 180
_MIN_PERIODS = 90


def _rs_hurst(arr: np.ndarray) -> float:
    """Single-scale R/S Hurst estimate for a fixed-length window."""
    valid = arr[~np.isnan(arr)]
    if len(valid) < 20:
        return 0.5
    mean = np.mean(valid)
    deviation = np.cumsum(valid - mean)
    R = np.max(deviation) - np.min(deviation)
    S = np.std(valid, ddof=1)
    if S < 1e-10 or R <= 0:
        return 0.5
    return float(np.clip(np.log(R / S) / np.log(len(valid)), 0.0, 1.0))


def calculate_hurst_features(returns_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute rolling Hurst exponent per asset via R/S analysis.

    Args:
        returns_df: Multi-index (Date, Ticker) DataFrame with 'Return' column.

    Returns:
        Multi-index DataFrame with column 'Hurst' ∈ [0, 1].
        NaN positions (insufficient history) are filled with 0.5 (random walk prior).
    """
    logger.info(f"Calculating rolling Hurst exponent (window={_WINDOW}, min_periods={_MIN_PERIODS})...")

    wide = returns_df['Return'].unstack()  # (Date × Ticker)

    hurst_wide = wide.rolling(window=_WINDOW, min_periods=_MIN_PERIODS).apply(
        _rs_hurst, raw=True
    )

    # Fill early rows (insufficient history) with random walk prior
    hurst_wide = hurst_wide.fillna(0.5)

    result = hurst_wide.stack().to_frame('Hurst')

    valid_count = (result['Hurst'] != 0.5).sum()
    logger.info(f"✓ Hurst computed: {valid_count}/{len(result)} non-default values")
    logger.info(f"  Range: [{result['Hurst'].min():.3f}, {result['Hurst'].max():.3f}]  Mean: {result['Hurst'].mean():.3f}")

    return result
