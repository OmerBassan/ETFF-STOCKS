"""
Tests for Phase 6 continuous Kelly position sizing (portfolio.kelly_long_short).

Verifies the analytical-baseline behaviour for the rank-IC→PnL gap:
  - sizing is inverse-variance: equal forecast, higher σ ⇒ smaller |weight|;
  - the book is dollar-neutral (Σw ≈ 0) and gross-normalised (Σ|w| ≈ gross);
  - warm-up / padded names (σ below floor) are dropped, not amplified by 1/σ²;
  - inactive (all-zero alpha) dates stay flat;
  - the soft per-name cap bounds concentration.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from phase6.portfolio import kelly_long_short  # noqa: E402


def _panels():
    dates = pd.date_range("2025-01-01", periods=2, freq="B")
    tickers = ["AAA", "BBB", "CCC", "DDD"]
    # Date 0 active; date 1 fully inactive (gated out → all zero alpha).
    alpha = pd.DataFrame(
        [[0.02, -0.02, 0.02, -0.02],
         [0.00, 0.00, 0.00, 0.00]],
        index=dates, columns=tickers,
    )
    sigma = pd.DataFrame(
        [[0.01, 0.01, 0.02, 0.02],
         [0.01, 0.01, 0.02, 0.02]],
        index=dates, columns=tickers,
    )
    return alpha, sigma, dates, tickers


def test_dollar_neutral_and_gross():
    alpha, sigma, dates, _ = _panels()
    w = kelly_long_short(alpha, sigma, gross_exposure=1.0, max_weight=1.0)
    # Active date: Σw ≈ 0, Σ|w| ≈ gross.
    np.testing.assert_allclose(w.loc[dates[0]].sum(), 0.0, atol=1e-12)
    np.testing.assert_allclose(w.loc[dates[0]].abs().sum(), 1.0, atol=1e-12)


def test_inverse_variance_tilt():
    """Same |alpha|, smaller σ ⇒ larger |weight| (∝ 1/σ²)."""
    alpha, sigma, dates, _ = _panels()
    w = kelly_long_short(alpha, sigma, gross_exposure=1.0, max_weight=1.0)
    row = w.loc[dates[0]]
    # AAA/BBB have σ=0.01, CCC/DDD σ=0.02 → 4× the inverse variance.
    assert abs(row["AAA"]) > abs(row["CCC"])
    np.testing.assert_allclose(abs(row["AAA"]) / abs(row["CCC"]), 4.0, rtol=1e-6)


def test_inactive_date_is_flat():
    alpha, sigma, dates, _ = _panels()
    w = kelly_long_short(alpha, sigma)
    assert (w.loc[dates[1]] == 0).all()


def test_sigma_floor_drops_warmup_names():
    """A name with σ below the floor is dropped, not blown up by 1/σ²."""
    alpha, sigma, dates, _ = _panels()
    sigma = sigma.copy()
    sigma.loc[dates[0], "AAA"] = 0.0          # warm-up / padded
    w = kelly_long_short(alpha, sigma, sigma_floor=1e-6, max_weight=1.0)
    assert w.loc[dates[0], "AAA"] == 0.0
    # Remaining book still balanced.
    np.testing.assert_allclose(w.loc[dates[0]].sum(), 0.0, atol=1e-12)


def test_soft_cap_bounds_concentration():
    """A single dominant low-σ name is bounded near max_weight."""
    dates = pd.date_range("2025-01-01", periods=1, freq="B")
    tickers = ["AAA", "BBB", "CCC"]
    alpha = pd.DataFrame([[0.10, -0.01, -0.01]], index=dates, columns=tickers)
    sigma = pd.DataFrame([[0.005, 0.02, 0.02]], index=dates, columns=tickers)
    w = kelly_long_short(alpha, sigma, gross_exposure=1.0, max_weight=0.5)
    # AAA would dominate uncapped; the soft cap keeps it close to the bound.
    assert abs(w.loc[dates[0], "AAA"]) <= 0.5 + 1e-9


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))
