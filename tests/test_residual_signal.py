"""
Tests for the Phase 6 residual signal logic (signal_generator.py) — M3.

Verifies the residual-space behaviour locked in PLAN.md §3 Option 1:
  - alpha trades the predicted residual directly (no cross-sectional de-mean);
  - excluded/untradeable tickers (e.g. SPY) never enter the book;
  - event gating zeroes non-shock dates;
  - the naive baseline fades residual shocks and respects the mask.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from phase6.signal_generator import build_alpha, naive_reversion_alpha, detect_shock_days  # noqa: E402


def _panels():
    dates = pd.date_range("2025-01-01", periods=3, freq="B")
    tickers = ["SPY", "AAA", "BBB", "CCC"]
    pred = pd.DataFrame(
        [[0.01, 0.02, -0.03, 0.005],
         [0.00, -0.01, 0.04, -0.02],
         [0.02, 0.03, 0.01, -0.04]],
        index=dates, columns=tickers,
    )
    # Residual z-scores; day 2 has a >2σ dislocation in BBB.
    z = pd.DataFrame(
        [[0.1, 0.5, -0.4, 0.2],
         [0.0, 0.3, 2.5, -0.1],
         [0.2, 0.4, 0.1, -0.3]],
        index=dates, columns=tickers,
    )
    mask = pd.DataFrame(1, index=dates, columns=tickers)
    return pred, z, mask, dates, tickers


def test_no_demean_trades_raw_prediction():
    """With demean=False, active-date alpha equals the masked prediction."""
    pred, z, mask, dates, _ = _panels()
    alpha = build_alpha(pred, z, mask, sigma_threshold=2.0, event_gating=False, demean=False)
    # No gating, full mask → alpha is exactly pred (no row de-mean applied).
    pd.testing.assert_frame_equal(alpha, pred.astype(float))


def test_demean_is_dollar_neutral_rows():
    """Legacy demean=True path zeroes each active row's cross-sectional mean."""
    pred, z, mask, _, _ = _panels()
    alpha = build_alpha(pred, z, mask, event_gating=False, demean=True)
    np.testing.assert_allclose(alpha.sum(axis=1).values, 0.0, atol=1e-12)


def test_excluded_ticker_never_trades():
    """SPY masked out → its alpha column is all zeros, others survive."""
    pred, z, mask, _, _ = _panels()
    mask = mask.copy()
    mask["SPY"] = 0
    alpha = build_alpha(pred, z, mask, event_gating=False, demean=False)
    assert (alpha["SPY"] == 0).all()
    assert (alpha["AAA"] != 0).any()


def test_event_gating_zeroes_calm_dates():
    """Only the date with a >2σ residual shock stays active under gating."""
    pred, z, mask, dates, _ = _panels()
    active = detect_shock_days(z, threshold=2.0, min_shocks=1)
    assert active.tolist() == [False, True, False]

    alpha = build_alpha(pred, z, mask, sigma_threshold=2.0, event_gating=True,
                        min_shocks=1, demean=False)
    # Calm dates fully zeroed; the shock date keeps its (masked) predictions.
    assert (alpha.loc[dates[0]] == 0).all()
    assert (alpha.loc[dates[2]] == 0).all()
    assert (alpha.loc[dates[1]] != 0).any()


def test_naive_baseline_fades_residual_shock():
    """Baseline shorts an up-dislocation, buys a down one, respects the mask."""
    pred, z, mask, dates, _ = _panels()
    mask = mask.copy()
    mask["SPY"] = 0
    base = naive_reversion_alpha(z, mask, sigma_threshold=2.0)
    # BBB spiked +2.5σ on day 2 → short it.
    assert base.loc[dates[1], "BBB"] == -1.0
    # No other shocks → zeros elsewhere; SPY excluded everywhere.
    assert (base["SPY"] == 0).all()
    assert (base.loc[dates[0]] == 0).all()


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))
