"""
Tests for Phase 6 beta-neutralisation (portfolio.beta_neutralize / compute_rolling_beta).

Verifies the no-retrain fix for the Kelly book's market-beta breach:
  - the neutralised book is beta-neutral (Σ wᵢβᵢ ≈ 0) AND stays dollar-neutral;
  - gross exposure is preserved;
  - undefined (warm-up) betas don't break the fit;
  - degenerate dates (<3 names) pass through unchanged;
  - rolling beta recovers a known synthetic beta.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from phase6.portfolio import beta_neutralize, compute_rolling_beta  # noqa: E402


def _weights_and_beta():
    dates = pd.date_range("2025-01-01", periods=1, freq="B")
    tickers = ["AAA", "BBB", "CCC", "DDD"]
    # Dollar-neutral but NOT beta-neutral: longs sit on high-beta names.
    w = pd.DataFrame([[0.3, 0.2, -0.25, -0.25]], index=dates, columns=tickers)
    beta = pd.DataFrame([[1.5, 1.3, 0.4, 0.2]], index=dates, columns=tickers)
    return w, beta, dates


def test_makes_book_beta_neutral():
    w, beta, dates = _weights_and_beta()
    assert abs((w * beta).sum(axis=1).iloc[0]) > 0.1     # starts beta-exposed
    wn = beta_neutralize(w, beta, gross_exposure=1.0)
    net_beta = (wn * beta).sum(axis=1).iloc[0]
    np.testing.assert_allclose(net_beta, 0.0, atol=1e-10)


def test_stays_dollar_neutral_and_gross():
    w, beta, dates = _weights_and_beta()
    wn = beta_neutralize(w, beta, gross_exposure=1.0)
    np.testing.assert_allclose(wn.sum(axis=1).iloc[0], 0.0, atol=1e-10)
    np.testing.assert_allclose(wn.abs().sum(axis=1).iloc[0], 1.0, atol=1e-10)


def test_nan_beta_filled_not_broken():
    """A warm-up name with undefined beta must not NaN the whole row."""
    w, beta, dates = _weights_and_beta()
    beta = beta.copy()
    beta.loc[dates[0], "AAA"] = np.nan
    wn = beta_neutralize(w, beta, gross_exposure=1.0)
    assert np.isfinite(wn.values).all()
    np.testing.assert_allclose(wn.sum(axis=1).iloc[0], 0.0, atol=1e-10)


def test_too_few_names_passthrough():
    dates = pd.date_range("2025-01-01", periods=1, freq="B")
    tickers = ["AAA", "BBB"]
    w = pd.DataFrame([[0.5, -0.5]], index=dates, columns=tickers)
    beta = pd.DataFrame([[1.2, 0.8]], index=dates, columns=tickers)
    wn = beta_neutralize(w, beta)
    pd.testing.assert_frame_equal(wn, w)             # < 3 active → unchanged


def _dual_setup(n_names=6):
    """Independent market and peer betas over enough names for a dual design."""
    rng = np.random.default_rng(7)
    dates = pd.date_range("2025-01-01", periods=1, freq="B")
    tickers = [f"T{i}" for i in range(n_names)]
    raw = rng.normal(0, 0.3, n_names)
    w = pd.DataFrame([raw - raw.mean()], index=dates, columns=tickers)
    b_mkt = pd.DataFrame([rng.uniform(0.2, 1.8, n_names)], index=dates, columns=tickers)
    b_peer = pd.DataFrame([rng.uniform(0.2, 1.8, n_names)], index=dates, columns=tickers)
    return w, b_mkt, b_peer, dates


def test_dual_orthogonal_to_both_betas():
    w, b_mkt, b_peer, _ = _dual_setup()
    wn = beta_neutralize(w, b_mkt, beta_sector=b_peer, mode="dual",
                         gross_exposure=1.0)
    np.testing.assert_allclose(wn.sum(axis=1).iloc[0], 0.0, atol=1e-10)
    np.testing.assert_allclose((wn * b_mkt).sum(axis=1).iloc[0], 0.0, atol=1e-10)
    np.testing.assert_allclose((wn * b_peer).sum(axis=1).iloc[0], 0.0, atol=1e-10)
    np.testing.assert_allclose(wn.abs().sum(axis=1).iloc[0], 1.0, atol=1e-10)


def test_dual_collinear_betas_no_blowup():
    """β_peer = 2·β_mkt — lstsq least-norm must still give a finite orthogonal residual."""
    w, b_mkt, _, _ = _dual_setup()
    b_peer = 2.0 * b_mkt
    wn = beta_neutralize(w, b_mkt, beta_sector=b_peer, mode="dual",
                         gross_exposure=1.0)
    assert np.isfinite(wn.values).all()
    np.testing.assert_allclose(wn.sum(axis=1).iloc[0], 0.0, atol=1e-10)
    np.testing.assert_allclose((wn * b_mkt).sum(axis=1).iloc[0], 0.0, atol=1e-10)
    np.testing.assert_allclose((wn * b_peer).sum(axis=1).iloc[0], 0.0, atol=1e-10)


def test_dual_per_column_nan():
    """A NaN in one column only must not break the dual fit."""
    w, b_mkt, b_peer, dates = _dual_setup()
    b_peer = b_peer.copy()
    b_peer.loc[dates[0], "T0"] = np.nan
    wn = beta_neutralize(w, b_mkt, beta_sector=b_peer, mode="dual",
                         gross_exposure=1.0)
    assert np.isfinite(wn.values).all()
    np.testing.assert_allclose(wn.sum(axis=1).iloc[0], 0.0, atol=1e-10)


def test_dual_annihilation_passthrough():
    """Weights exactly in span([1, β_mkt, β_peer]) → projection kills them → passthrough."""
    _, b_mkt, b_peer, dates = _dual_setup()
    # w = 0.5·β_mkt − 0.3·β_peer + const, demeaned-free: lies in span(X) exactly.
    w_vec = 0.5 * b_mkt.values[0] - 0.3 * b_peer.values[0] + 0.1
    w = pd.DataFrame([w_vec], index=dates, columns=b_mkt.columns)
    wn = beta_neutralize(w, b_mkt, beta_sector=b_peer, mode="dual",
                         gross_exposure=1.0)
    pd.testing.assert_frame_equal(wn, w)


def test_dual_min_names_passthrough():
    """3 active names with a 3-column design → too few → unchanged."""
    w, b_mkt, b_peer, _ = _dual_setup(n_names=3)
    wn = beta_neutralize(w, b_mkt, beta_sector=b_peer, mode="dual")
    pd.testing.assert_frame_equal(wn, w)


def test_dual_requires_both_betas():
    w, b_mkt, _, _ = _dual_setup()
    try:
        beta_neutralize(w, b_mkt, mode="dual")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_auto_mode_matches_legacy_single_sector():
    """mode='auto' with beta_sector given must equal the single-sector projection."""
    w, b_mkt, b_peer, _ = _dual_setup()
    legacy = beta_neutralize(w, b_mkt, beta_sector=b_peer, gross_exposure=1.0)
    explicit = beta_neutralize(w, beta_sector=b_peer, mode="sector",
                               gross_exposure=1.0)
    pd.testing.assert_frame_equal(legacy, explicit)


def test_dual_diag_out_records():
    w, b_mkt, b_peer, _ = _dual_setup()
    diag = {}
    beta_neutralize(w, b_mkt, beta_sector=b_peer, mode="dual",
                    gross_exposure=1.0, diag_out=diag)
    assert diag["records"][0]["status"] == "neutralized"
    assert np.isfinite(diag["records"][0]["max_abs_w"])
    assert "counters" in diag


def test_rolling_beta_recovers_known_beta():
    """r_i = 2·r_mkt + tiny noise ⇒ rolling beta ≈ 2."""
    rng = np.random.default_rng(0)
    dates = pd.date_range("2024-01-01", periods=120, freq="B")
    mkt = pd.Series(rng.normal(0, 0.01, 120), index=dates)
    ret = pd.DataFrame({
        "MKT": mkt,
        "LEV": 2.0 * mkt + rng.normal(0, 1e-5, 120),
    }, index=dates)
    beta = compute_rolling_beta(ret, ret["MKT"], lookback=60, min_periods=20)
    np.testing.assert_allclose(beta["LEV"].iloc[-1], 2.0, atol=0.05)
    np.testing.assert_allclose(beta["MKT"].iloc[-1], 1.0, atol=1e-6)


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))
