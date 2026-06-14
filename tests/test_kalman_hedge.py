"""
Tests for the Kalman hedge path (IMPROVEMENT_PLAN Step 3 / audit C3).

Audit C3 found that beta_neutralize(use_kalman=True) fitted a Kalman MARKET beta
and then dropped it from the design whenever beta_sector was supplied — making the
flag a silent no-op on every real backtest (SPY is in all sector parquets, so
beta_sector is always built). These tests pin the fixed contract:

  - use_kalman=True with a sector-beta design actually CHANGES the weights
    (vs the OLS sector-beta path);
  - the Kalman-neutralised book is orthogonal to the Kalman beta, dollar-neutral,
    and gross-preserving;
  - a sector-beta design without sector_returns fails loud (no silent OLS fallback);
  - KalmanBeta.fit tracks a known beta regime break faster than 60d rolling OLS.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from phase6.kalman_hedge import KalmanBeta                              # noqa: E402
from phase6.portfolio import beta_neutralize, compute_rolling_beta     # noqa: E402


def _synthetic_book(n_days=250, n_assets=8, seed=0):
    """Full-history returns + a dollar-neutral book on the last 30 dates."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="B")
    tickers = [f"S{i}" for i in range(n_assets)]

    sector = pd.Series(rng.normal(0, 0.01, n_days), index=dates)
    true_beta = np.linspace(0.5, 1.5, n_assets)
    idio = rng.normal(0, 0.005, (n_days, n_assets))
    asset_ret = pd.DataFrame(
        sector.values[:, None] * true_beta[None, :] + idio,
        index=dates, columns=tickers,
    )

    book_dates = dates[-30:]
    w = pd.DataFrame(rng.normal(0, 1, (30, n_assets)), index=book_dates, columns=tickers)
    w = w.sub(w.mean(axis=1), axis=0)
    w = w.div(w.abs().sum(axis=1), axis=0)

    beta_sector_ols = compute_rolling_beta(asset_ret, sector, lookback=60, min_periods=20)
    return w, asset_ret, sector, beta_sector_ols


def test_use_kalman_changes_weights():
    """The regression test the audit asked for: kalman on != kalman off."""
    w, asset_ret, sector, beta_sector_ols = _synthetic_book()

    w_ols = beta_neutralize(w, beta_sector=beta_sector_ols, gross_exposure=1.0)
    w_kal = beta_neutralize(
        w, beta_sector=beta_sector_ols, gross_exposure=1.0,
        use_kalman=True, asset_returns=asset_ret, sector_returns=sector,
    )
    diff = (w_ols - w_kal).abs().to_numpy().max()
    assert diff > 1e-6, "use_kalman=True produced identical weights — the no-op is back"


def test_kalman_book_orthogonal_to_kalman_beta():
    """Σ wᵢ·β_kalman,ᵢ ≈ 0 per date; book stays dollar-neutral with unit gross."""
    w, asset_ret, sector, _ = _synthetic_book()
    beta_kal = KalmanBeta().fit(sector, asset_ret)

    w_kal = beta_neutralize(
        w, gross_exposure=1.0,
        use_kalman=True, asset_returns=asset_ret, sector_returns=sector,
    )
    net_beta = (w_kal * beta_kal.reindex(w_kal.index)).sum(axis=1)
    np.testing.assert_allclose(net_beta.values, 0.0, atol=1e-8)
    np.testing.assert_allclose(w_kal.sum(axis=1).values, 0.0, atol=1e-8)
    np.testing.assert_allclose(w_kal.abs().sum(axis=1).values, 1.0, atol=1e-8)


def test_sector_design_without_sector_returns_fails_loud():
    """Silent OLS fallback is exactly the C3 bug class — must raise instead."""
    w, asset_ret, sector, beta_sector_ols = _synthetic_book()
    with pytest.raises(ValueError, match="sector_returns"):
        beta_neutralize(
            w, beta_sector=beta_sector_ols,
            use_kalman=True, asset_returns=asset_ret,
            market_returns=sector,   # market series alone must not satisfy a sector design
        )


def test_market_design_uses_kalman_market_beta():
    """Without a sector design, use_kalman filters the market beta and uses it."""
    w, asset_ret, market, _ = _synthetic_book()
    beta_ols = compute_rolling_beta(asset_ret, market, lookback=60, min_periods=20)

    w_ols = beta_neutralize(w, beta_ols, gross_exposure=1.0)
    w_kal = beta_neutralize(
        w, beta_ols, gross_exposure=1.0,
        use_kalman=True, asset_returns=asset_ret, market_returns=market,
    )
    diff = (w_ols - w_kal).abs().to_numpy().max()
    assert diff > 1e-6


def test_kalman_tracks_regime_break_faster_than_ols():
    """β jumps 1.0 → 2.0 mid-sample; 20 days later the Kalman estimate must be
    closer to 2.0 than the 60d rolling OLS (the lag the research report targets)."""
    rng = np.random.default_rng(1)
    n = 240
    dates = pd.date_range("2024-01-01", periods=n, freq="B")
    mkt = pd.Series(rng.normal(0, 0.01, n), index=dates)
    beta_path = np.where(np.arange(n) < 120, 1.0, 2.0)
    ret = pd.DataFrame(
        {"X": beta_path * mkt.values + rng.normal(0, 0.002, n)}, index=dates
    )

    kal = KalmanBeta().fit(mkt, ret)["X"]
    ols = compute_rolling_beta(ret, mkt, lookback=60, min_periods=20)["X"]

    probe = 140  # 20 trading days after the break
    assert abs(kal.iloc[probe] - 2.0) < abs(ols.iloc[probe] - 2.0), (
        f"Kalman ({kal.iloc[probe]:.3f}) should out-track 60d OLS "
        f"({ols.iloc[probe]:.3f}) after a regime break"
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
