"""
Tests for the RMT eigenportfolio residual engine (factor_model.py, "eigen").

The headline test is anti-correlation recovery: two assets with OPPOSITE loadings
on a shared latent factor must both have that factor removed from their residual —
the exact case the equal-weight asset_class mean washes out and fails on.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from phase2.factor_model import compute_residuals, _mp_num_factors  # noqa: E402


def _cross_class_panel(n_days=340, n_assets=30, seed=1):
    """
    Panel with a market factor + two SIGNED latent factors spanning the universe.

    F1 is a risk-on/risk-off mode: the first half of assets load +1, the second
    half −1 (so the equal-weight mean of all assets ≈ 0 on F1 — it cannot capture
    it). Returns the panel, the latent factors, and the per-asset noise.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2018-01-01", periods=n_days, freq="B")

    r_mkt = rng.normal(0, 0.010, n_days)            # market (SPY)
    F1 = rng.normal(0, 0.010, n_days)               # signed cross-asset mode
    F2 = rng.normal(0, 0.008, n_days)               # second mode

    half = n_assets // 2
    L1 = np.concatenate([np.ones(half), -np.ones(n_assets - half)])   # +1 / −1
    L2 = rng.choice([-1.0, 1.0], size=n_assets)
    b = rng.normal(1.0, 0.1, n_assets)              # market betas

    cols = {"SPY": r_mkt.copy()}
    noise = {}
    for i in range(n_assets):
        eps = rng.normal(0, 0.003, n_days)
        noise[f"A{i:02d}"] = eps
        cols[f"A{i:02d}"] = b[i] * r_mkt + L1[i] * F1 + L2[i] * F2 + eps

    returns_wide = pd.DataFrame(cols, index=dates)
    asset_class = pd.Series({c: "Equity" for c in returns_wide.columns})
    factors = pd.DataFrame({"mkt": r_mkt, "F1": F1, "F2": F2}, index=dates)
    return returns_wide, asset_class, factors, noise, L1


def test_anticorrelation_recovery_eigen_vs_assetclass():
    """
    Two oppositely-loaded assets (A00: +F1, A15: −F1). The eigen residual removes
    F1 from BOTH; the equal-weight asset_class mean (≈0 on F1) cannot, so it leaves
    F1 in — proving the aggregation failure the eigen method fixes.
    """
    rw, ac, factors, _, L1 = _cross_class_panel()
    assert L1[0] > 0 and L1[15] < 0          # opposite loadings on F1
    F1 = factors["F1"]

    eigen = compute_residuals(rw, ac, window=160, min_periods=80,
                              factor_method="eigen", min_pca_assets=20, k_max=8)
    legacy = compute_residuals(rw, ac, window=160, min_periods=80,
                               factor_method="asset_class")

    warm = eigen.index[200:]
    f1 = F1.loc[warm].values
    for asset in ["A00", "A15"]:
        c_eigen = abs(np.corrcoef(eigen.loc[warm, asset].values, f1)[0, 1])
        c_legacy = abs(np.corrcoef(legacy.loc[warm, asset].values, f1)[0, 1])
        assert c_eigen < 0.20, f"eigen left F1 in {asset}: corr={c_eigen:.2f}"
        assert c_legacy > 0.50, f"legacy should retain F1 in {asset}: corr={c_legacy:.2f}"


def test_eigen_residual_is_neutral_to_all_factors():
    """Eigen residual ≈ idiosyncratic noise: ⟂ market and both latent factors."""
    rw, ac, factors, noise, _ = _cross_class_panel()
    resid = compute_residuals(rw, ac, window=160, min_periods=80,
                              factor_method="eigen", min_pca_assets=20, k_max=8)
    warm = resid.index[200:]
    for asset in ["A00", "A07", "A22"]:
        r = resid.loc[warm, asset].values
        # Removed: correlation to every common factor is near zero.
        for f in ["mkt", "F1", "F2"]:
            assert abs(np.corrcoef(r, factors.loc[warm, f].values)[0, 1]) < 0.20
        # Retained: the residual tracks the injected idiosyncratic noise.
        eps = pd.Series(noise[asset], index=rw.index).loc[warm].values
        assert np.corrcoef(r, eps)[0, 1] > 0.85


def test_mp_num_factors_recovers_rank():
    """Marchenko–Pastur count recovers the true number of strong factors."""
    rng = np.random.default_rng(3)
    W, N, r = 200, 40, 3
    F = rng.normal(size=(W, r))
    L = rng.normal(size=(r, N))
    X = F @ L + 0.05 * rng.normal(size=(W, N))      # strong rank-3 + faint noise
    Z = (X - X.mean(0)) / X.std(0)
    assert _mp_num_factors(Z, k_max=8) == r


def test_no_lookahead_eigen():
    """Mutating returns strictly after t must not change the eigen residual at ≤ t."""
    rw, ac, _, _, _ = _cross_class_panel()
    base = compute_residuals(rw, ac, window=160, min_periods=80, factor_method="eigen")
    cut = 260
    tampered = rw.copy()
    tampered.iloc[cut + 1:] += 999.0
    after = compute_residuals(tampered, ac, window=160, min_periods=80, factor_method="eigen")
    pd.testing.assert_frame_equal(base.iloc[:cut + 1], after.iloc[:cut + 1])


def test_degrades_to_market_only_when_too_few_assets():
    """
    With fewer than min_pca_assets, the eigen path runs no PCA and the residual
    equals the market-only (Stage-A) residual.
    """
    rng = np.random.default_rng(5)
    n = 320
    dates = pd.date_range("2018-01-01", periods=n, freq="B")
    r_mkt = rng.normal(0, 0.01, n)
    cols = {"SPY": r_mkt.copy()}
    for i in range(5):                               # only 5 assets → < min_pca_assets
        cols[f"A{i}"] = (1 + 0.1 * i) * r_mkt + rng.normal(0, 0.003, n)
    rw = pd.DataFrame(cols, index=dates)
    ac = pd.Series({c: "Equity" for c in rw.columns})

    eigen = compute_residuals(rw, ac, window=120, min_periods=60,
                              factor_method="eigen", min_pca_assets=20)
    market = compute_residuals(rw, ac, window=120, min_periods=60, factor_method="market")

    warm = eigen.index[150:]
    assert eigen.loc[warm].notna().all().all()
    # No eigen factors extracted → identical to the market-only residual.
    np.testing.assert_allclose(eigen.loc[warm].values, market.loc[warm].values, atol=1e-8)


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))
