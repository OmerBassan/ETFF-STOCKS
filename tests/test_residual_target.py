"""
Tests for the Phase 2 residual engine (factor_model.py) — PLAN.md §7.

Covers:
  1. Recovery: rolling OLS recovers known α/β on synthetic data and
     residual == return − fitted.
  2. No look-ahead: residual at t is unchanged when *future* returns are
     mutated (the trailing window never reads the future).
  3. Sanity: residuals are ~zero-mean per asset and singleton asset_classes
     fall back to a market-only residual.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Make `src` importable when run as `pytest tests/` or directly.
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from phase2.factor_model import compute_residuals, build_group_factors  # noqa: E402


def _synthetic_panel(n_days=400, seed=0):
    """Build a panel where each asset is a known linear function of factors."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2018-01-01", periods=n_days, freq="B")

    r_mkt = rng.normal(0, 0.01, n_days)
    # Two asset_class group "true" factors.
    eq_factor = rng.normal(0, 0.008, n_days)
    fi_factor = rng.normal(0, 0.004, n_days)

    # True params per asset: (alpha, beta_mkt, beta_grp).
    truth = {
        "SPY": (0.0, 1.0, 0.0),      # market itself
        "QQQ": (0.0002, 1.20, 0.50),
        "XLF": (-0.0001, 0.90, 0.30),
        "TLT": (0.0003, -0.20, 0.80),
        "GBTC": (0.0, 2.50, 0.0),    # singleton Crypto
    }
    asset_class = pd.Series({
        "SPY": "Equity", "QQQ": "Equity", "XLF": "Equity",
        "TLT": "FixedIncome", "GBTC": "Crypto",
    })

    cols = {}
    noise = {}
    for t, (a, bm, bg) in truth.items():
        grp = eq_factor if asset_class[t] == "Equity" else fi_factor
        eps = rng.normal(0, 0.002, n_days)
        noise[t] = eps
        # SPY must literally equal the market factor so it is a clean proxy.
        if t == "SPY":
            cols[t] = r_mkt.copy()
        else:
            cols[t] = a + bm * r_mkt + bg * grp + eps
    returns_wide = pd.DataFrame(cols, index=dates)
    return returns_wide, asset_class, noise


def test_recovers_known_beta_clean_single_factor():
    """
    Clean OLS recovery: build y = α + β·r_mkt + ε with the regressor (SPY)
    EXACTLY equal to the true factor. Rolling OLS must then recover the known
    β (residual ≈ ε to within sampling error). The contaminated empirical
    group-mean case is intentionally not used here — see _synthetic_panel.
    """
    rng = np.random.default_rng(7)
    n = 400
    dates = pd.date_range("2018-01-01", periods=n, freq="B")
    r_mkt = rng.normal(0, 0.01, n)
    alpha, beta = 0.0003, 1.35
    eps = rng.normal(0, 0.002, n)
    y = alpha + beta * r_mkt + eps

    returns_wide = pd.DataFrame({"SPY": r_mkt, "AAA": y}, index=dates)
    asset_class = pd.Series({"SPY": "Equity", "AAA": "Equity"})

    resid = compute_residuals(
        returns_wide, asset_class, window=120, min_periods=60, factor_method="market"
    )
    warm = resid.index[150:]
    recovered = resid.loc[warm, "AAA"].values
    injected = pd.Series(eps, index=dates).loc[warm].values

    # Residual must reproduce the injected noise => β was recovered correctly.
    assert np.corrcoef(recovered, injected)[0, 1] > 0.98
    # ~3e-4 of irreducible rolling-window β sampling error vs a 2e-3 signal.
    assert np.std(recovered - injected) < 5e-4
    assert abs(recovered.mean()) < 5e-4


def test_residual_is_zero_mean():
    returns_wide, asset_class, _ = _synthetic_panel()
    resid = compute_residuals(
        returns_wide, asset_class, window=120, min_periods=60, factor_method="asset_class"
    )
    warm = resid.index[150:]
    for t in ["QQQ", "XLF", "TLT"]:
        assert abs(resid.loc[warm, t].mean()) < 1e-3


def test_no_lookahead():
    """Mutating returns strictly AFTER date t must not change residual(t)."""
    returns_wide, asset_class, _ = _synthetic_panel()
    base = compute_residuals(
        returns_wide, asset_class, window=120, min_periods=60, factor_method="asset_class"
    )

    cut = 250
    tampered = returns_wide.copy()
    # Corrupt everything after `cut` for every asset.
    tampered.iloc[cut + 1:] += 999.0
    after = compute_residuals(
        tampered, asset_class, window=120, min_periods=60, factor_method="asset_class"
    )

    # Residuals at/"before" cut must be identical (future leakage would break this).
    a = base.iloc[:cut + 1]
    b = after.iloc[:cut + 1]
    pd.testing.assert_frame_equal(a, b)


def test_singleton_group_is_market_only():
    """GBTC (sole Crypto member) must still get a finite, market-only residual."""
    returns_wide, asset_class, _ = _synthetic_panel()
    resid = compute_residuals(
        returns_wide, asset_class, window=120, min_periods=60, factor_method="asset_class"
    )
    warm = resid.index[150:]
    gbtc = resid.loc[warm, "GBTC"]
    assert gbtc.notna().all()
    # Not collapsed to ~0 (would happen if it regressed on a self-equal group).
    assert gbtc.std() > 1e-4


def test_hedged_return_equals_residual_plus_alpha():
    """
    Phase-B target: with return_hedged=True the second frame is the drift-INCLUSIVE
    hedged return = residual + α (only factor exposure removed, drift kept).
    On the clean single-factor panel where y = α + β·r_mkt + ε:
      residual ≈ ε            (≈ zero-mean)
      hedged   ≈ α + ε        (carries the injected drift α)
    so (hedged − residual) must recover the known α, and hedged is NOT zero-mean.
    """
    rng = np.random.default_rng(11)
    n = 400
    dates = pd.date_range("2018-01-01", periods=n, freq="B")
    r_mkt = rng.normal(0, 0.01, n)
    alpha, beta = 0.0015, 1.10           # a deliberately large, harvestable drift
    eps = rng.normal(0, 0.002, n)
    y = alpha + beta * r_mkt + eps

    returns_wide = pd.DataFrame({"SPY": r_mkt, "AAA": y}, index=dates)
    asset_class = pd.Series({"SPY": "Equity", "AAA": "Equity"})

    resid, hedged = compute_residuals(
        returns_wide, asset_class, window=120, min_periods=60,
        factor_method="market", return_hedged=True,
    )
    warm = resid.index[150:]
    # hedged − residual recovers the intercept α (within rolling-window sampling error).
    diff = (hedged.loc[warm, "AAA"] - resid.loc[warm, "AAA"]).mean()
    assert abs(diff - alpha) < 3e-4
    # The hedged target carries the drift; the residual does not.
    assert hedged.loc[warm, "AAA"].mean() > 5e-4
    assert abs(resid.loc[warm, "AAA"].mean()) < 5e-4
    # Default contract (no return_hedged) still returns a single frame.
    only = compute_residuals(returns_wide, asset_class, window=120, min_periods=60,
                             factor_method="market")
    assert isinstance(only, pd.DataFrame)


def test_hedged_return_causal_no_lookahead():
    """The causal hedged return must not read the future either."""
    returns_wide, asset_class, _ = _synthetic_panel()
    _, hed_base = compute_residuals(
        returns_wide, asset_class, window=120, min_periods=60,
        factor_method="sector", causal=True, return_hedged=True)
    cut = 250
    tampered = returns_wide.copy()
    tampered.iloc[cut + 1:] += 999.0
    _, hed_after = compute_residuals(
        tampered, asset_class, window=120, min_periods=60,
        factor_method="sector", causal=True, return_hedged=True)
    pd.testing.assert_frame_equal(hed_base.iloc[:cut + 1], hed_after.iloc[:cut + 1])


def test_group_factor_excludes_nothing_present():
    returns_wide, asset_class, _ = _synthetic_panel()
    groups = build_group_factors(returns_wide, asset_class)
    assert set(groups.columns) == {"Equity", "FixedIncome", "Crypto"}
    # Equity group = mean of SPY, QQQ, XLF on a sample date.
    d = returns_wide.index[200]
    expected = returns_wide.loc[d, ["SPY", "QQQ", "XLF"]].mean()
    assert abs(groups.loc[d, "Equity"] - expected) < 1e-12


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
