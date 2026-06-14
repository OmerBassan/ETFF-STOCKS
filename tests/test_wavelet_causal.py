"""
Leak-detection test for the wavelet features.

The definitive test of causality: a feature at day t is causal iff perturbing the
series STRICTLY AFTER t leaves the feature at t unchanged. We build two identical
return panels that diverge only after a decision day `t_star`, then check:

  * causal=True  → the band value at t_star is byte-for-byte invariant to the future
                   (no leakage).
  * causal=False → the band value at t_star CHANGES when the future changes
                   (proves the legacy full-series DWT leaks the answer into the past).

Run standalone:  python tests/test_wavelet_causal.py
Or via pytest:   pytest tests/test_wavelet_causal.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from phase2.wavelet_calculator import calculate_wavelet_features  # noqa: E402

_TICKER = "AAA"
_BANDS = ["Wavelet_Trend_Norm", "Wavelet_Medium_Norm", "Wavelet_Short_Norm", "Wavelet_HF_Norm"]


def _panel(returns: np.ndarray) -> pd.DataFrame:
    """Wrap a 1-D return series as a (Date, Ticker) multi-index frame, one ticker."""
    dates = pd.date_range("2016-01-01", periods=len(returns), freq="B")
    idx = pd.MultiIndex.from_product([dates, [_TICKER]], names=["Date", "Ticker"])
    return pd.DataFrame({"Return": returns}, index=idx)


def _row_at(features: pd.DataFrame, dates: pd.DatetimeIndex, t: int) -> np.ndarray:
    return features.loc[(dates[t], _TICKER), _BANDS].to_numpy(dtype=float)


def _make_split(n: int = 420, t_star: int = 260, seed: int = 7):
    """Two panels identical up to and including t_star, differing only afterwards."""
    rng = np.random.default_rng(seed)
    base = rng.standard_normal(n) * 0.01

    past_same = base.copy()
    future_diff = base.copy()
    # Perturb ONLY the future (t_star+1 .. end) with a large, unmistakable shock.
    future_diff[t_star + 1:] += rng.standard_normal(n - t_star - 1) * 0.05

    dates = pd.date_range("2016-01-01", periods=n, freq="B")
    return past_same, future_diff, dates, t_star


def test_causal_band_is_future_invariant():
    """causal=True: the feature at t_star must not move when the future changes."""
    a, b, dates, t = _make_split()

    fa = calculate_wavelet_features(_panel(a), causal=True)
    fb = calculate_wavelet_features(_panel(b), causal=True)

    va, vb = _row_at(fa, dates, t), _row_at(fb, dates, t)
    assert np.allclose(va, vb, atol=1e-10), (
        f"CAUSAL LEAK: band at t changed when only the future changed.\n"
        f"  with future A: {va}\n  with future B: {vb}"
    )


def test_noncausal_band_leaks_the_future():
    """causal=False: the legacy full-series DWT must show a future-dependent change."""
    a, b, dates, t = _make_split()

    fa = calculate_wavelet_features(_panel(a), causal=False)
    fb = calculate_wavelet_features(_panel(b), causal=False)

    va, vb = _row_at(fa, dates, t), _row_at(fb, dates, t)
    # If this ever stops differing, the legacy path is no longer the non-causal one.
    assert not np.allclose(va, vb, atol=1e-8), (
        "Expected the legacy full-series DWT to leak (band at t should move when the "
        "future moves), but it did not — the leak-detection contrast is broken."
    )


def test_causal_schema_unchanged():
    """The fix must not alter the output schema or introduce NaN/inf."""
    a, _, _, _ = _make_split()
    out = calculate_wavelet_features(_panel(a), causal=True)
    assert list(out.columns) == _BANDS
    assert np.isfinite(out.to_numpy(dtype=float)).all()


if __name__ == "__main__":
    a, b, dates, t = _make_split()

    ca = _row_at(calculate_wavelet_features(_panel(a), causal=True), dates, t)
    cb = _row_at(calculate_wavelet_features(_panel(b), causal=True), dates, t)
    na = _row_at(calculate_wavelet_features(_panel(a), causal=False), dates, t)
    nb = _row_at(calculate_wavelet_features(_panel(b), causal=False), dates, t)

    print("\n" + "=" * 72)
    print(f"WAVELET LEAK DETECTION  (decision day t={t}, perturbing only t+1..end)")
    print("=" * 72)
    print(f"{'band':<22}{'d_causal':>16}{'d_non_causal':>18}")
    for i, name in enumerate(_BANDS):
        dc = abs(ca[i] - cb[i])
        dn = abs(na[i] - nb[i])
        print(f"{name:<22}{dc:>16.3e}{dn:>18.3e}")
    print("-" * 72)
    causal_ok = np.allclose(ca, cb, atol=1e-10)
    leak_ok = not np.allclose(na, nb, atol=1e-8)
    print(f"causal feature future-invariant : {causal_ok}  (want True)")
    print(f"legacy feature leaks the future : {leak_ok}  (want True)")
    print("=" * 72)
    print("RESULT:", "PASS" if (causal_ok and leak_ok) else "FAIL")
