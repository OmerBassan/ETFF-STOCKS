"""
Regression test for the Direction-B anomaly objective: ETFDataset(abs_target=True)
must emit the |cumulative deviation| target (== |signed target|, non-negative), while
leaving the inputs untouched. This is the single dataset change that converts the
model from a signed-direction forecaster into a deviation-MAGNITUDE (anomaly) detector.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from phase5.dataset import ETFDataset  # noqa: E402


def _synthetic_frame(n_dates=200, n_assets=5, seed=0):
    """Minimal (Date, Ticker) frame with every column ETFDataset reads."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_dates)
    tickers = [f"T{i}" for i in range(n_assets)]
    idx = pd.MultiIndex.from_product([dates, tickers], names=["Date", "Ticker"])
    n = len(idx)
    resid = rng.standard_normal(n) * 0.01            # signed daily residual
    frame = pd.DataFrame({
        "Return": rng.standard_normal(n) * 0.01,
        "Wavelet_Trend_Norm": rng.standard_normal(n),
        "Wavelet_Medium_Norm": rng.standard_normal(n),
        "Wavelet_Short_Norm": rng.standard_normal(n),
        "Wavelet_HF_Norm": rng.standard_normal(n),
        "Volume_Normalized": rng.standard_normal(n),
        "Residual_Normalized": rng.standard_normal(n),
        "Hurst": np.full(n, 0.5),
        "Mask": np.ones(n),
        "Sigma": np.full(n, 0.01),
        "Residual": resid,
        "Residual_Sigma": np.full(n, 0.01),
    }, index=idx)
    return frame


@pytest.mark.parametrize("cumulative", [True, False])
def test_abs_target_equals_abs_of_signed(cumulative):
    df = _synthetic_frame()
    common = dict(window_size=180, forecast_horizon=5, target_column="Residual",
                  cumulative_target=cumulative)
    abs_ds = ETFDataset(df, abs_target=True, **common)
    sgn_ds = ETFDataset(df, abs_target=False, **common)
    assert len(abs_ds) > 0

    for i in range(len(abs_ds)):
        t_abs = abs_ds[i][5]      # targets is element 5 of the tuple
        t_sgn = sgn_ds[i][5]
        assert torch.allclose(t_abs, t_sgn.abs()), f"window {i}: abs != |signed|"
        assert (t_abs >= 0).all(), f"window {i}: abs target has negatives"

    # Inputs (features) must be identical — only the target changes.
    assert torch.allclose(abs_ds[0][0], sgn_ds[0][0]), "abs_target must not touch features"


def test_abs_target_scored_slot_is_abs_cumulative():
    """The loss reads targets[:, -1, :]; under cumulative+abs it must be |Σ_{1..H} dev|."""
    df = _synthetic_frame()
    H = 5
    abs_ds = ETFDataset(df, window_size=180, forecast_horizon=H, target_column="Residual",
                        cumulative_target=True, abs_target=True)
    resid_wide = df["Residual"].unstack("Ticker").sort_index()
    # window 0 decision date = dates[179]; target days = rows 180..184
    manual = resid_wide.iloc[180:180 + H].sum(axis=0).abs().to_numpy()
    scored = abs_ds[0][5][-1].numpy()  # (N,) scored cumulative slot
    np.testing.assert_allclose(scored, manual, rtol=1e-5, atol=1e-8)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
