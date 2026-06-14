"""
Unit tests for IC t-statistic tooling, including a cross-check that the per-day
cross-sectional IC agrees with phase5.metrics (the established implementation).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from research.ic_stats import per_day_ic, summarize_ic, align_forward
from phase5 import metrics as M


def _panel(mat, dates, tickers):
    return pd.DataFrame(mat, index=pd.Index(dates, name="Date"), columns=tickers)


class TestPerDayIC:
    def test_perfect_rank_correlation(self):
        tickers = [f"T{i}" for i in range(10)]
        dates = pd.bdate_range("2025-01-01", periods=20)
        rng = np.random.default_rng(0)
        realized = _panel(rng.normal(size=(20, 10)), dates, tickers)
        pred = realized.copy()                       # identical → rank-IC = 1
        ic = per_day_ic(pred, realized, method="spearman")
        assert ic.mean() == pytest.approx(1.0, abs=1e-9)

    def test_anti_correlation(self):
        tickers = [f"T{i}" for i in range(10)]
        dates = pd.bdate_range("2025-01-01", periods=15)
        rng = np.random.default_rng(1)
        realized = _panel(rng.normal(size=(15, 10)), dates, tickers)
        ic = per_day_ic(-realized, realized, method="spearman")
        assert ic.mean() == pytest.approx(-1.0, abs=1e-9)

    def test_random_has_small_tstat(self):
        tickers = [f"T{i}" for i in range(30)]
        dates = pd.bdate_range("2025-01-01", periods=300)
        rng = np.random.default_rng(2)
        pred = _panel(rng.normal(size=(300, 30)), dates, tickers)
        realized = _panel(rng.normal(size=(300, 30)), dates, tickers)
        summ = summarize_ic(per_day_ic(pred, realized, method="spearman"))
        assert abs(summ.t_stat) < 3.0          # no real signal

    def test_matches_phase5_metrics_pearson(self):
        # One cross-section; compare per_day_ic (pearson) to metrics.calculate_ic.
        tickers = [f"T{i}" for i in range(12)]
        dates = pd.bdate_range("2025-01-01", periods=1)
        rng = np.random.default_rng(3)
        p = rng.normal(size=(1, 12))
        t = 0.5 * p + rng.normal(scale=0.5, size=(1, 12))
        pred, realized = _panel(p, dates, tickers), _panel(t, dates, tickers)
        ours = per_day_ic(pred, realized, method="pearson", min_assets=2).iloc[0]
        # metrics expects (B,2,N) tensors; replicate Day-5 slice with our values.
        pt = torch.tensor(np.stack([p, p], axis=1))     # (1,2,12)
        tt = torch.tensor(np.stack([t, t], axis=1))
        theirs = M.calculate_ic(pt, tt)
        assert ours == pytest.approx(theirs, abs=1e-6)


class TestAlignForward:
    def test_shift_aligns_future_residual(self):
        tickers = ["A", "B"]
        dates = pd.bdate_range("2025-01-01", periods=10)
        resid = _panel(np.arange(20).reshape(10, 2).astype(float), dates, tickers)
        pred = resid.copy()
        pa, ra = align_forward(pred, resid, horizon=2)
        # realized at decision date d must equal residual two rows later.
        assert ra.iloc[0]["A"] == resid.iloc[2]["A"]
        assert len(pa) == len(ra)
