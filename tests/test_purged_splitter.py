"""
Unit tests for PurgedWalkForwardSplitter — verifies the embargo gap between the
end of training and the start of validation.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from phase5.dataset import WalkForwardSplitter, PurgedWalkForwardSplitter

_COLS = ['Return', 'Wavelet_Trend_Norm', 'Wavelet_Medium_Norm', 'Wavelet_Short_Norm',
         'Wavelet_HF_Norm', 'Volume_Normalized', 'Residual_Normalized', 'Hurst', 'Mask',
         'Sigma', 'Residual', 'Residual_Sigma']


def _make_parquet(tmp_path) -> Path:
    dates = pd.bdate_range("2024-01-01", periods=400)
    tickers = ["AAA", "BBB", "CCC"]
    idx = pd.MultiIndex.from_product([dates, tickers], names=["Date", "Ticker"])
    rng = np.random.default_rng(0)
    df = pd.DataFrame({c: rng.normal(size=len(idx)) for c in _COLS}, index=idx)
    df["Mask"] = 1.0
    df["Hurst"] = 0.5
    p = tmp_path / "synthetic.parquet"
    df.to_parquet(p)
    return p


def _gap_in_trading_days(all_dates, train_max, val_min) -> int:
    return int(((all_dates > train_max) & (all_dates < val_min)).sum())


@pytest.fixture
def fold_cfg():
    return [{"train_start": "2024-01-01", "train_end": "2024-09-30",
             "val_start": "2024-10-01", "val_end": "2024-12-31"}]


def test_plain_splitter_has_no_gap(tmp_path, fold_cfg):
    path = _make_parquet(tmp_path)
    all_dates = pd.read_parquet(path).index.get_level_values("Date").unique().sort_values()
    train_ds, val_ds = WalkForwardSplitter(fold_cfg).create_folds(path)[0]
    gap = _gap_in_trading_days(all_dates, train_ds.dates.max(), val_ds.dates.min())
    assert gap == 0           # adjacent train/val => leakage risk at the boundary


def test_purged_splitter_enforces_embargo(tmp_path, fold_cfg):
    path = _make_parquet(tmp_path)
    all_dates = pd.read_parquet(path).index.get_level_values("Date").unique().sort_values()
    for embargo in (5, 10):
        train_ds, val_ds = PurgedWalkForwardSplitter(
            fold_cfg, embargo_days=embargo).create_folds(path)[0]
        gap = _gap_in_trading_days(all_dates, train_ds.dates.max(), val_ds.dates.min())
        assert gap == embargo
        # Validation window itself is unchanged.
        assert val_ds.dates.min() >= pd.Timestamp("2024-10-01")


def test_purge_trims_training_end(tmp_path, fold_cfg):
    path = _make_parquet(tmp_path)
    plain = WalkForwardSplitter(fold_cfg).create_folds(path)[0][0]
    purged = PurgedWalkForwardSplitter(fold_cfg, embargo_days=5).create_folds(path)[0][0]
    # Purged training ends strictly earlier than the plain one.
    assert purged.dates.max() < plain.dates.max()
