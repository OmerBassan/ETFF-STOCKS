"""
Information Coefficient statistics — the signal go/no-go gate.

A point-in-time IC (e.g. "IC 0.04 this epoch") is meaningless: realized cross-
sectional IC is extremely noisy (its std routinely exceeds its mean by 3-11x).
The quantity that tells you whether a signal is *real* is the IC **t-statistic**
over many days:

        t_IC = mean(IC_t) / std(IC_t) * sqrt(n_days)

This module computes the per-day cross-sectional IC series (Pearson and Spearman)
between a prediction panel and the realized forward residual, then summarizes it.

Alignment convention (matches phase5.dataset / phase6.inference):
    A prediction made at decision date t for "day5" is compared with the residual
    realized 5 trading rows later; "day1" with the next row. We therefore shift the
    realized wide panel UP by the horizon and intersect on decision dates.

The per-day correlations agree with phase5.metrics.calculate_ic / calculate_rank_ic
(verified in tests); this module works on wide pandas panels for clarity and reuse.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


# ── per-day cross-sectional IC ────────────────────────────────────────────────

def _rankdata(x: np.ndarray) -> np.ndarray:
    """Average-rank (handles ties) — matches scipy.stats.rankdata default."""
    order = x.argsort(kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(len(x), dtype=float)
    # average tied ranks
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    csum = np.cumsum(counts)
    starts = csum - counts
    avg = (starts + csum - 1) / 2.0
    return avg[inv]


def per_day_ic(pred: pd.DataFrame, realized: pd.DataFrame,
               method: str = "spearman", min_assets: int = 5) -> pd.Series:
    """
    Cross-sectional IC for each date (row) between `pred` and `realized`.

    Args:
        pred, realized: wide (Date x Ticker) panels, already aligned on the same
                        decision dates (use `align_forward` first).
        method:         "spearman" (rank-IC, recommended) or "pearson".
        min_assets:     skip dates with fewer than this many valid pairs.

    Returns:
        Series indexed by Date of the per-day IC (dates with < min_assets dropped).
    """
    if method not in ("spearman", "pearson"):
        raise ValueError("method must be 'spearman' or 'pearson'")

    p = pred.reindex_like(realized)
    out = {}
    for date in realized.index:
        a = p.loc[date].to_numpy(dtype=float)
        b = realized.loc[date].to_numpy(dtype=float)
        m = ~(np.isnan(a) | np.isnan(b))
        if m.sum() < min_assets:
            continue
        a, b = a[m], b[m]
        if a.std() == 0 or b.std() == 0:
            continue
        if method == "spearman":
            a, b = _rankdata(a), _rankdata(b)
        ac = a - a.mean()
        bc = b - b.mean()
        denom = np.linalg.norm(ac) * np.linalg.norm(bc)
        if denom == 0:
            continue
        out[date] = float((ac * bc).sum() / denom)
    return pd.Series(out, name=f"{method}_ic").sort_index()


@dataclass
class ICSummary:
    method: str
    n_days: int
    mean_ic: float
    std_ic: float
    t_stat: float
    pct_positive: float
    ir: float            # mean/std (information ratio of the IC series, un-annualized)

    def __str__(self) -> str:
        return (f"{self.method:8s}  mean={self.mean_ic:+.4f}  std={self.std_ic:.4f}  "
                f"t={self.t_stat:+.2f}  %>0={self.pct_positive:.1%}  n={self.n_days}")


def summarize_ic(ic_series: pd.Series, method: str = "") -> ICSummary:
    """Mean / std / t-stat / hit-rate of a per-day IC series."""
    s = ic_series.dropna()
    n = int(s.size)
    if n < 2:
        return ICSummary(method or str(ic_series.name), n, float("nan"),
                         float("nan"), float("nan"), float("nan"), float("nan"))
    mean = float(s.mean())
    std = float(s.std(ddof=1))
    t = float(mean / std * np.sqrt(n)) if std > 0 else float("nan")
    return ICSummary(method or str(ic_series.name), n, mean, std, t,
                     float((s > 0).mean()), float(mean / std) if std > 0 else float("nan"))


# ── forward-return alignment ──────────────────────────────────────────────────

def align_forward(pred_wide: pd.DataFrame, residual_wide: pd.DataFrame,
                  horizon: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Align a prediction panel (indexed by decision date) with the residual realized
    `horizon` trading rows later.

    Returns (pred_aligned, realized_aligned) sharing the same Date index/columns.
    """
    cols = pred_wide.columns.intersection(residual_wide.columns)
    resid = residual_wide[cols].sort_index()
    realized = resid.shift(-horizon)                      # residual at t+horizon
    common = pred_wide.index.intersection(realized.index)
    return pred_wide.loc[common, cols], realized.loc[common]


# ── end-to-end report over the predictions parquet ────────────────────────────

def report_predictions(features_path: str | Path,
                       predictions_path: str | Path,
                       exclude_tickers: tuple[str, ...] = ("SPY",),
                       horizons: tuple[tuple[str, int], ...] = (("day1", 1), ("day5", 5))
                       ) -> dict[str, ICSummary]:
    """
    Compute Pearson & Spearman IC t-stats for the model's predictions on disk
    (the OOS window the predictions cover), versus realized forward residuals.

    Returns a dict keyed "pred_<horizon>_<method>" → ICSummary, and prints a table.
    """
    feats = pd.read_parquet(features_path)
    preds = pd.read_parquet(predictions_path)

    residual_wide = feats["Residual"].unstack("Ticker")
    mask_wide = feats["Mask"].unstack("Ticker").astype(bool)
    # Null out untradeable / market-proxy cells so they never enter the IC.
    residual_wide = residual_wide.where(mask_wide)
    for t in exclude_tickers:
        if t in residual_wide.columns:
            residual_wide[t] = np.nan

    results: dict[str, ICSummary] = {}
    print("=" * 70)
    print("IC t-STATISTICS — model predictions vs realized forward residual")
    print(f"  predictions window: {preds.index.get_level_values('Date').min().date()} "
          f"-> {preds.index.get_level_values('Date').max().date()}")
    print("=" * 70)
    for name, h in horizons:
        col = f"pred_{name}"
        if col not in preds.columns:
            continue
        pred_wide = preds[col].unstack("Ticker")
        pa, ra = align_forward(pred_wide, residual_wide, horizon=h)
        for method in ("pearson", "spearman"):
            ic = per_day_ic(pa, ra, method=method)
            summ = summarize_ic(ic, method=f"{name}/{method}")
            results[f"pred_{name}_{method}"] = summ
            print("  " + str(summ))
    print("-" * 70)
    print("  Gate: rank-IC (spearman) |t| >~ 2 to claim a real, stable signal.")
    print("=" * 70)
    return results


if __name__ == "__main__":
    import sys
    root = Path(__file__).resolve().parents[2]
    report_predictions(
        root / "data/output/Processed_Features.parquet",
        root / "data/output/Predictions.parquet",
    )
