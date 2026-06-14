"""
Phase 6 (Direction B): Panel Anomaly-Detection metrics.

Re-frames the forecaster as a spatio-temporal PANEL ANOMALY DETECTOR rather than a
trading strategy: SPY/the common factor is the "system load", each asset's residual
is the "node deviation". We score the model's predicted RANKING of forward
idiosyncratic deviations against what actually happened — with ML ranking/detection
metrics, NOT trading P&L (no sizing, no neutralisation, no Sharpe).

All metrics operate on wide (Date × Ticker) panels already aligned on DECISION dates:
    pred[t, i]     = model's predicted H-day cumulative deviation for asset i at t
    realized[t, i] = realized   H-day cumulative deviation = Σ_{k=1..H} target[t+k, i]
                     (see forward_cumulative — matches the training target exactly).

Design choices (user guidance 2026-06-13 — do NOT repeat the >2σ event-gate mistake):
  * Percentile / rank based. No hard k·σ event gate (it degraded earlier runs).
  * Tail labels are RELATIVE (per-day cross-sectional quantiles), pooled only for AUC.
  * The continuous model output is used directly as the anomaly score (no thresholding).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

# Reuse the tie-aware per-day cross-sectional IC + its summary (mean/std/t-stat).
sys.path.insert(0, str(Path(__file__).parent.parent))
from research.ic_stats import ICSummary, per_day_ic, summarize_ic  # noqa: E402


# ── realized-target construction ──────────────────────────────────────────────

def forward_cumulative(target_wide: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Realized H-day forward cumulative target, aligned to the DECISION date t:

        realized[t, i] = Σ_{k=1..H} target_wide[t+k, i]

    This is exactly the quantity the single head is trained to predict: ETFDataset
    builds `targets = cumsum(target[t+1 .. t+H])` and the loss scores the head
    against `targets[:, -1, :]` (the full H-day cumulative). The single-point
    `shift(-H)` used by research.ic_stats.align_forward is therefore WRONG for this
    cumulative model — use this instead.
    """
    x = target_wide.sort_index()
    # rolling(H).sum() at row i = Σ_{i-H+1..i}; shift(-H) maps row i → row i-H, so the
    # value parked at decision date t is Σ over t+1..t+H. min_periods=H drops the tail
    # dates that lack a full H-day forward window (correctly left as NaN).
    return x.rolling(window=horizon, min_periods=horizon).sum().shift(-horizon)


def _align(pred: pd.DataFrame, realized: pd.DataFrame,
           mask: Optional[pd.DataFrame] = None,
           exclude: Sequence[str] = ("SPY",)) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Intersect pred/realized on dates+tickers, drop excluded tickers, and NaN-out
    cells the (Date×Ticker) tradability mask marks invalid. Returns (pred, realized)
    sharing an identical index/columns so every metric sees the same valid cells."""
    cols = pred.columns.intersection(realized.columns)
    cols = cols.drop([t for t in exclude if t in cols])
    idx = pred.index.intersection(realized.index)
    p = pred.loc[idx, cols].astype(float).copy()
    r = realized.loc[idx, cols].astype(float).copy()
    if mask is not None:
        m = mask.reindex(index=idx, columns=cols).fillna(0).astype(bool)
        p = p.where(m)
        r = r.where(m)
    return p, r


# ── 1. Precision@K (top-K / bottom-K hit rate) ────────────────────────────────

@dataclass
class PrecisionAtK:
    k: int
    n_days: int
    top_overlap: float       # mean |pred_topK ∩ realized_topK| / K
    bottom_overlap: float     # mean |pred_botK ∩ realized_botK| / K
    top_tail_hit: float       # mean fraction of pred_topK landing in realized top-q tail
    bottom_tail_hit: float    # mean fraction of pred_botK landing in realized bottom-q tail
    random_overlap: float     # K / N baseline for the overlap metric
    random_tail: float        # q baseline for the tail-hit metric

    def __str__(self) -> str:
        return (f"K={self.k:<3d} n={self.n_days:<4d}  "
                f"top∩={self.top_overlap:.3f} bot∩={self.bottom_overlap:.3f} "
                f"(rand {self.random_overlap:.3f})  |  "
                f"top→tail={self.top_tail_hit:.3f} bot→tail={self.bottom_tail_hit:.3f} "
                f"(rand {self.random_tail:.3f})")


def precision_at_k(pred: pd.DataFrame, realized: pd.DataFrame, k: int = 5,
                   tail_q: float = 0.10, mask: Optional[pd.DataFrame] = None,
                   exclude: Sequence[str] = ("SPY",),
                   min_assets: int = 5) -> PrecisionAtK:
    """Per-day: of the K assets the model flags as most extreme (+ and −), how many
    are actually extreme?  Two complementary notions:

      overlap  — predicted top-K ∩ realized top-K, divided by K (random ≈ K/N).
      tail-hit — fraction of predicted top-K landing in the realized top-`tail_q`
                 quantile (random ≈ tail_q). Honors the user's "land in the actual
                 top/bottom decile" phrasing while staying percentile-based.
    """
    p, r = _align(pred, realized, mask, exclude)
    top_ov, bot_ov, top_th, bot_th, ns = [], [], [], [], []
    for date in p.index:
        a = p.loc[date].to_numpy(float)
        b = r.loc[date].to_numpy(float)
        valid = ~(np.isnan(a) | np.isnan(b))
        n = int(valid.sum())
        if n < max(min_assets, k + 1):
            continue
        a, b = a[valid], b[valid]
        kk = min(k, n - 1)

        pred_top = set(np.argsort(-a)[:kk])
        pred_bot = set(np.argsort(a)[:kk])
        real_top = set(np.argsort(-b)[:kk])
        real_bot = set(np.argsort(b)[:kk])
        top_ov.append(len(pred_top & real_top) / kk)
        bot_ov.append(len(pred_bot & real_bot) / kk)

        # Realized tails as cross-sectional quantiles (relative, not k·σ).
        hi = np.quantile(b, 1.0 - tail_q)
        lo = np.quantile(b, tail_q)
        in_hi = b >= hi
        in_lo = b <= lo
        top_th.append(np.mean([in_hi[i] for i in pred_top]))
        bot_th.append(np.mean([in_lo[i] for i in pred_bot]))
        ns.append(n)

    if not ns:
        return PrecisionAtK(k, 0, *(float("nan"),) * 6)
    mean_n = float(np.mean(ns))
    return PrecisionAtK(
        k=k, n_days=len(ns),
        top_overlap=float(np.mean(top_ov)), bottom_overlap=float(np.mean(bot_ov)),
        top_tail_hit=float(np.mean(top_th)), bottom_tail_hit=float(np.mean(bot_th)),
        random_overlap=min(k, mean_n - 1) / mean_n, random_tail=float(tail_q),
    )


def precision_sweep(pred: pd.DataFrame, realized: pd.DataFrame,
                    ks: Sequence[int] = (1, 3, 5, 10), tail_q: float = 0.10,
                    mask: Optional[pd.DataFrame] = None,
                    exclude: Sequence[str] = ("SPY",)) -> list[PrecisionAtK]:
    """Precision@K across several K — the standard precision-vs-K curve for ranking."""
    return [precision_at_k(pred, realized, k=k, tail_q=tail_q, mask=mask,
                           exclude=exclude) for k in ks]


# ── 2. Regime-conditioned Rank-IC ─────────────────────────────────────────────

def cross_sectional_dispersion(realized: pd.DataFrame,
                               mask: Optional[pd.DataFrame] = None,
                               exclude: Sequence[str] = ("SPY",)) -> pd.Series:
    """Per-day cross-sectional std of the realized deviations — the 'stress /
    dispersion' regime axis the model is hypothesised to thrive on. NOTE: this is a
    REALIZED (post-hoc) dispersion, a descriptive conditioner, not a deployable
    decision-time filter; for the latter pass a decision-time proxy explicitly."""
    cols = realized.columns.drop([t for t in exclude if t in realized.columns])
    r = realized[cols].astype(float)
    if mask is not None:
        r = r.where(mask.reindex(index=r.index, columns=cols).fillna(0).astype(bool))
    return r.std(axis=1, ddof=1)


@dataclass
class RegimeIC:
    label: str
    summary: ICSummary

    def __str__(self) -> str:
        return f"  {self.label:<14s} {self.summary}"


def regime_conditioned_rank_ic(pred: pd.DataFrame, realized: pd.DataFrame,
                               dispersion: Optional[pd.Series] = None,
                               mask: Optional[pd.DataFrame] = None,
                               exclude: Sequence[str] = ("SPY",),
                               method: str = "spearman") -> dict[str, RegimeIC]:
    """Per-day cross-sectional Rank-IC stratified by dispersion regime (tercile:
    Low / Mid / High). Returns overall + per-bucket ICSummary (mean, std, t-stat,
    %>0, n). The headline claim — "the model ranks anomalies best under stress" —
    is High-bucket mean_ic ≫ Low-bucket mean_ic with a |t| ≳ 2."""
    p, r = _align(pred, realized, mask, exclude)
    ic = per_day_ic(p, r, method=method)                 # Series indexed by date
    if ic.empty:
        return {"overall": RegimeIC("overall", summarize_ic(ic, method))}

    disp = (cross_sectional_dispersion(realized, mask, exclude)
            if dispersion is None else dispersion)
    disp = disp.reindex(ic.index).dropna()
    ic = ic.reindex(disp.index)

    out = {"overall": RegimeIC("overall", summarize_ic(ic, method))}
    if len(disp) >= 6:
        lo_e, hi_e = disp.quantile([1 / 3, 2 / 3]).values
        buckets = {
            "low_disp": disp <= lo_e,
            "mid_disp": (disp > lo_e) & (disp <= hi_e),
            "high_disp": disp > hi_e,
        }
        for name, sel in buckets.items():
            out[name] = RegimeIC(name, summarize_ic(ic[sel.values], method))
    return out


# ── 3. Soft anomaly scoring (ROC-AUC / PR-AUC) ────────────────────────────────

@dataclass
class TailAUC:
    task: str            # "positive_tail" | "negative_tail" | "magnitude"
    n: int               # pooled (date, asset) samples
    n_pos: int
    prevalence: float
    roc_auc: float
    pr_auc: float

    def __str__(self) -> str:
        return (f"  {self.task:<14s} ROC-AUC={self.roc_auc:.3f}  PR-AUC={self.pr_auc:.3f}  "
                f"(prevalence={self.prevalence:.1%}, n={self.n:,})")


def tail_detection_auc(pred: pd.DataFrame, realized: pd.DataFrame,
                       tail_q: float = 0.10, mask: Optional[pd.DataFrame] = None,
                       exclude: Sequence[str] = ("SPY",),
                       min_assets: int = 5) -> list[TailAUC]:
    """Treat 'land in the top/bottom-`tail_q` of realized deviations' as the binary
    anomaly label (computed PER DAY = relative, cross-sectional), and the model's
    raw output as the continuous anomaly score (no hard cutoff). Three tasks:

        positive_tail : label = realized in top-q;   score = +pred
        negative_tail : label = realized in bottom-q; score = −pred
        magnitude     : label = |realized| in top-q;  score = |pred|  (sign-agnostic
                        "which nodes will deviate hard", the purest anomaly framing)

    ROC-AUC (0.5 = no skill) and PR-AUC (baseline = prevalence ≈ tail_q; the honest
    metric under class imbalance) are computed on the pooled (date, asset) cells.

    Scores are converted to their WITHIN-DAY percentile rank before pooling: the
    labels are per-day relative, so pooling raw scores would let a calm day's scale
    confound a volatile day's (a per-day-perfect predictor could not reach AUC 1.0).
    Ranking per day makes the AUC a clean cross-sectional ranking-skill measure.
    """
    def _pct_rank(v: np.ndarray) -> np.ndarray:
        return pd.Series(v).rank(method="average").to_numpy() / len(v)

    p, r = _align(pred, realized, mask, exclude)
    sc = {"positive_tail": [], "negative_tail": [], "magnitude": []}
    lb = {"positive_tail": [], "negative_tail": [], "magnitude": []}
    for date in p.index:
        a = p.loc[date].to_numpy(float)
        b = r.loc[date].to_numpy(float)
        valid = ~(np.isnan(a) | np.isnan(b))
        if valid.sum() < min_assets:
            continue
        a, b = a[valid], b[valid]
        hi, lo = np.quantile(b, 1.0 - tail_q), np.quantile(b, tail_q)
        ab, aa = np.abs(b), np.abs(a)
        thr = np.quantile(ab, 1.0 - tail_q)
        sc["positive_tail"].append(_pct_rank(a));   lb["positive_tail"].append((b >= hi).astype(int))
        sc["negative_tail"].append(_pct_rank(-a));  lb["negative_tail"].append((b <= lo).astype(int))
        sc["magnitude"].append(_pct_rank(aa));      lb["magnitude"].append((ab >= thr).astype(int))

    out = []
    for task in ("positive_tail", "negative_tail", "magnitude"):
        if not sc[task]:
            out.append(TailAUC(task, 0, 0, float("nan"), float("nan"), float("nan")))
            continue
        s = np.concatenate(sc[task])
        l = np.concatenate(lb[task])
        npos = int(l.sum())
        if npos == 0 or npos == len(l):       # degenerate: AUC undefined
            out.append(TailAUC(task, len(l), npos, float(l.mean()),
                               float("nan"), float("nan")))
            continue
        out.append(TailAUC(task, len(l), npos, float(l.mean()),
                           float(roc_auc_score(l, s)),
                           float(average_precision_score(l, s))))
    return out
