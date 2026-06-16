"""
Phase 6 (Direction B) — VolFwd GBM: the production anomaly-detection deliverable.
================================================================================

Background.  The spatio-temporal transformer was shown to be ~a learned vol proxy
(only a tiny orthogonal edge OOS).  The *signal* it failed to capture is real: the
forward 5-day idiosyncratic **vol surprise** — realized forward vol vs the strong
trailing-vol baseline [Residual_Sigma + HAR 5/20/60] — is predictable cross-
sectionally beyond that baseline.  A cheap cross-sectional GBM captures it:
`scripts/probe_vol_innovation.py` measured PARTIAL rank-IC +0.067 (2025) / +0.068
(2026), both clearing the pre-registered bar (partial IC > 0.05, t > 3).

This module turns that probe into an honest, reproducible deliverable:

  1. **Walk-forward, not a single train-≤2024 fit.**  Expanding-window retrain at
     each year boundary; every fold is scored strictly OOS on the year after its
     training data.  The headline claim is the partial IC averaged over all OOS
     folds, with a per-fold t-stat — so it cannot be a single lucky split.

  2. **Feature importance on the *skill*, not on vol level.**  Built-in GBM
     importance is dominated by the trailing-vol channels (they carry the level,
     which the baseline already has).  We instead use *permutation* importance
     measured against the **OOS partial IC** — i.e. how much each feature
     contributes to skill BEYOND the vol baseline.  That is what explains +0.067.

  3. **Phase-6 anomaly metrics.**  Precision@K, regime-conditioned rank-IC and
     tail-detection AUC (reusing `phase6.anomaly_metrics`) on the OOS prediction
     panel, for two framings:
        * RAW      — score = GBM pred, label = realized forward vol tail (the
                     "which assets will have a vol spike" detector).
        * SURPRISE — score and label both residualized against the vol baseline
                     (the honest "skill beyond vol" detector).

Causality.  Every feature uses data ≤ t; the target uses Residual[t+1..t+H] only.
The baseline panels (Residual_Sigma, HAR trailing vol) are decision-time (≤ t).
Nothing here regenerates the finalized causal parquet.

Run:
    python -m src.phase6.gbm_volfwd                 # full report + CSVs
    python -m src.phase6.gbm_volfwd --no-perm       # skip permutation importance
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/ on path
from phase6.anomaly_metrics import (  # noqa: E402
    precision_sweep, regime_conditioned_rank_ic, tail_detection_auc,
)

H = 5
ROOT = Path(__file__).resolve().parents[2]
SECTOR_PATH = ROOT / "data/output/Processed_Features_semiconductors.parquet"
OUT_DIR = ROOT / "data/output/backtest/anomaly_eval"

# Strong vol baseline the model must beat — the skill (partial IC) is measured
# CONTROLLING for these (decision-time, ≤ t). Identical to the probe's BASE.
BASE_COLS = ["Residual_Sigma", "trail_rv5", "trail_rv20", "trail_rv60"]


# ── panel construction (causal; identical features to probe_vol_innovation) ────

def build_panel(path: Path = SECTOR_PATH, horizon: int = H):
    """Return (df, feat_cols) where df is a (Date, Ticker) frame carrying the GBM
    features, the forward-vol target `y`, and the baseline columns. SPY is dropped
    (it is the market factor, not an anomaly node)."""
    f = pd.read_parquet(path)
    f = f[f.index.get_level_values("Ticker") != "SPY"].copy()

    res_w = f["Residual"].unstack("Ticker")
    sq = res_w ** 2

    # CLEAN target: realized forward H-day idiosyncratic vol, decision-aligned at t:
    #   rv[t] = sqrt(mean(Residual[t+1 .. t+H]^2))      (strictly forward of t)
    rv = np.sqrt(sq.shift(-1).rolling(horizon).sum().shift(-(horizon - 1)) / horizon)
    y = rv.stack(future_stack=True).rename("y")

    feat_cols = ["Return_Normalized", "Volume_Normalized", "Wavelet_Trend_Norm",
                 "Wavelet_Medium_Norm", "Wavelet_Short_Norm", "Wavelet_HF_Norm",
                 "Hurst", "Residual_Normalized", "Sigma", "Shock_Resid",
                 "Residual_Sigma"]
    X = f[feat_cols].copy()

    # HAR-style trailing realized idiosyncratic vol (causal) — these double as the
    # strong vol baseline we must beat.
    for w in (5, 20, 60):
        X[f"trail_rv{w}"] = np.sqrt((res_w ** 2).rolling(w).mean()).stack(future_stack=True)
    X["abs_resnorm"] = f["Residual_Normalized"].abs()

    # cross-sectional context per day (the GBM's cheap "spatial" proxy)
    rn = f["Residual_Normalized"]
    disp = rn.groupby(level="Date").std().rename("xs_disp")
    shockrate = (rn.abs() >= 2).groupby(level="Date").mean().rename("xs_shockrate")
    X = X.join(disp, on="Date").join(shockrate, on="Date")

    df = X.join(y, how="inner").dropna()
    df["year"] = df.index.get_level_values("Date").year
    fcols = [c for c in X.columns]
    return df, fcols


def _fit_gbm(X: np.ndarray, y: np.ndarray, seed: int = 0) -> HistGradientBoostingRegressor:
    m = HistGradientBoostingRegressor(
        max_depth=3, learning_rate=0.05, max_iter=400, l2_regularization=1.0,
        random_state=seed, validation_fraction=0.1, early_stopping=True)
    m.fit(X, y)
    return m


# ── walk-forward prediction ───────────────────────────────────────────────────

def walk_forward(df: pd.DataFrame, fcols: list[str], oos_years: range,
                 seed: int = 0) -> pd.DataFrame:
    """Expanding-window walk-forward: for each OOS year Y, train on ALL data with
    year < Y and predict Y. Returns `df` restricted to OOS rows with an added
    `pred` column and a `fold` tag (the year). Each year is scored strictly OOS."""
    out = []
    for Y in oos_years:
        tr = df[df["year"] < Y]
        te = df[df["year"] == Y]
        if len(te) == 0 or len(tr) < 2000:
            continue
        m = _fit_gbm(tr[fcols].values, tr["y"].values, seed)
        te = te.copy()
        te["pred"] = m.predict(te[fcols].values)
        te["fold"] = Y
        out.append(te)
        print(f"  fold {Y}: train<{Y} ({len(tr):,} rows) -> predict {Y} ({len(te):,} rows)")
    return pd.concat(out)


# ── partial IC report ─────────────────────────────────────────────────────────

@dataclass
class FoldIC:
    fold: int
    n_days: int
    raw_ic: float
    har_ic: float
    partial_ic: float
    partial_t: float
    partial_pct_pos: float


def _per_day_partial(sub: pd.DataFrame) -> tuple[list, list, list]:
    """Per-day raw / HAR-baseline / partial(skill) rank-IC for one OOS block.
    partial = rank-IC of pred vs y after BOTH are residualized on the rank of the
    full vol baseline (intercept + BASE_COLS) — the honest 'skill beyond vol'."""
    raw, har, part = [], [], []
    for d, g in sub.groupby(level="Date"):
        if len(g) < 6:
            continue
        ry, rp = rankdata(g["y"]), rankdata(g["pred"])
        raw.append(np.corrcoef(rp, ry)[0, 1])
        har.append(np.corrcoef(rankdata(g["trail_rv20"]), ry)[0, 1])
        B = np.c_[np.ones(len(g)), *[rankdata(g[c]) for c in BASE_COLS]]
        pr = rp - B @ np.linalg.lstsq(B, rp, rcond=None)[0]
        yr = ry - B @ np.linalg.lstsq(B, ry, rcond=None)[0]
        part.append(np.corrcoef(pr, yr)[0, 1])
    return raw, har, part


def _stat(a: list) -> tuple[float, float, float, int]:
    a = np.array([x for x in a if x == x])
    if len(a) < 2:
        return float("nan"), float("nan"), float("nan"), len(a)
    t = a.mean() / (a.std(ddof=1) / np.sqrt(len(a)))
    return float(a.mean()), float(t), float((a > 0).mean()), len(a)


def partial_ic_report(oos: pd.DataFrame) -> list[FoldIC]:
    rows = []
    for Y, sub in oos.groupby("fold"):
        raw, har, part = _per_day_partial(sub)
        r, h, p = _stat(raw), _stat(har), _stat(part)
        rows.append(FoldIC(int(Y), p[3], r[0], h[0], p[0], p[1], p[2]))
    # pooled across all OOS folds
    raw, har, part = _per_day_partial(oos)
    r, h, p = _stat(raw), _stat(har), _stat(part)
    rows.append(FoldIC(-1, p[3], r[0], h[0], p[0], p[1], p[2]))  # fold -1 = ALL OOS
    return rows


# ── permutation importance on the OOS partial IC ──────────────────────────────

def permutation_importance_partial(oos: pd.DataFrame, fcols: list[str],
                                   df: pd.DataFrame, oos_years: range,
                                   n_repeats: int = 3, seed: int = 0) -> pd.DataFrame:
    """Permutation importance measured on the pooled OOS **partial IC**.

    For each feature we permute its values WITHIN each OOS year (preserving the
    marginal), re-predict with the already-fit fold model, and record the drop in
    pooled partial IC. Large drop ⇒ the feature carries skill beyond the vol
    baseline. We refit one model per fold up front and cache it."""
    rng = np.random.default_rng(seed)
    models = {}
    for Y in oos_years:
        tr = df[df["year"] < Y]
        if len(tr) < 2000 or (oos["fold"] == Y).sum() == 0:
            continue
        models[Y] = _fit_gbm(tr[fcols].values, tr["y"].values, seed)

    def pooled_partial(pred_col: str) -> float:
        tmp = oos.rename(columns={pred_col: "pred"}) if pred_col != "pred" else oos
        return _stat(_per_day_partial(tmp)[2])[0]

    base = pooled_partial("pred")
    importances = {}
    for j, feat in enumerate(fcols):
        drops = []
        for _ in range(n_repeats):
            perm = oos.copy()
            for Y, m in models.items():
                sel = perm["fold"] == Y
                block = perm.loc[sel, fcols].copy()
                block[feat] = rng.permutation(block[feat].values)
                perm.loc[sel, "pred"] = m.predict(block.values)
            drops.append(base - _stat(_per_day_partial(perm)[2])[0])
        importances[feat] = (float(np.mean(drops)), float(np.std(drops)))
    imp = (pd.DataFrame({f: {"importance": v[0], "std": v[1]}
                         for f, v in importances.items()}).T
           .sort_values("importance", ascending=False))
    imp.index.name = "feature"
    return imp, base


# ── phase-6 anomaly metrics on the OOS panel ──────────────────────────────────

def _wide(oos: pd.DataFrame, col: str) -> pd.DataFrame:
    return oos[col].unstack("Ticker").sort_index()


def _baseline_fit_wide(oos: pd.DataFrame) -> pd.Series:
    """Per-day cross-sectional OLS prediction of y from the rank baseline — the
    'expected vol' used to residualize the SURPRISE framing. Returns a (Date,Ticker)
    stacked Series of baseline-explained vol rank."""
    out = {}
    for d, g in oos.groupby(level="Date"):
        if len(g) < 6:
            continue
        B = np.c_[np.ones(len(g)), *[rankdata(g[c]) for c in BASE_COLS]]
        ry = rankdata(g["y"])
        yhat = B @ np.linalg.lstsq(B, ry, rcond=None)[0]
        out[d] = pd.Series(yhat, index=g.index.get_level_values("Ticker"))
    return pd.concat(out, names=["Date", "Ticker"])


def anomaly_report(oos: pd.DataFrame) -> dict:
    """Precision@K, regime-conditioned IC and tail-AUC for RAW (pred vs realized
    vol) and SURPRISE (both residualized vs the vol baseline) framings."""
    pred_w = _wide(oos, "pred")
    real_w = _wide(oos, "y")

    # decision-time regime axis: cross-sectional dispersion of trailing vol (≤ t).
    regime = oos.groupby(level="Date")["trail_rv20"].std()

    report = {}
    for framing in ("raw", "surprise"):
        if framing == "raw":
            p, r = pred_w, real_w
        else:
            # residualize pred and y against the baseline's per-day OLS fit (ranks)
            yhat = _baseline_fit_wide(oos)
            pr = oos.copy()
            pr["pred_s"] = pr.groupby(level="Date")["pred"].transform(
                lambda s: rankdata(s)) - yhat.loc[pr.index].values
            pr["y_s"] = pr.groupby(level="Date")["y"].transform(
                lambda s: rankdata(s)) - yhat.loc[pr.index].values
            p, r = _wide(pr, "pred_s"), _wide(pr, "y_s")

        pk = precision_sweep(p, r, ks=(1, 3, 5, 10), exclude=())
        reg = regime_conditioned_rank_ic(p, r, dispersion=regime, exclude=())
        auc = tail_detection_auc(p, r, tail_q=0.10, exclude=())
        report[framing] = {"precision": pk, "regime": reg, "auc": auc}
    return report


# ── driver ────────────────────────────────────────────────────────────────────

def main(run_perm: bool = True):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, fcols = build_panel()
    span = df.index.get_level_values("Date")
    print(f"panel: {len(df):,} rows  {span.min().date()}..{span.max().date()}  "
          f"{len(fcols)} features\n")

    # OOS folds: expanding train, predict year. Start at 2021 (≥5y train history).
    oos_years = range(2021, int(df["year"].max()) + 1)
    print("Walk-forward (expanding train -> predict year):")
    oos = walk_forward(df, fcols, oos_years)

    print("\n" + "=" * 78)
    print("PARTIAL rank-IC — skill beyond the vol baseline [sigma + HAR 5/20/60]")
    print("=" * 78)
    ics = partial_ic_report(oos)
    print(f"{'fold':>6}{'raw':>10}{'HAR-rv20':>10}{'PARTIAL':>10}{'t':>8}{'%>0':>7}{'days':>7}")
    for f in ics:
        tag = "ALL-OOS" if f.fold == -1 else str(f.fold)
        print(f"{tag:>6}{f.raw_ic:>+10.4f}{f.har_ic:>+10.4f}{f.partial_ic:>+10.4f}"
              f"{f.partial_t:>+8.1f}{f.partial_pct_pos*100:>6.0f}%{f.n_days:>7}")
    print("\nBAR: partial IC > 0.05, t > 3 (probe ref +0.067/+0.068).")
    pd.DataFrame([asdict(x) for x in ics]).to_csv(
        OUT_DIR / "gbm_volfwd_partial_ic.csv", index=False)

    if run_perm:
        print("\n" + "=" * 78)
        print("PERMUTATION IMPORTANCE on pooled OOS partial IC (skill, not vol level)")
        print("=" * 78)
        imp, base = permutation_importance_partial(oos, fcols, df, oos_years)
        print(f"base pooled partial IC = {base:+.4f}\n")
        print(imp.head(12).to_string(float_format=lambda v: f"{v:+.5f}"))
        imp.to_csv(OUT_DIR / "gbm_volfwd_perm_importance.csv")

    print("\n" + "=" * 78)
    print("PHASE-6 ANOMALY METRICS (OOS panel)")
    print("=" * 78)
    rep = anomaly_report(oos)
    rows = []
    for framing, d in rep.items():
        print(f"\n[{framing.upper()}]  Precision@K (overlap vs random):")
        for pk in d["precision"]:
            print("   " + str(pk))
            rows.append({"framing": framing, "metric": f"precision@{pk.k}",
                         "top_overlap": pk.top_overlap, "random": pk.random_overlap,
                         "top_tail_hit": pk.top_tail_hit})
        print(f"[{framing.upper()}]  Tail-detection AUC:")
        for a in d["auc"]:
            print("   " + str(a))
            rows.append({"framing": framing, "metric": f"auc_{a.task}",
                         "roc_auc": a.roc_auc, "pr_auc": a.pr_auc,
                         "prevalence": a.prevalence})
        print(f"[{framing.upper()}]  Regime-conditioned rank-IC (trail-vol dispersion):")
        for k, v in d["regime"].items():
            print("   " + str(v))
            s = v.summary
            rows.append({"framing": framing, "metric": f"regimeIC_{k}",
                         "mean_ic": s.mean_ic, "t_stat": s.t_stat,
                         "pct_pos": s.pct_positive, "n": s.n_days})
    pd.DataFrame(rows).to_csv(OUT_DIR / "gbm_volfwd_anomaly_metrics.csv", index=False)

    print(f"\nwrote CSVs -> {OUT_DIR}/gbm_volfwd_*.csv")
    return oos, ics, rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-perm", action="store_true", help="skip permutation importance")
    args = ap.parse_args()
    main(run_perm=not args.no_perm)
