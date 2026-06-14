"""
IC-by-conviction-decile diagnostic — does high model conviction predict higher accuracy?

This is the selection-bias-free test behind "make the backtest pickier / trade only
strong-confidence days". The confidence gate (cfg.confidence_threshold) trades only the
top-conviction DAYS, where conviction = pred_spread (cross-sectional std of the day's
predictions). Gating only helps if high-conviction days actually have higher rank-IC.

Method (per fold, pooled over the 4 trained sectors):
  1. Run inference → per-(date,ticker) pred (5d cumulative forward, z-scored head).
  2. Realized target = Σ_{k=1..H} Hedged_Return[t+k] per ticker (forward cumulative).
  3. Per sector-day: cross-sectional Spearman rank-IC(pred, realized) + conviction
     (pred_spread = cross-sectional std of pred that day).
  4. Bucket sector-days into conviction deciles; report mean rank-IC + day hit-rate
     (fraction of days with IC>0) per decile.

Read: if the top conviction deciles show clearly higher / positive IC, gating is
justified. If IC is flat (and ~0) across deciles, conviction is uninformative and
"being pickier" is curve-fitting on fewer samples.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from phase6.config import BacktestConfig
from phase6.inference import run_inference

SECTORS = ["semiconductors", "grid", "regional_banks", "utilities"]
CKPT = {4: "checkpoints/fold4/best.pt", 3: "checkpoints/best3.pt"}
H = 5


def realized_forward(parquet_path: Path) -> pd.Series:
    """Σ_{k=1..H} Hedged_Return[t+k] per (Date,Ticker), indexed like the panel."""
    df = pd.read_parquet(parquet_path)
    r = df["Hedged_Return"]
    fwd = None
    for k in range(1, H + 1):
        shifted = r.groupby(level="Ticker").shift(-k)
        fwd = shifted if fwd is None else (fwd + shifted)
    fwd.name = "realized_fwd"
    return fwd


def per_day_records(fold: int):
    recs = []
    for sector in SECTORS:
        cfg = BacktestConfig()
        cfg.data_path = f"data/output/Processed_Features_{sector}.parquet"
        cfg.checkpoint_path = CKPT[fold]
        try:
            preds = run_inference(cfg)               # (Date,Ticker) -> pred_day5
        except Exception as exc:
            print(f"  [{sector}] inference failed: {exc}")
            continue
        pred = preds["pred_day5"].rename("pred")
        realized = realized_forward(cfg.data_full_path)
        joined = pd.concat([pred, realized], axis=1, join="inner").dropna()
        # Per (sector,date): cross-sectional rank-IC and conviction (pred dispersion).
        for date, g in joined.groupby(level="Date"):
            if len(g) < 5:
                continue
            ic = spearmanr(g["pred"], g["realized_fwd"]).correlation
            if ic != ic:
                continue
            recs.append({"sector": sector, "date": date,
                         "ic": ic, "conviction": float(g["pred"].std(ddof=1))})
    return pd.DataFrame(recs)


def run_fold(fold: int):
    print("=" * 64)
    print(f"  FOLD {fold} — IC by conviction decile (pooled over sectors)")
    print("=" * 64)
    rec = per_day_records(fold)
    if rec.empty:
        print("  no records.")
        return
    print(f"  sector-days: {len(rec)}   overall mean per-day IC: {rec['ic'].mean():+.4f}"
          f"   day hit-rate(IC>0): {(rec['ic']>0).mean():.1%}")
    rec["decile"] = pd.qcut(rec["conviction"].rank(method="first"), 10,
                            labels=False, duplicates="drop")
    print(f"  {'decile':>6} {'meanIC':>9} {'IC>0 rate':>10} {'meanConv':>10} {'n':>5}")
    for d, g in rec.groupby("decile"):
        print(f"  {int(d):>6} {g['ic'].mean():>+9.4f} {(g['ic']>0).mean():>9.1%} "
              f"{g['conviction'].mean():>10.4f} {len(g):>5}")
    top = rec[rec["decile"] >= 8]["ic"].mean()
    bot = rec[rec["decile"] <= 1]["ic"].mean()
    print(f"  top-2 deciles meanIC={top:+.4f}  vs  bottom-2 meanIC={bot:+.4f}  "
          f"=> {'GATING JUSTIFIED' if top - bot > 0.02 else 'conviction uninformative'}")


if __name__ == "__main__":
    folds = [int(x) for x in sys.argv[1:]] or [4, 3]
    for f in folds:
        run_fold(f)
        print()
