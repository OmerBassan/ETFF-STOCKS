"""
Horizon sensitivity of the existing model's signal — NO RETRAIN.

The model emits one prediction per (date,ticker) (trained on the 5d cumulative
forward hedged return). This measures the cross-sectional rank-IC of that SAME
prediction against the realized forward cumulative Hedged_Return over a range of
horizons H. If IC is ~0 at H=5 but rises at H=20/40, the reversion/momentum the
model captured simply plays out over a longer window → the structural fix is the
horizon, not hyperparameters.

Pooled across the 4 trained sectors (multisector), per fold.
Per sector-day: Spearman rank-IC(pred, Σ_{k=1..H} Hedged_Return[t+k]).
Reports mean per-day IC, day hit-rate (IC>0), and n, for each H.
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
HORIZONS = [5, 10, 20, 40, 60]


def forward_cum(r: pd.Series, H: int) -> pd.Series:
    """Σ_{k=1..H} r[t+k] per Ticker."""
    fwd = None
    for k in range(1, H + 1):
        s = r.groupby(level="Ticker").shift(-k)
        fwd = s if fwd is None else fwd + s
    return fwd


def fold_table(fold: int):
    # 1) inference once per sector → pred, plus the sector's Hedged_Return series.
    pred_by_sector, ret_by_sector = {}, {}
    for sector in SECTORS:
        cfg = BacktestConfig()
        cfg.data_path = f"data/output/Processed_Features_{sector}.parquet"
        cfg.checkpoint_path = CKPT[fold]
        try:
            preds = run_inference(cfg)
        except Exception as exc:
            print(f"  [{sector}] inference failed: {exc}")
            continue
        pred_by_sector[sector] = preds["pred_day5"].rename("pred")
        ret_by_sector[sector] = pd.read_parquet(cfg.data_full_path)["Hedged_Return"]

    print("=" * 60)
    print(f"  FOLD {fold} — rank-IC vs realized horizon (pooled sectors)")
    print("=" * 60)
    print(f"  {'H(days)':>8} {'meanIC':>9} {'IC>0 rate':>10} {'sectordays':>11}")
    for H in HORIZONS:
        ics = []
        for sector, pred in pred_by_sector.items():
            realized = forward_cum(ret_by_sector[sector], H).rename("realized")
            joined = pd.concat([pred, realized], axis=1, join="inner").dropna()
            for date, g in joined.groupby(level="Date"):
                if len(g) < 5:
                    continue
                ic = spearmanr(g["pred"], g["realized"]).correlation
                if ic == ic:
                    ics.append(ic)
        ics = np.array(ics)
        if len(ics) == 0:
            print(f"  {H:>8} {'n/a':>9}")
            continue
        print(f"  {H:>8} {ics.mean():>+9.4f} {(ics>0).mean():>9.1%} {len(ics):>11}")


if __name__ == "__main__":
    folds = [int(x) for x in sys.argv[1:]] or [3, 4]
    for f in folds:
        fold_table(f)
        print()
