"""
Phase-A diagnostic A7: combined-score backtest (drift re-inclusion).

Gate check PASSED (corr(pred, drift) -0.40..-0.56, not -1), so this runs the
5-sector x 3-space topk grid with:
    score_i = pred_residual_i + horizon * trailing_drift_i   (--drift-in-score)
    dual-beta neutralization                                  (config default)

Reports per-sector Sharpe (A5 dual baseline -> A7), the 5-sleeve portfolio per
space with bootstrap CI, and the leg decomposition (does the drift leg now get
EARNED instead of paid?).

Usage: python scripts/diag_a7_drift_score.py
Artifacts: data/output/backtest/multisector/<sector>_<space>_a7_daily.csv
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).parent
sys.path.insert(0, str(SCRIPTS))
from diag_multisector_portfolio import (ANN, OUT, SECTORS, SPACES,  # noqa: E402
                                        boot_ci, sharpe)

PROJECT_ROOT = SCRIPTS.parent
BT = PROJECT_ROOT / "data" / "output" / "backtest"


def run_backtest_a7(sector, space):
    cmd = [
        sys.executable, "-m", "src.phase6.main_backtest",
        "--data", f"data/output/Processed_Features_{sector}.parquet",
        "--predictions", f"data/output/Predictions_{sector}.parquet",
        "--pnl-space", space, "--sizing", "topk", "--neutralize", "dual",
        "--drift-in-score",
    ]
    r = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{sector}/{space} failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    (OUT / f"{sector}_{space}_a7_daily.csv").write_bytes(
        (BT / "model_daily_returns.csv").read_bytes())
    (OUT / f"{sector}_{space}_a7_weights.csv").write_bytes(
        (BT / "model_weights.csv").read_bytes())


def load(sector, space, suffix):
    return pd.read_csv(OUT / f"{sector}_{space}{suffix}.csv",
                       index_col=0, parse_dates=True).iloc[:, 0]


def main():
    print("[A7] combined-score (pred + H*drift) backtest, dual-neutral topk")
    for sector in SECTORS:
        for space in SPACES:
            print(f"  running {sector}/{space} ...", flush=True)
            run_backtest_a7(sector, space)

    print("\n=== 1. Sharpe: A5 dual (raw pred) -> A7 (pred + H*drift) ===")
    print(f"  {'sector':<16}" + "".join(f" {s:>20}" for s in SPACES))
    for sector in SECTORS:
        cells = []
        for space in SPACES:
            b = load(sector, space, "_dual_daily")
            a = load(sector, space, "_a7_daily")
            sb = sharpe(b[b != 0]) if (b != 0).any() else float("nan")
            sa = sharpe(a[a != 0]) if (a != 0).any() else float("nan")
            cells.append(f"{sb:+6.2f} -> {sa:+6.2f}")
        print(f"  {sector:<16}" + "".join(f" {c:>20}" for c in cells))

    print("\n=== 2. Equal-weight 5-sleeve portfolio (A7) ===")
    for space in SPACES:
        frames = [load(s, space, "_a7_daily").rename(s) for s in SECTORS]
        df = pd.concat(frames, axis=1).fillna(0.0)
        port = df.mean(axis=1)
        port = port[port.abs() > 0]
        ci, p_neg = boot_ci(port.values)
        print(f"  {space:<9} Sharpe {sharpe(port):+6.2f}   "
              f"95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}]   "
              f"ann.ret {port.mean() * ANN:+7.1%}   n_days {len(port):>3}   "
              f"P[<=0] {p_neg:.4f}")

    print("\n=== 3. Leg decomposition (A7): alpha=residual, hedge=hedged-residual ===")
    print(f"  {'sector':<16} {'mean(a)%/y':>10} {'mean(h)%/y':>10} {'net%/y':>8} "
          f"{'drift-leg%/y':>12}")
    a_rows, h_rows = [], []
    for sector in SECTORS:
        res = load(sector, "residual", "_a7_daily")
        hed = load(sector, "hedged", "_a7_daily")
        idx = res.index.intersection(hed.index)
        alpha, hedge = res.loc[idx], hed.loc[idx] - res.loc[idx]
        act = (alpha != 0) | (hed.loc[idx] != 0)
        alpha, hedge = alpha[act], hedge[act]
        a_rows.append(alpha.rename(sector))
        h_rows.append(hedge.rename(sector))
        # drift leg of the A7 book
        w = pd.read_csv(OUT / f"{sector}_residual_a7_weights.csv",
                        index_col=0, parse_dates=True)
        ret = pd.read_parquet(
            PROJECT_ROOT / f"data/output/Processed_Features_{sector}.parquet"
        )["Return"].unstack()
        drift = ret.rolling(60, min_periods=20).mean().shift(1)
        w = w.reindex(columns=ret.columns).fillna(0.0)
        dleg = (w * drift.reindex(w.index)).sum(axis=1)
        dleg = dleg[w.abs().sum(axis=1) > 0]
        print(f"  {sector:<16} {alpha.mean() * ANN:>+10.1%} "
              f"{hedge.mean() * ANN:>+10.1%} {(alpha + hedge).mean() * ANN:>+8.1%} "
              f"{dleg.mean() * ANN:>+12.1%}")
    a_port = pd.concat(a_rows, axis=1).fillna(0.0).mean(axis=1)
    h_port = pd.concat(h_rows, axis=1).fillna(0.0).mean(axis=1)
    print(f"  {'PORTFOLIO (1/5)':<16} {a_port.mean() * ANN:>+10.1%} "
          f"{h_port.mean() * ANN:>+10.1%} {(a_port + h_port).mean() * ANN:>+8.1%}")
    print("  A5 baseline: alpha +13.1%/y, drag -16.8%/y, net -3.7%/y")


if __name__ == "__main__":
    main()
