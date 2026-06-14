"""
Integrated (equal-weight combined) multisector Sharpe from per-sector daily returns
saved by run_full_backtest_suite.sh (logs/f{fold}_{sector}_daily.csv).

For each fold:
  - per-sector annualised Sharpe (sanity check against the CLI report)
  - equal-weight COMBINED portfolio = mean of the 4 sector daily-return streams
    (each book is gross 1.0; equal capital => combined = average of the streams)
  - combined annualised Sharpe + annual return + the cross-sector correlation
    matrix (shows how much diversification is actually available)

Diversification can shrink the combined vol below the average sector vol, lifting
the combined Sharpe above the sector-Sharpe average — but it averages the means,
so it cannot turn a negative-mean book positive.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "logs"
SECTORS = ["semiconductors", "grid", "regional_banks", "utilities"]
ANN = 252


def _sharpe(r: pd.Series) -> float:
    r = r.dropna()
    if r.std(ddof=1) == 0 or len(r) < 2:
        return float("nan")
    return r.mean() / r.std(ddof=1) * np.sqrt(ANN)


def _load(fold: int, sector: str) -> pd.Series | None:
    p = LOGS / f"f{fold}_{sector}_daily.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, index_col=0)
    s = df.iloc[:, 0]
    s.index = pd.to_datetime(s.index)
    s.name = sector
    return s


def run_fold(fold: int):
    print("=" * 64)
    print(f"  FOLD {fold} — integrated multisector")
    print("=" * 64)
    series = {}
    for s in SECTORS:
        ser = _load(fold, s)
        if ser is None:
            print(f"  [missing] {s}")
            continue
        series[s] = ser
        print(f"  {s:16s} Sharpe={_sharpe(ser):+.2f}  "
              f"annRet={ser.mean()*ANN:+.1%}  days={len(ser)}")
    if not series:
        print("  no sector files found.")
        return

    frame = pd.DataFrame(series)
    # Equal-weight combined: average the per-sector daily streams (aligned by date).
    combined = frame.mean(axis=1, skipna=True)
    print("-" * 64)
    print(f"  [COMBINED equal-weight, {frame.shape[1]} sectors]")
    print(f"    Sharpe      = {_sharpe(combined):+.2f}")
    print(f"    Annual ret  = {combined.mean()*ANN:+.1%}")
    print(f"    Annual vol  = {combined.std(ddof=1)*np.sqrt(ANN):.1%}")
    print(f"    Days        = {len(combined.dropna())}")
    avg_sector_sharpe = np.nanmean([_sharpe(frame[c]) for c in frame.columns])
    print(f"    (avg sector Sharpe = {avg_sector_sharpe:+.2f}; "
          f"combined > avg ⇒ diversification helping)")
    print("  cross-sector daily-return correlation:")
    corr = frame.corr()
    print(corr.round(2).to_string().replace("\n", "\n    ").rjust(4))


if __name__ == "__main__":
    folds = [int(x) for x in sys.argv[1:]] or [4, 3]
    for f in folds:
        run_fold(f)
        print()
