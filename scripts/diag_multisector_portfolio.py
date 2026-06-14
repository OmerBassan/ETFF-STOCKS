"""
Phase-A diagnostic A1c: cross-sector replication + the FIRST measurement of
the actual goal metric — the combined multi-sector portfolio Sharpe.

For each sector (semis, grid, regional_banks, utilities, defense*):
  1. Run model inference once (best_model.pt, 2025-01-01 -> 2026-06-10).
  2. Backtest in three PnL spaces (residual / hedged / return), sizing=topk,
     reusing the full Phase 6 engine (costs, confidence gate, etc.).
  3. Snapshot each daily-return series.

Then combine: equal-weight 1/N sleeve per sector (a sector with no active
positions that day contributes 0), and report portfolio-level annualized
Sharpe per PnL space, with a stationary-block-bootstrap CI.

*defense was the OOD sector during training — flagged separately as the
 generalization read.

Usage: python scripts/diag_multisector_portfolio.py
Artifacts: data/output/backtest/multisector/<sector>_<space>_daily.csv
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent
OUT = PROJECT_ROOT / "data" / "output" / "backtest" / "multisector"
ENGINE_DAILY = PROJECT_ROOT / "data" / "output" / "backtest" / "model_daily_returns.csv"

SECTORS = ["semiconductors", "grid", "regional_banks", "utilities", "defense"]
SPACES = ["residual", "hedged", "return"]
ANN = 252
RNG = np.random.default_rng(42)


def run_backtest(sector, space, infer):
    cmd = [
        sys.executable, "-m", "src.phase6.main_backtest",
        "--data", f"data/output/Processed_Features_{sector}.parquet",
        "--predictions", f"data/output/Predictions_{sector}.parquet",
        "--pnl-space", space, "--sizing", "topk",
    ]
    if infer:
        cmd.append("--infer")
    r = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{sector}/{space} failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    dst = OUT / f"{sector}_{space}_daily.csv"
    dst.write_bytes(ENGINE_DAILY.read_bytes())
    # pull the headline lines out of the engine report for the per-sector table
    lines = [ln.strip() for ln in r.stdout.splitlines()
             if any(k in ln for k in ("sharpe:", "annual_return:", "hit_rate:",
                                      "n_active_days:"))]
    return lines[:4]


def sharpe(x):
    sd = x.std(ddof=1)
    return float(x.mean() / sd * np.sqrt(ANN)) if sd > 0 else float("nan")


def stationary_bootstrap_idx(n, mean_block, rng):
    p = 1.0 / mean_block
    idx = np.empty(n, dtype=int)
    idx[0] = rng.integers(n)
    for t in range(1, n):
        idx[t] = rng.integers(n) if rng.random() < p else (idx[t - 1] + 1) % n
    return idx


def boot_ci(x, n_boot=5000, mean_block=10):
    x = np.asarray(x)
    out = np.empty(n_boot)
    for b in range(n_boot):
        out[b] = sharpe(pd.Series(x[stationary_bootstrap_idx(len(x), mean_block, RNG)]))
    return np.percentile(out, [2.5, 97.5]), float((out <= 0).mean())


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    print("[A1c] cross-sector replication + multi-sector portfolio")
    for sector in SECTORS:
        for i, space in enumerate(SPACES):
            tag = " (OOD sector)" if sector == "defense" else ""
            print(f"\n--- {sector}{tag} | {space} ---", flush=True)
            for ln in run_backtest(sector, space, infer=(i == 0)):
                print(f"    {ln}")

    # ── Portfolio combination ────────────────────────────────────────────
    print("\n" + "=" * 64)
    print("EQUAL-WEIGHT MULTI-SECTOR PORTFOLIO (1/N sleeves)")
    print("=" * 64)
    for in_sample_set in (SECTORS[:4], SECTORS):
        label = "+".join(s[:4] for s in in_sample_set)
        print(f"\n  Sleeves: {label}")
        for space in SPACES:
            frames = []
            for sector in in_sample_set:
                s = pd.read_csv(OUT / f"{sector}_{space}_daily.csv",
                                index_col=0, parse_dates=True).iloc[:, 0]
                frames.append(s.rename(sector))
            df = pd.concat(frames, axis=1).fillna(0.0)
            port = df.mean(axis=1)            # 1/N capital per sleeve
            port = port[port.abs() > 0]       # days with at least one active sleeve
            ci, p_neg = boot_ci(port.values)
            corr = df.replace(0.0, np.nan).corr()
            mean_corr = float(corr.values[~np.eye(len(in_sample_set), dtype=bool)].mean())
            print(f"    {space:<9} Sharpe {sharpe(port):+6.2f}   "
                  f"95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}]   "
                  f"ann.ret {port.mean() * ANN:+7.1%}   "
                  f"n_days {len(port):>3}   "
                  f"mean sleeve corr {mean_corr:+.2f}")

    print("\n  Goal: combined-portfolio Sharpe > 1.5 in a TRADEABLE space "
          "(hedged or return), not residual.")


if __name__ == "__main__":
    main()
