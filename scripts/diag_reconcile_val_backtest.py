"""
Phase-A diagnostic A1: reconcile the training validation proxy with the
backtest PnL on common windows.

Replays the EXACT training-validation metric pipeline (same ETFDataset
geometry, same gamma proxy, same rank_ic / ls_sharpe functions) with the
deployed checkpoint, per sector, over:

  - 2023 (fold 2 val year — where the deployed weights actually fit)
  - 2025 (fold 4 val year == the backtest window that lost -9.5%)

Reference points from the training log (RESULTS_SUMMARY.md):
  fold 4 epoch 1 (the deployed state): val RankIC +0.1451, ~Sharpe +3.47,
  hit 54.3%, top10-bot10 +1.284%  (averaged across the 4-sector ConcatDataset)
Realized backtest on 2025+ (semis only): Sharpe -0.59, hit 45.4%.

Interpretation:
  - Replay 2025 ~= training numbers  -> inference path faithful; the gap is in
    residual->PnL conversion (sizing/costs/return-space/confidence gate).
  - Replay 2025 ~= 0 or negative     -> training-log val numbers don't
    reproduce; suspect checkpoint identity or loader/geometry skew.

Usage:  python scripts/diag_reconcile_val_backtest.py
"""

import sys

import numpy as np
import torch

from _diag_common import (SECTOR_PARQUETS, load_checkpoint,
                          run_model_over_window)

sys.path.insert(0, "src")
from phase5.engine import _compute_ls_sharpe                       # noqa: E402
from phase5.metrics import (calculate_baseline_metrics,            # noqa: E402
                            calculate_hit_rate, calculate_rank_ic)

WINDOWS = [
    ("2023 (fold2 val)", "2023-01-01", "2023-12-31"),
    ("2025 (fold4 val / backtest)", "2025-01-01", "2025-12-31"),
]


def evaluate_sector(model, sector, start, end):
    res = run_model_over_window(model, SECTOR_PARQUETS[sector], start, end)
    preds, targets = res["preds"], res["targets"]      # (B, 1, N_max)
    return {
        "n_windows": preds.shape[0],
        "rank_ic": calculate_rank_ic(preds, targets),
        "hit": calculate_hit_rate(preds, targets),
        "t10_b10": calculate_baseline_metrics(preds, targets)["top10_minus_bottom10"],
        "ls_sharpe": _compute_ls_sharpe(preds, targets, forecast_horizon=5),
    }


def main():
    print("[A1] val-proxy vs backtest reconciliation (deployed best_model.pt)")
    model = load_checkpoint()

    for label, start, end in WINDOWS:
        print(f"\n=== {label}:  {start} -> {end} ===")
        print(f"  {'sector':<16} {'n_win':>5} {'RankIC':>8} {'hit':>6} "
              f"{'t10-b10%':>9} {'~Sharpe':>8}")
        rows = []
        for sector in SECTOR_PARQUETS:
            try:
                m = evaluate_sector(model, sector, start, end)
            except Exception as e:
                print(f"  {sector:<16} FAILED: {e}")
                continue
            rows.append(m)
            print(f"  {sector:<16} {m['n_windows']:>5} {m['rank_ic']:>+8.4f} "
                  f"{m['hit']:>6.1%} {m['t10_b10']:>+9.3f} {m['ls_sharpe']:>+8.2f}")
        if rows:
            w = np.array([r["n_windows"] for r in rows], dtype=float)
            w /= w.sum()
            avg_ric = float(sum(r["rank_ic"] * wi for r, wi in zip(rows, w)))
            avg_hit = float(sum(r["hit"] * wi for r, wi in zip(rows, w)))
            avg_t = float(sum(r["t10_b10"] * wi for r, wi in zip(rows, w)))
            avg_s = float(np.mean([r["ls_sharpe"] for r in rows]))
            print(f"  {'WEIGHTED AVG':<16} {'':>5} {avg_ric:>+8.4f} "
                  f"{avg_hit:>6.1%} {avg_t:>+9.3f} {avg_s:>+8.2f}")

    print("\n  Reference (training log, fold 4 epoch 1 = deployed state):")
    print("    val RankIC +0.1451 | hit 54.3% | t10-b10 +1.284% | ~Sharpe +3.47")
    print("  Reference (realized backtest 2025+, semis, kelly+beta-neutral,")
    print("    return-space, 5bps costs): Sharpe -0.59 | hit 45.4%")


if __name__ == "__main__":
    main()
