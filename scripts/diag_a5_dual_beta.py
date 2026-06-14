"""
Phase-A diagnostic A5: does dual-beta (market+peer) weight neutralization
recover the tradeable alpha?

Runs the 5-sector x 3-space topk grid WITH --neutralize dual, then reports:
  1. Before/after Sharpe per sector x space (baseline = the A1c run, which had
     NO neutralization on the topk path).
  2. Portfolio-level 1/N sleeves per space, with block-bootstrap CI (A1c format).
  3. A4 re-decomposition on the dual series: hedge_leg = hedged - residual.
     Success: mean drag (was -17.7%/yr) collapses toward 0, alpha survives.
  4. Held-weight neutrality: |sum(w)| ~ 0 exactly; |sum(w*beta)| loose (~0.05*gross)
     because apply_overlapping_tranches averages 5 daily tranches, each neutral
     against its own date's betas.
  5. Alpha retention on high-cond days (from neutralize_diag.csv).

Usage: python scripts/diag_a5_dual_beta.py
Artifacts: data/output/backtest/multisector/<sector>_<space>_dual_daily.csv (+ _weights, _diag)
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


def run_backtest_dual(sector, space, infer):
    cmd = [
        sys.executable, "-m", "src.phase6.main_backtest",
        "--data", f"data/output/Processed_Features_{sector}.parquet",
        "--predictions", f"data/output/Predictions_{sector}.parquet",
        "--pnl-space", space, "--sizing", "topk", "--neutralize", "dual",
    ]
    if infer:
        cmd.append("--infer")
    r = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{sector}/{space} failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    (OUT / f"{sector}_{space}_dual_daily.csv").write_bytes(
        (BT / "model_daily_returns.csv").read_bytes())
    (OUT / f"{sector}_{space}_dual_weights.csv").write_bytes(
        (BT / "model_weights.csv").read_bytes())
    diag = BT / "neutralize_diag.csv"
    if diag.exists():
        (OUT / f"{sector}_{space}_dual_diag.csv").write_bytes(diag.read_bytes())


def load(sector, space, dual):
    suffix = "_dual_daily" if dual else "_daily"
    return pd.read_csv(OUT / f"{sector}_{space}{suffix}.csv",
                       index_col=0, parse_dates=True).iloc[:, 0]


def main():
    print("[A5] dual-beta neutralization validation (topk, all sectors/spaces)")
    for sector in SECTORS:
        for i, space in enumerate(SPACES):
            print(f"  running {sector}/{space} ...", flush=True)
            run_backtest_dual(sector, space, infer=False)  # predictions exist

    # ── 1. Before/after Sharpe table ────────────────────────────────────
    print("\n=== 1. Sharpe before (no neutralization) -> after (dual) ===")
    print(f"  {'sector':<16}" + "".join(f" {s:>20}" for s in SPACES))
    for sector in SECTORS:
        cells = []
        for space in SPACES:
            b = load(sector, space, dual=False)
            a = load(sector, space, dual=True)
            sb = sharpe(b[b != 0]) if (b != 0).any() else float("nan")
            sa = sharpe(a[a != 0]) if (a != 0).any() else float("nan")
            cells.append(f"{sb:+6.2f} -> {sa:+6.2f}")
        print(f"  {sector:<16}" + "".join(f" {c:>20}" for c in cells))

    # ── 2. Portfolio level ───────────────────────────────────────────────
    print("\n=== 2. Equal-weight 5-sleeve portfolio (dual) ===")
    for space in SPACES:
        frames = [load(s, space, dual=True).rename(s) for s in SECTORS]
        df = pd.concat(frames, axis=1).fillna(0.0)
        port = df.mean(axis=1)
        port = port[port.abs() > 0]
        ci, p_neg = boot_ci(port.values)
        print(f"  {space:<9} Sharpe {sharpe(port):+6.2f}   "
              f"95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}]   "
              f"ann.ret {port.mean() * ANN:+7.1%}   n_days {len(port):>3}   "
              f"P[<=0] {p_neg:.4f}")

    # ── 3. A4 re-decomposition on dual series ────────────────────────────
    print("\n=== 3. Leg decomposition (dual): alpha=residual, hedge=hedged-residual ===")
    print(f"  {'sector':<16} {'corr(a,h)':>9} {'mean(a)%/y':>10} {'mean(h)%/y':>10} "
          f"{'net%/y':>8} {'h<0 days':>8}")
    a_rows, h_rows = [], []
    for sector in SECTORS:
        res = load(sector, "residual", dual=True)
        hed = load(sector, "hedged", dual=True)
        idx = res.index.intersection(hed.index)
        alpha = res.loc[idx]
        hedge = hed.loc[idx] - alpha
        act = (alpha != 0) | (hed.loc[idx] != 0)
        alpha, hedge = alpha[act], hedge[act]
        a_rows.append(alpha.rename(sector))
        h_rows.append(hedge.rename(sector))
        c = float(np.corrcoef(alpha, hedge)[0, 1])
        print(f"  {sector:<16} {c:>+9.3f} {alpha.mean() * ANN:>+10.1%} "
              f"{hedge.mean() * ANN:>+10.1%} {(alpha + hedge).mean() * ANN:>+8.1%} "
              f"{(hedge < 0).mean():>8.0%}")
    a_port = pd.concat(a_rows, axis=1).fillna(0.0).mean(axis=1)
    h_port = pd.concat(h_rows, axis=1).fillna(0.0).mean(axis=1)
    print(f"  {'PORTFOLIO (1/5)':<16} "
          f"{float(np.corrcoef(a_port, h_port)[0, 1]):>+9.3f} "
          f"{a_port.mean() * ANN:>+10.1%} {h_port.mean() * ANN:>+10.1%} "
          f"{(a_port + h_port).mean() * ANN:>+8.1%}")
    print("  Baseline (A4, no neutralization): portfolio alpha +15.4%/y, drag -17.7%/y")

    # ── 4. Held-weight neutrality ─────────────────────────────────────────
    print("\n=== 4. Held-weight neutrality (return-space dual weights) ===")
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from phase6.portfolio import compute_rolling_beta
    for sector in SECTORS:
        w = pd.read_csv(OUT / f"{sector}_return_dual_weights.csv",
                        index_col=0, parse_dates=True)
        data = pd.read_parquet(
            PROJECT_ROOT / f"data/output/Processed_Features_{sector}.parquet")
        ret = data["Return"].unstack()
        mkt = ret["SPY"]
        peer = ret.drop(columns=["SPY"]).mean(axis=1)
        b_mkt = compute_rolling_beta(ret, mkt, lookback=60, min_periods=20)
        b_peer = compute_rolling_beta(ret, peer, lookback=60, min_periods=20)
        w = w.reindex(columns=ret.columns).fillna(0.0)
        act = w.abs().sum(axis=1) > 0
        wa = w[act]
        dollar = wa.sum(axis=1).abs()
        nb_m = (wa * b_mkt.reindex(wa.index)).sum(axis=1).abs()
        nb_p = (wa * b_peer.reindex(wa.index)).sum(axis=1).abs()
        gross = wa.abs().sum(axis=1)
        print(f"  {sector:<16} |sum w| max {dollar.max():.2e}   "
              f"|net b_mkt| mean {nb_m.mean():.4f} max {nb_m.max():.4f}   "
              f"|net b_peer| mean {nb_p.mean():.4f} max {nb_p.max():.4f}   "
              f"gross mean {gross.mean():.3f}")

    # ── 5. Alpha retention on high-cond days ─────────────────────────────
    print("\n=== 5. High-cond days (lstsq least-norm caution) ===")
    any_high = False
    for sector in SECTORS:
        f = OUT / f"{sector}_residual_dual_diag.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f, parse_dates=["date"])
        hc = d[d["high_cond"]]
        if len(hc) == 0:
            continue
        any_high = True
        res = load(sector, "residual", dual=True)
        on = res[res.index.isin(hc["date"])]
        off = res[~res.index.isin(hc["date"]) & (res != 0)]
        print(f"  {sector:<16} high-cond days: {len(hc):>3}   "
              f"alpha mean on-days {on.mean() * ANN:+.1%}/y vs off-days "
              f"{off.mean() * ANN:+.1%}/y   max|w| on-days {hc['max_abs_w'].max():.3f}")
    if not any_high:
        print("  no high-cond (>1e8) dates in any sector — collinearity not binding.")


if __name__ == "__main__":
    main()
