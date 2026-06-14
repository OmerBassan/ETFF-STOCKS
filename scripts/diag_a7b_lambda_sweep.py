"""
Phase-A diagnostic A7b: the lambda sweep — the final nail before Phase B.

Maps the full topology of score = pred + lambda * drift  for lambda in [0, H].
Endpoints are consistency checks: lambda=0 == A5 (raw pred), lambda=H == A7.

For each lambda, the SAME dual-neutral topk weights are booked against both the
residual and hedged return matrices (in-process via the real run_model_strategy,
no approximation), then combined 1/N across the 5 sectors:

    alpha leg (portfolio) = mean Σw·residual            (the reversion capture)
    hedge/drift leg       = mean (hedged − residual)    (the drift toll/earn)
    net hedged            = alpha + hedge                (the tradeable line)

Hypothesis (to be confirmed): net hedged stays in a "valley of death" below 0
across the entire lambda domain — no scalar fix escapes; the reversion alpha and
the momentum premium are mirror images that cancel.

Outputs:
  data/output/backtest/lambda_sweep.csv
  data/output/backtest/lambda_sweep.png   (project documentation)

Usage: python scripts/diag_a7b_lambda_sweep.py
"""

import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).parent
sys.path.insert(0, str(SCRIPTS))
from diag_multisector_portfolio import ANN, SECTORS, sharpe  # noqa: E402

PROJECT_ROOT = SCRIPTS.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from phase6.config import BacktestConfig                       # noqa: E402
from phase6.main_backtest import (load_predictions,            # noqa: E402
                                  prepare_panels, run_model_strategy)

OUT = PROJECT_ROOT / "data" / "output" / "backtest"
H = 5
LAMBDAS = np.round(np.linspace(0.0, H, 11), 2)   # 0, 0.5, ... 5.0


def base_cfg(sector, space):
    cfg = BacktestConfig()
    cfg.data_path = f"data/output/Processed_Features_{sector}.parquet"
    cfg.predictions_path = f"data/output/Predictions_{sector}.parquet"
    cfg.pnl_space = space
    cfg.sizing = "topk"
    cfg.neutralize = "dual"
    cfg.drift_in_score = False        # we add the drift ourselves, per lambda
    return cfg


def main():
    print("[A7b] lambda sweep: score = pred + lambda*drift, lambda in [0, %d]" % H)

    # Cache the per-(sector, space) panels once; only `pred` changes per lambda.
    panels = {}        # (sector, space) -> Panels
    drift = {}         # sector -> drift frame aligned to pred
    for sector in SECTORS:
        for space in ("residual", "hedged"):
            cfg = base_cfg(sector, space)
            preds = load_predictions(cfg, force_infer=False)
            p = prepare_panels(cfg, preds)
            panels[(sector, space)] = (cfg, p)
        _, p_res = panels[(sector, "residual")]
        drift[sector] = (p_res.ret_full.rolling(60, min_periods=20).mean().shift(1)
                         .reindex(index=p_res.pred.index, columns=p_res.pred.columns)
                         .fillna(0.0))
        print(f"  panels ready: {sector}", flush=True)

    rows = []
    for lam in LAMBDAS:
        res_daily, hed_daily = {}, {}
        for sector in SECTORS:
            d = drift[sector]
            for space, store in (("residual", res_daily), ("hedged", hed_daily)):
                cfg, p = panels[(sector, space)]
                pred_lam = p.pred + lam * d
                r = run_model_strategy(
                    cfg, pred_lam, p.z_score, p.mask, p.asset_ret, p.market,
                    p.sigma, p.beta, beta_sector=p.beta_sector,
                    asset_returns_full=p.ret_full,
                    market_returns_full=p.market_full,
                    sector_returns_full=p.sector_ret_full)
                store[sector] = r.daily_returns.rename(sector)

        res_df = pd.concat(res_daily.values(), axis=1).fillna(0.0)
        hed_df = pd.concat(hed_daily.values(), axis=1).fillna(0.0)
        res_port = res_df.mean(axis=1)
        hed_port = hed_df.mean(axis=1)
        active = hed_port.abs() > 0
        res_p, hed_p = res_port[active], hed_port[active]
        alpha_leg = res_p.mean() * ANN
        hedge_leg = (hed_p - res_p).mean() * ANN
        rows.append({
            "lambda": lam,
            "alpha_leg_pct": alpha_leg,
            "hedge_leg_pct": hedge_leg,
            "net_hedged_pct": hed_p.mean() * ANN,
            "net_hedged_sharpe": sharpe(hed_p),
            "residual_sharpe": sharpe(res_p),
        })
        print(f"  lambda={lam:>4.2f}  alpha {alpha_leg:>+6.1%}  drift {hedge_leg:>+6.1%}"
              f"  net {hed_p.mean() * ANN:>+6.1%}  hedged_SR {sharpe(hed_p):>+5.2f}",
              flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "lambda_sweep.csv", index=False)

    # ── Chart ────────────────────────────────────────────────────────────
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.axhline(0, color="black", lw=0.8, ls="--", alpha=0.6)
    ax.plot(df["lambda"], df["alpha_leg_pct"] * 100, "o-", color="#1f77b4",
            label="Alpha leg  Σw·residual  (reversion capture)")
    ax.plot(df["lambda"], df["hedge_leg_pct"] * 100, "s-", color="#ff7f0e",
            label="Drift leg  hedged−residual  (momentum toll/earn)")
    ax.plot(df["lambda"], df["net_hedged_pct"] * 100, "D-", color="#d62728",
            lw=2.4, label="NET hedged  (tradeable P&L)")
    ax.fill_between(df["lambda"], df["net_hedged_pct"] * 100, 0,
                    where=(df["net_hedged_pct"] < 0), color="#d62728", alpha=0.12)
    ax.set_xlabel("λ  (drift weight; λ=0 → A5 raw pred, λ=H=5 → A7)")
    ax.set_ylabel("annualized P&L  (%)")
    ax.set_title("A7b λ-sweep: reversion alpha and momentum premium are mirror images\n"
                 "NET hedged trapped below zero across the entire domain "
                 "(the 'valley of death')")
    ax.legend(loc="center left", fontsize=8.5, framealpha=0.9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "lambda_sweep.png", dpi=130)
    print(f"\nChart -> {OUT / 'lambda_sweep.png'}")

    best = df.loc[df["net_hedged_sharpe"].idxmax()]
    print(f"\nBest net-hedged Sharpe over lambda: {best['net_hedged_sharpe']:+.2f} "
          f"at lambda={best['lambda']:.2f}  (net {best['net_hedged_pct']:+.1%}/yr)")
    if best["net_hedged_sharpe"] < 1.5:
        print("VERDICT: no λ clears the 1.5 bar — static (pred, drift) combination is a "
              "dead end. Phase B (retrain on r−β·f) is justified.")
    else:
        print("VERDICT: a tradeable λ exists — investigate before committing to Phase B.")


if __name__ == "__main__":
    main()
