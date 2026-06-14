"""
Phase 2.3 + 2.4 — Hold-length sweep and retrain decision gate

Runs the full signal → weights → backtest pipeline for each hold horizon in
{3, 5, 10, 21, 40} days and reports a comparison table of Sharpe, Sortino,
and Max Drawdown in both 'return' and 'hedged' spaces (and optionally the
portfolio-overlay space from Phase 2.2).

The sweep uses ``apply_rebalance_schedule`` (strict holds) rather than the
overlapping-tranche rolling mean, so each row answers: "if I held for exactly
h days between rebalances, what was the annualised Sharpe?"

Usage:
    python -m src.phase6.hold_sweep
    python -m src.phase6.hold_sweep --data data/output/Processed_Features_grid.parquet
    python -m src.phase6.hold_sweep --with-overlay
    python -m src.phase6.hold_sweep --infer

Phase 2.4 decision gate
-----------------------
After printing the table, the script auto-classifies the result into one of:

  [HARVESTABLE]  Best hedged Sharpe ≥ 1.0, at any horizon
                 → alpha survives factor removal; proceed to Phase 3 (regime gate).

  [BETA-DRIFT]   Best hedged Sharpe ≥ 0.5 AND best hedged horizon < best return horizon
                 → longer holds accumulate too much beta drift; shorten hold and/or
                   re-target model to causal-hedge residual (B1.2).

  [SIGNAL-WEAK]  Best hedged Sharpe < 0.5 at every horizon
                 → factor removal doesn't help; signal is too weak or regime-dependent.
                   Run regime-conditioned analysis before deciding on retrain.
"""

import argparse
import sys
from pathlib import Path
from copy import deepcopy

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from phase6.config import BacktestConfig
from phase6.main_backtest import load_predictions, prepare_panels
from phase6.signal_generator import build_alpha, apply_confidence_gate
from phase6.portfolio import (
    kelly_long_short, top_k_long_short, beta_neutralize,
    apply_rebalance_schedule,
)
from phase6.engine import run_backtest, log_to_simple
from phase6 import metrics as M

HORIZONS = [3, 5, 10, 21, 40]


# ── helpers ─────────────────────────────────────────────────────────────────

def _build_weights(cfg, pred, z_score, mask, sigma, beta, beta_sector):
    """Build alpha and Kelly weights (same signal regardless of hold horizon)."""
    alpha = build_alpha(
        pred, z_score, mask,
        sigma_threshold=cfg.sigma_threshold,
        event_gating=cfg.event_gating,
        min_shocks=cfg.min_shocks,
        demean=cfg.demean_alpha,
    )
    alpha = apply_confidence_gate(
        alpha, z_score,
        confidence_metric=getattr(cfg, "confidence_metric", "pred_spread"),
        confidence_threshold=getattr(cfg, "confidence_threshold", 0.0),
        dispersion_lookback=getattr(cfg, "confidence_dispersion_lookback", 20),
    )
    if cfg.sizing == "kelly":
        weights = kelly_long_short(
            alpha, sigma,
            gross_exposure=cfg.gross_exposure,
            dollar_neutral=cfg.dollar_neutral,
            max_weight=cfg.max_weight,
            sigma_floor=cfg.sigma_floor,
        )
        if cfg.beta_neutral and beta is not None:
            weights = beta_neutralize(
                weights, beta,
                beta_sector=beta_sector,
                gross_exposure=cfg.gross_exposure,
            )
    else:
        weights = top_k_long_short(
            alpha, top_k=cfg.top_k,
            gross_exposure=cfg.gross_exposure,
            dollar_neutral=cfg.dollar_neutral,
        )
    return weights


def _run_one(weights, asset_ret, market, cfg, horizon):
    """Apply strict-hold schedule and run the backtest engine."""
    w_held = apply_rebalance_schedule(weights, horizon)
    return run_backtest(
        w_held, asset_ret, market_log_returns=market,
        transaction_cost_bps=cfg.transaction_cost_bps,
        annualization_factor=cfg.annualization_factor,
    )


def _fmt_row(h, res_ret, res_hed, res_ovl=None):
    def _s(r):
        s = r.summary
        return (
            f"{s.get('sharpe', float('nan')):+.3f}",
            f"{s.get('sortino', float('nan')):+.3f}",
            f"{s.get('max_drawdown', float('nan')):+.3f}",
            s.get("n_active_days", 0),
        )
    rr = _s(res_ret)
    rh = _s(res_hed)
    row = (
        f"  {h:>3}d  │  "
        f"Shr {rr[0]}  Srt {rr[1]}  MDD {rr[2]}  ({rr[3]}d)  │  "
        f"Shr {rh[0]}  Srt {rh[1]}  MDD {rh[2]}  ({rh[3]}d)"
    )
    if res_ovl is not None:
        ov = res_ovl  # summary dict, not BacktestResult
        row += (
            f"  │  Shr {ov.get('sharpe', float('nan')):+.3f}  "
            f"Srt {ov.get('sortino', float('nan')):+.3f}  "
            f"MDD {ov.get('max_drawdown', float('nan')):+.3f}"
        )
    return row


# ── decision gate (Phase 2.4) ────────────────────────────────────────────────

def _decision_gate(results: list[dict]):
    """
    Print a structured recommendation based on the sweep output.

    Args:
        results: list of dicts with keys 'horizon', 'sharpe_return', 'sharpe_hedged'.
    """
    if not results:
        print("\n[Phase 2.4] No sweep results — cannot diagnose.")
        return

    best_ret  = max(results, key=lambda x: x["sharpe_return"])
    best_hed  = max(results, key=lambda x: x["sharpe_hedged"])
    shr_hed_best = best_hed["sharpe_hedged"]
    shr_ret_best = best_ret["sharpe_return"]

    print("\n" + "=" * 70)
    print("PHASE 2.4 — RETRAIN DECISION GATE")
    print("=" * 70)
    print(f"  Best return-space  Sharpe: {shr_ret_best:+.3f}  at horizon={best_ret['horizon']}d")
    print(f"  Best hedged-space  Sharpe: {shr_hed_best:+.3f}  at horizon={best_hed['horizon']}d")

    # Hedge lift: how much does the per-name hedge improve on return-space at the same horizon?
    lift_at_best_ret = None
    for r in results:
        if r["horizon"] == best_ret["horizon"]:
            lift_at_best_ret = r["sharpe_hedged"] - r["sharpe_return"]
            break
    if lift_at_best_ret is not None:
        print(f"  Hedge lift at h={best_ret['horizon']}d:  {lift_at_best_ret:+.3f}  "
              f"({'positive — hedging helps' if lift_at_best_ret > 0.1 else 'negligible'})")

    print()
    if shr_hed_best >= 1.0:
        print("  [HARVESTABLE] ✓")
        print("    Best hedged Sharpe ≥ 1.0 — alpha survives causal factor removal.")
        print("    Recommended next step: Phase 3 — regime/dispersion gate,")
        print(f"    then final validation at h={best_hed['horizon']}d in hedged space.")

    elif shr_hed_best >= 0.5:
        if best_hed["horizon"] < best_ret["horizon"]:
            print("  [BETA-DRIFT] !")
            print("    Hedged Sharpe peaks at a SHORTER horizon than return Sharpe.")
            print("    This is the beta-drift signature: longer holds accumulate tracking")
            print("    error that overwhelms the per-name hedge.")
            print("    Recommended fix options (B1.2 / B1.3):")
            print(f"      1. Shorten rebalance_horizon from 40 to {best_hed['horizon']}d")
            print("      2. Re-target the model to predict the CAUSAL-hedge residual")
            print("         (align training target with the harvestable return).")
        else:
            print("  [MARGINAL] ~")
            print("    Hedged Sharpe is borderline (0.5–1.0). Beta drift may not be the")
            print("    only problem — regime conditioning may matter more.")
            print("    Recommended: run Phase 3 (regime gate) before deciding on retrain.")

    else:  # < 0.5
        hedge_helps = shr_hed_best > shr_ret_best + 0.1
        print("  [SIGNAL-WEAK] ✗")
        print("    Best hedged Sharpe < 0.5 — factor removal does not rescue alpha.")
        if hedge_helps:
            print("    Hedging does improve Sharpe, but the residual signal is too small.")
            print("    This points to regime dependence (A2) rather than pure beta drift.")
        else:
            print("    Hedging does not improve Sharpe — the signal itself is weak.")
        print("    Recommended: build the regime/dispersion gate (Phase 3) first.")
        print("    Evaluate conditioned on high-dispersion periods before deciding retrain.")

    print("=" * 70)


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Phase 2.3 + 2.4: hold-length sweep")
    ap.add_argument("--infer", action="store_true")
    ap.add_argument("--data", type=str, default=None)
    ap.add_argument("--predictions", type=str, default=None)
    ap.add_argument("--with-overlay", action="store_true",
                    help="Also run Phase 2.2 portfolio-level factor overlay")
    ap.add_argument("--horizons", type=int, nargs="+", default=HORIZONS,
                    help="Hold horizons to sweep (default: 3 5 10 21 40)")
    ap.add_argument("--allow-noncausal", action="store_true")
    args = ap.parse_args()

    cfg = BacktestConfig()
    if args.data:
        cfg.data_path = args.data
    if args.predictions:
        cfg.predictions_path = args.predictions
    if args.allow_noncausal:
        cfg.allow_noncausal = True

    from phase6.causal_guard import assert_causal
    assert_causal(cfg.data_full_path, allow_unconfirmed=getattr(cfg, "allow_noncausal", False))

    # ── 1. Load predictions and panels ──────────────────────────────────────
    # Panels is a namedtuple — attribute access survives field additions (the old
    # 8-field positional unpack broke when ret_full/market_full were appended).
    preds = load_predictions(cfg, force_infer=args.infer)
    panels = prepare_panels(cfg, preds)
    pred, z_score, mask = panels.pred, panels.z_score, panels.mask
    asset_ret_log, market_log = panels.asset_ret, panels.market
    sigma, beta, beta_sector = panels.sigma, panels.beta, panels.beta_sector

    # Simple returns for the overlay (engine converts internally; we need simple here)
    from phase6.engine import log_to_simple
    asset_ret_simple = log_to_simple(asset_ret_log)

    # ── 2. Precompute per-name causal hedged returns (once, no beta freeze) ──
    print("\n-> Computing causal hedged returns panel (this may take ~30s) ...")
    from phase6.factor_hedge import compute_hedged_returns, sector_name_from_path
    data_full = pd.read_parquet(cfg.data_full_path)
    dates_full = data_full.index.get_level_values("Date")
    ret_full_log = data_full["Return"].unstack("Ticker")

    sname = sector_name_from_path(cfg.data_path)
    sector_csv = cfg.PROJECT_ROOT / "data" / "input" / "sector_stocks" / f"{sname}.csv"
    hedged_ret_log = compute_hedged_returns(
        ret_full_log, sector_csv, sname,
        market_ticker=cfg.market_ticker,
        window=60, min_periods=30, sub_sector_column=None,
        lag_betas=True, leave_one_out=True,
        freeze_betas_at=None,   # daily updates — cleanest per-name hedge for sweep
    )
    # Trim to the test window and align to prediction grid
    common_dates   = pred.index
    common_tickers = pred.columns
    hedged_ret_log = hedged_ret_log.reindex(index=common_dates, columns=common_tickers)

    # ── 3. Build weights (signal identical across all horizons) ──────────────
    weights = _build_weights(cfg, pred, z_score, mask, sigma, beta, beta_sector)
    print(f"   Weights built: {weights.shape} ({(weights != 0).any(axis=1).sum()} active dates)")

    # Market proxy (simple) for metrics
    market_simple = log_to_simple(market_log) if market_log is not None else None

    # ── 4. Sweep ─────────────────────────────────────────────────────────────
    hdr_overlay = "  Overlay (Phase 2.2)" if args.with_overlay else ""
    print(f"\n{'─'*75}")
    print(f"  Hold  │  Return space                        │  Hedged space (causal){hdr_overlay}")
    print(f"{'─'*75}")

    sweep_records = []

    for h in sorted(args.horizons):
        res_ret = _run_one(weights, asset_ret_log, market_log, cfg, h)
        res_hed = _run_one(weights, hedged_ret_log, market_log, cfg, h)

        res_ovl_summary = None
        if args.with_overlay and beta is not None and beta_sector is not None:
            from phase6.portfolio_overlay import run_overlay
            w_held_h = apply_rebalance_schedule(weights, h)
            res_ovl_summary = run_overlay(
                res_ret,
                w_held_h,
                asset_ret_simple,
                beta_mkt=beta,
                beta_peer=beta_sector,
                market_ticker=cfg.market_ticker,
                rebalance_horizon=h,
                annualization_factor=cfg.annualization_factor,
            )

        print(_fmt_row(h, res_ret, res_hed, res_ovl_summary))

        sweep_records.append({
            "horizon": h,
            "sharpe_return":  res_ret.summary.get("sharpe", float("nan")),
            "sharpe_hedged":  res_hed.summary.get("sharpe", float("nan")),
            "sharpe_overlay": res_ovl_summary.get("sharpe", float("nan")) if res_ovl_summary else float("nan"),
            "sortino_return": res_ret.summary.get("sortino", float("nan")),
            "sortino_hedged": res_hed.summary.get("sortino", float("nan")),
            "mdd_return":     res_ret.summary.get("max_drawdown", float("nan")),
            "mdd_hedged":     res_hed.summary.get("max_drawdown", float("nan")),
            "n_active":       res_ret.summary.get("n_active_days", 0),
        })

    print(f"{'─'*75}")

    # ── 5. Phase 2.4 decision gate ───────────────────────────────────────────
    _decision_gate(sweep_records)

    # ── 6. Save results ──────────────────────────────────────────────────────
    out_dir = cfg.results_full_dir
    df = pd.DataFrame(sweep_records)
    out_path = out_dir / "hold_sweep.csv"
    df.to_csv(out_path, index=False)
    print(f"\nSweep table saved → {out_path}")


if __name__ == "__main__":
    main()
