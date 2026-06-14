"""
Phase 6: 2026 YTD Live Backtest
================================
Tests the full strategy on the window 2026-01-01 -> 2026-06-09 (today).

Rolling-tranche semantics: the live portfolio at any date T is the equal-weight
average of the most-recent 40 daily signals. Any tranche that was opened fewer
than 40 days before the terminal date (2026-06-09) simply contributes its
partial-hold return up to that date — the final equity-curve value IS the
forced mark-to-market close. No special liquidation logic is needed.

Supports all four trained sectors individually or in combination.
Results are reported per-sector and as an equal-weight combined portfolio.

Usage
-----
    # All four sectors:
    python -m src.phase6.main_backtest_2026 --sectors all

    # Subset:
    python -m src.phase6.main_backtest_2026 --sectors semiconductors grid

    # With confidence gate (top-75 %% of days by conviction):
    python -m src.phase6.main_backtest_2026 --sectors all --confidence-threshold 0.25

    # Diagnostic: idealized factor-hedged P&L:
    python -m src.phase6.main_backtest_2026 --sectors grid --pnl-space residual

    # Save CSVs:
    python -m src.phase6.main_backtest_2026 --sectors all --out-dir data/output/backtest_2026
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from phase6.config import BacktestConfig
from phase6.signal_generator import build_alpha, apply_confidence_gate
from phase6.portfolio import (
    apply_overlapping_tranches,
    beta_neutralize,
    compute_rolling_beta,
    kelly_long_short,
    top_k_long_short,
)
from phase6.engine import run_backtest
from phase6.baseline import run_naive_baseline
from phase6 import metrics as M

# ── Constants ──────────────────────────────────────────────────────────────────

LIVE_START = "2026-01-01"
LIVE_END   = "2026-06-09"   # today — all open tranches liquidated at mark-to-market

ALL_SECTORS = ["semiconductors", "grid", "regional_banks", "defense"]

SECTOR_PARQUET = {
    s: f"data/output/Processed_Features_{s}.parquet"
    for s in ALL_SECTORS
}

# Per-sector predictions cache (separate files so sectors don't overwrite each other).
SECTOR_PREDICTIONS = {
    s: f"data/output/Predictions_{s}_2026.parquet"
    for s in ALL_SECTORS
}


# ── Helpers ────────────────────────────────────────────────────────────────────

def _wide(data: pd.DataFrame, col: str) -> pd.DataFrame:
    return data[col].unstack("Ticker")


def _build_cfg(sector: str, args) -> BacktestConfig:
    """Construct a BacktestConfig tuned for the 2026 live window."""
    cfg = BacktestConfig()
    cfg.data_path         = SECTOR_PARQUET[sector]
    cfg.predictions_path  = SECTOR_PREDICTIONS[sector]
    cfg.test_start        = LIVE_START
    cfg.test_end          = LIVE_END
    cfg.signal_horizon    = "day5"   # far head = 5d cumulative residual
    cfg.rebalance_horizon = 40
    cfg.sizing            = "kelly"
    cfg.beta_neutral      = True
    cfg.event_gating      = False    # confirmed off: TRAINING_PAINPOINTS 2026-06-07
    cfg.demean_alpha      = False

    # CLI overrides
    if args.pnl_space:
        cfg.pnl_space = args.pnl_space
    if args.confidence_threshold is not None:
        cfg.confidence_threshold = float(args.confidence_threshold)
        cfg.confidence_metric    = args.confidence_metric or "pred_spread"
    if args.cost_bps is not None:
        cfg.transaction_cost_bps = float(args.cost_bps)
    if args.no_beta_neutral:
        cfg.beta_neutral = False
    if args.sizing:
        cfg.sizing = args.sizing
    return cfg


def _load_predictions(cfg: BacktestConfig, force_infer: bool) -> pd.DataFrame:
    if not force_infer and cfg.predictions_full_path.exists():
        print(f"    cached predictions: {cfg.predictions_full_path.name}")
        return pd.read_parquet(cfg.predictions_full_path)
    if not cfg.checkpoint_full_path.exists():
        raise FileNotFoundError(
            f"No predictions cache at {cfg.predictions_full_path} "
            f"and no checkpoint at {cfg.checkpoint_full_path}. "
            "Train a model (Phase 5) or run with --infer."
        )
    print(f"    running inference from: {cfg.checkpoint_full_path.name}")
    from phase6.inference import run_inference
    return run_inference(cfg)


def _prepare_panels(cfg: BacktestConfig, preds: pd.DataFrame):
    """Build aligned wide matrices for the test window."""
    data  = pd.read_parquet(cfg.data_full_path)
    dates = data.index.get_level_values("Date")

    # Trailing beta uses FULL history so early test dates have a populated window.
    ret_full = _wide(data, "Return")
    beta_full = beta_sector_full = None
    if cfg.market_ticker in ret_full.columns:
        beta_full = compute_rolling_beta(
            ret_full, ret_full[cfg.market_ticker],
            lookback=cfg.beta_lookback, min_periods=cfg.beta_min_periods,
        )
        ret_no_mkt       = ret_full.drop(columns=[cfg.market_ticker], errors="ignore")
        sector_ret_full  = ret_no_mkt.mean(axis=1)
        beta_sector_full = compute_rolling_beta(
            ret_no_mkt, sector_ret_full,
            lookback=cfg.beta_lookback, min_periods=cfg.beta_min_periods,
        )

    # Slice to test window.
    data = data[
        (dates >= pd.Timestamp(cfg.test_start)) &
        (dates <= pd.Timestamp(cfg.test_end))
    ]

    z_score = _wide(data, cfg.shock_signal_col)
    mask    = _wide(data, "Mask")

    pred_col = f"pred_{cfg.signal_horizon}"
    pred = preds[pred_col].unstack("Ticker")
    common_dates   = pred.index.intersection(z_score.index)
    common_tickers = pred.columns.intersection(z_score.columns)

    pnl = getattr(cfg, "pnl_space", "return")
    if pnl == "residual":
        asset_ret = _wide(data, "Residual")
    elif pnl == "hedged":
        from phase6.factor_hedge import compute_hedged_returns, sector_name_from_path
        sname      = sector_name_from_path(cfg.data_path)
        sector_csv = cfg.PROJECT_ROOT / "data" / "input" / "sector_stocks" / f"{sname}.csv"
        rebalance_dates = (
            common_dates[::cfg.rebalance_horizon]
            if getattr(cfg, "hedge_freeze_betas", True) else None
        )
        asset_ret = compute_hedged_returns(
            ret_full, sector_csv, sname, market_ticker=cfg.market_ticker,
            window=60, min_periods=30, sub_sector_column=None,
            leave_one_out=getattr(cfg, "hedge_leave_one_out", True),
            freeze_betas_at=rebalance_dates,
        )
    else:
        asset_ret = _wide(data, "Return")

    sigma = _wide(data, "Residual_Sigma")

    sel       = (common_dates, common_tickers)
    pred      = pred.loc[sel[0], sel[1]]
    z_score   = z_score.loc[sel[0], sel[1]]
    mask      = mask.loc[sel[0], sel[1]]
    asset_ret = asset_ret.loc[sel[0], sel[1]]
    sigma     = sigma.loc[sel[0], sel[1]]
    beta      = beta_full.loc[sel[0], sel[1]] if beta_full is not None else None
    beta_sector = (
        beta_sector_full.loc[sel[0]].reindex(columns=sel[1])
        if beta_sector_full is not None else None
    )

    market = None
    if cfg.market_ticker in asset_ret.columns:
        market = asset_ret[cfg.market_ticker]

    excluded = [t for t in cfg.exclude_tickers if t in mask.columns]
    if excluded:
        mask          = mask.copy()
        mask[excluded] = 0

    return pred, z_score, mask, asset_ret, market, sigma, beta, beta_sector


def _run_sector(sector: str, args):
    """Run the full strategy pipeline for one sector. Returns (model_res, base_res, market)."""
    cfg   = _build_cfg(sector, args)
    preds = _load_predictions(cfg, force_infer=args.infer)
    pred, z_score, mask, asset_ret, market, sigma, beta, beta_sector = _prepare_panels(cfg, preds)

    # Check data coverage.
    if z_score.empty:
        raise ValueError(f"No data in window [{LIVE_START}, {LIVE_END}] for {sector}.")
    actual_end = z_score.index[-1].strftime("%Y-%m-%d")
    if actual_end < LIVE_END:
        print(f"    [WARN] data ends {actual_end} (parquet not updated to {LIVE_END})")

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

    weights   = apply_overlapping_tranches(weights, cfg.rebalance_horizon)
    model_res = run_backtest(
        weights, asset_ret,
        market_log_returns=market,
        transaction_cost_bps=cfg.transaction_cost_bps,
        annualization_factor=cfg.annualization_factor,
    )
    base_res = run_naive_baseline(z_score, mask, asset_ret, market, cfg)

    return model_res, base_res, market, actual_end


# ── Reporting ──────────────────────────────────────────────────────────────────

_SEP  = "=" * 80
_DASH = "-" * 60


def _sector_block(sector: str, model_res, base_res, actual_end: str, cfg_gate: float) -> str:
    s = model_res.summary
    b = base_res.summary

    ok_alpha = s.get("sharpe", 0) > 1.5 and s.get("annual_return", 0) > 0
    ok_beta  = abs(s.get("beta", 1.0)) <= 0.20
    ok_beat  = s.get("sharpe", 0) > b.get("sharpe", 0)

    active_days = int((model_res.daily_returns != 0).sum())
    total_days  = len(model_res.daily_returns)
    cum_ret     = float((1 + model_res.daily_returns).prod() - 1)

    lines = [
        f"\n  [{sector.upper()}]  (data through {actual_end})",
        "  " + _DASH,
        f"  {'MODEL':22s}  "
        f"Sharpe={s.get('sharpe', float('nan')):+.2f}  "
        f"Ann.Ret={s.get('annual_return', float('nan')):+.1%}  "
        f"Cum.Ret={cum_ret:+.1%}  "
        f"MaxDD={abs(s.get('max_drawdown', float('nan'))):.1%}  "
        f"Beta={s.get('beta', float('nan')):+.3f}",
        f"  {'NAIVE BASELINE':22s}  "
        f"Sharpe={b.get('sharpe', float('nan')):+.2f}  "
        f"Ann.Ret={b.get('annual_return', float('nan')):+.1%}  "
        f"Cum.Ret={float((1+base_res.daily_returns).prod()-1):+.1%}  "
        f"MaxDD={abs(b.get('max_drawdown', float('nan'))):.1%}  "
        f"Beta={b.get('beta', float('nan')):+.3f}",
        f"    Sortino={s.get('sortino', float('nan')):.2f}  "
        f"Calmar={s.get('calmar', float('nan')):.2f}  "
        f"HitRate={s.get('hit_rate', float('nan')):.1%}  "
        f"Turnover(avg)={s.get('avg_turnover', float('nan')):.4f}  "
        f"Active={active_days}/{total_days}d"
        + (f"  ConfGate={cfg_gate:.0%}" if cfg_gate > 0 else ""),
        f"    [{'PASS' if ok_alpha else 'FAIL'}] Profitability  "
        f"[{'PASS' if ok_beta else 'FAIL'}] Market-Neutral (|β|≤0.20)  "
        f"[{'PASS' if ok_beat else 'FAIL'}] Beats Naive Baseline",
    ]
    return "\n".join(lines)


def _print_report(sector_results: dict, combined_daily: pd.Series,
                  combined_mkt: pd.Series, args):
    gate = args.confidence_threshold or 0.0
    pnl  = getattr(args, "pnl_space", None) or "return"

    print("\n" + _SEP)
    print("PHASE 6  —  2026 YTD LIVE BACKTEST")
    print(f"  Window   : {LIVE_START}  ->  {LIVE_END}  (forced mark-to-market close)")
    print(f"  Sectors  : {', '.join(sector_results.keys())}")
    print(f"  P&L space: {pnl}  |  Conf.Gate: {gate:.0%}  |  Sizing: {getattr(args,'sizing',None) or 'kelly'}")
    print(f"  Note     : tranches <40d on {LIVE_END} are liquidated at last available price")
    print(_SEP)

    for sector, (model_res, base_res, actual_end) in sector_results.items():
        print(_sector_block(sector, model_res, base_res, actual_end, gate))

    # Combined portfolio (equal-weight daily returns across sectors).
    if len(sector_results) > 1:
        mkt_aligned = combined_mkt.reindex(combined_daily.index).fillna(0.0)
        combined_summary = M.summarize(
            combined_daily,
            market_returns=mkt_aligned if mkt_aligned.abs().sum() > 0 else None,
            turnover=pd.Series(0.0, index=combined_daily.index),
            periods=252,
        )
        cum_ret_comb = float((1 + combined_daily).prod() - 1)
        active_comb  = int((combined_daily != 0).sum())

        print(f"\n  {'[COMBINED]':22s}  (equal-weight, {len(sector_results)} sectors)")
        print("  " + _DASH)
        print(
            f"  Sharpe={combined_summary.get('sharpe', float('nan')):+.2f}  "
            f"Ann.Ret={combined_summary.get('annual_return', float('nan')):+.1%}  "
            f"Cum.Ret={cum_ret_comb:+.1%}  "
            f"MaxDD={abs(combined_summary.get('max_drawdown', float('nan'))):.1%}  "
            f"Beta={combined_summary.get('beta', float('nan')):+.3f}  "
            f"Active={active_comb}d"
        )

    # Deflated Sharpe Ratio (selection-bias corrected).
    print("\n" + "-" * 60)
    print("  STATISTICAL SIGNIFICANCE (selection-bias corrected)")
    print("-" * 60)
    try:
        from research.deflated_sharpe import deflated_sharpe_ratio
        target = combined_daily if len(sector_results) > 1 else list(sector_results.values())[0][0].daily_returns
        if not target.empty:
            dsr = deflated_sharpe_ratio(target.values, n_trials=12)
            print(f"  DSR (12 trials)  : {dsr.dsr:.3f}   (bar > 0.95 = 'probably real')")
            print(f"  PSR(0)           : {dsr.psr:.3f}   (P[true Sharpe > 0])")
            print(f"  return skew={dsr.skew:+.2f}  kurtosis={dsr.kurtosis:.1f}")
    except Exception as e:
        print(f"  [DSR unavailable: {e}]")

    print(_SEP + "\n")


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Phase 6: 2026 YTD live backtest — one or more sectors.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument(
        "--sectors", nargs="+", metavar="SECTOR", default=["all"],
        help=(
            "Sectors to run. 'all' = all four. "
            f"Valid names: {', '.join(ALL_SECTORS)}"
        ),
    )
    ap.add_argument(
        "--infer", action="store_true",
        help="Force fresh model inference (ignores any cached predictions parquet).",
    )
    ap.add_argument(
        "--pnl-space", choices=["return", "residual", "hedged"], default=None,
        help=(
            "'return' (default) = total log returns (factor exposure unhedged). "
            "'residual' = idealized perfect hedge (diagnostic). "
            "'hedged' = causal factor-neutral (real tradeable hedge)."
        ),
    )
    ap.add_argument(
        "--confidence-threshold", type=float, default=None, metavar="P",
        help="Confidence gate percentile [0,1). 0=disabled. 0.25=top-75%% of days.",
    )
    ap.add_argument(
        "--confidence-metric",
        choices=["pred_spread", "dispersion", "both"], default=None,
        help="Conviction metric for the confidence gate (default: pred_spread).",
    )
    ap.add_argument(
        "--sizing", choices=["kelly", "topk"], default=None,
        help="Position sizing (default: kelly).",
    )
    ap.add_argument(
        "--no-beta-neutral", action="store_true",
        help="Disable post-Kelly beta neutralisation.",
    )
    ap.add_argument(
        "--cost-bps", type=float, default=None, metavar="BPS",
        help="One-way transaction cost in bps (default: 5).",
    )
    ap.add_argument(
        "--out-dir", type=str, default=None, metavar="DIR",
        help="Write per-sector and combined CSV artefacts to this directory.",
    )
    args = ap.parse_args()

    # Resolve sector list.
    if "all" in args.sectors:
        sectors = ALL_SECTORS
    else:
        sectors = [s for s in args.sectors if s in ALL_SECTORS]
        unknown = [s for s in args.sectors if s not in ALL_SECTORS]
        if unknown:
            print(f"[WARN] Unknown sector(s) ignored: {unknown}")

    if not sectors:
        print("[ERROR] No valid sectors. "
              f"Choose from: {ALL_SECTORS} or use 'all'.")
        sys.exit(1)

    print(f"\n  2026 YTD backtest | sectors: {sectors}")
    print(f"  Window : {LIVE_START}  ->  {LIVE_END}")
    print(f"  Tranches not yet at 40-day hold are liquidated at {LIVE_END} (mark-to-market)\n")

    sector_results: dict = {}     # sector -> (model_res, base_res, actual_end)
    daily_by_sector: dict = {}    # sector -> daily returns Series
    mkt_proxy: pd.Series | None = None

    for sector in sectors:
        print(f"  [{sector}]")
        try:
            model_res, base_res, market, actual_end = _run_sector(sector, args)
            sector_results[sector] = (model_res, base_res, actual_end)
            daily_by_sector[sector] = model_res.daily_returns
            if mkt_proxy is None and market is not None:
                mkt_proxy = market
            print(f"    done — {len(model_res.daily_returns)} days, "
                  f"Sharpe={model_res.summary.get('sharpe', float('nan')):+.2f}")
        except FileNotFoundError as exc:
            print(f"    SKIPPED — {exc}")
        except ValueError as exc:
            print(f"    SKIPPED — {exc}")
        except Exception as exc:
            print(f"    ERROR — {exc}")
            import traceback
            traceback.print_exc()

    if not sector_results:
        print("\n[ERROR] No sectors completed successfully.")
        sys.exit(1)

    # Equal-weight combined daily returns.
    combined_frame = pd.DataFrame(daily_by_sector).fillna(0.0)
    combined_daily = combined_frame.mean(axis=1)
    combined_mkt   = (mkt_proxy.reindex(combined_daily.index).fillna(0.0)
                      if mkt_proxy is not None
                      else pd.Series(0.0, index=combined_daily.index))

    _print_report(sector_results, combined_daily, combined_mkt, args)

    # Optional CSV artefacts.
    if args.out_dir:
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for sector, (model_res, base_res, _) in sector_results.items():
            model_res.daily_returns.to_csv(
                out / f"{sector}_model_daily_2026.csv", header=["return"])
            model_res.equity_curve.to_csv(
                out / f"{sector}_model_equity_2026.csv", header=["equity"])
            base_res.daily_returns.to_csv(
                out / f"{sector}_baseline_daily_2026.csv", header=["return"])
            pd.DataFrame(
                [{"strategy": "model", **model_res.summary},
                 {"strategy": "baseline", **base_res.summary}]
            ).to_csv(out / f"{sector}_summary_2026.csv", index=False)
        combined_daily.to_csv(out / "combined_daily_2026.csv", header=["return"])
        (1 + combined_daily).cumprod().to_csv(out / "combined_equity_2026.csv", header=["equity"])
        print(f"  Artefacts written to {out}/")


if __name__ == "__main__":
    main()
