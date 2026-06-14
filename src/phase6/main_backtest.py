"""
Phase 6: Backtest Orchestrator

Wires inference → signals → portfolio → engine and reports the model strategy
against the naive mean-reversion baseline and HW1's success criteria.

Usage (from project root):
    python -m src.phase6.main_backtest                 # auto: predictions or checkpoint
    python -m src.phase6.main_backtest --infer         # force model inference
    python -m src.phase6.main_backtest --predictions PATH.parquet
"""

import argparse
import sys
from collections import namedtuple
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from phase6.config import BacktestConfig
from phase6.signal_generator import build_alpha, apply_confidence_gate
from phase6.portfolio import (top_k_long_short, kelly_long_short,
                              compute_rolling_beta, beta_neutralize,
                              apply_overlapping_tranches)
from phase6.engine import run_backtest
from phase6.baseline import run_naive_baseline
from phase6.metrics import MIN_SHARPE_SAMPLE


def _wide(data: pd.DataFrame, col: str) -> pd.DataFrame:
    """Long (Date, Ticker) → wide (Date × Ticker)."""
    return data[col].unstack("Ticker")


# Named container so adding a panel can never silently break positional unpacking
# again (hold_sweep.py was left unpacking 8 of 10 fields by an earlier extension).
Panels = namedtuple("Panels", [
    "pred", "z_score", "mask", "asset_ret", "market", "sigma",
    "beta", "beta_sector", "ret_full", "market_full", "sector_ret_full",
])


def load_predictions(cfg: BacktestConfig, force_infer: bool) -> pd.DataFrame:
    """Obtain per-date predictions, either precomputed or via model inference."""
    if not force_infer and cfg.predictions_full_path.exists():
        print(f"-> Loading precomputed predictions: {cfg.predictions_full_path}")
        return pd.read_parquet(cfg.predictions_full_path)

    if not cfg.checkpoint_full_path.exists():
        raise FileNotFoundError(
            f"No predictions at {cfg.predictions_full_path} and no checkpoint at "
            f"{cfg.checkpoint_full_path}. Train a model (Phase 5) or supply --predictions."
        )
    print(f"-> Running model inference from checkpoint: {cfg.checkpoint_full_path}")
    from phase6.inference import run_inference
    return run_inference(cfg)


def prepare_panels(cfg: BacktestConfig, preds: pd.DataFrame) -> Panels:
    """Build aligned wide matrices for signals, returns, mask and market proxy."""
    data = pd.read_parquet(cfg.data_full_path)
    dates = data.index.get_level_values("Date")

    # Trailing β is computed on the FULL return history (before the test slice) so
    # early test dates still get a populated look-back window — no look-ahead, as
    # the window ends at the decision date.
    ret_full = _wide(data, "Return")
    beta_full = None
    beta_sector_full = None
    sector_ret_full = None
    if cfg.market_ticker in ret_full.columns:
        beta_full = compute_rolling_beta(
            ret_full, ret_full[cfg.market_ticker],
            lookback=cfg.beta_lookback, min_periods=cfg.beta_min_periods,
        )
        # Sector beta (Approach B): equal-weight universe return as sector proxy.
        # sector_ret_full is also the Kalman hedge's observation series (Step 3),
        # so it is returned in the Panels bundle alongside the OLS betas.
        ret_no_mkt = ret_full.drop(columns=[cfg.market_ticker], errors="ignore")
        sector_ret_full = ret_no_mkt.mean(axis=1)
        beta_sector_full = compute_rolling_beta(
            ret_no_mkt, sector_ret_full,
            lookback=cfg.beta_lookback, min_periods=cfg.beta_min_periods,
        )

    data = data[(dates >= pd.Timestamp(cfg.test_start)) & (dates <= pd.Timestamp(cfg.test_end))]

    # Shock detection lives in residual space (peer/market-removed dislocation).
    z_score = _wide(data, cfg.shock_signal_col)
    mask = _wide(data, "Mask")

    # Compute alignment grid before asset_ret so rebalance dates are available
    # to the hedged returns path (needed for freeze_betas_at).
    pred_col = f"pred_{cfg.signal_horizon}"
    pred = preds[pred_col].unstack("Ticker")
    common_dates = pred.index.intersection(z_score.index)
    common_tickers = pred.columns.intersection(z_score.columns)

    # P&L accrual space:
    #   "return"   = total log returns (factor exposure UNHEDGED) — deployed default
    #   "residual" = factor-model residual (idealized perfect, costless hedge) — diagnostic
    #   "hedged"   = causal reconstructed factor-neutral return (real, tradeable hedge)
    pnl = getattr(cfg, "pnl_space", "return")
    if pnl == "residual":
        asset_ret = _wide(data, "Residual")
    elif pnl == "hedged":
        from phase6.factor_hedge import compute_hedged_returns, sector_name_from_path
        sname = sector_name_from_path(cfg.data_path)
        sector_csv = cfg.PROJECT_ROOT / "data" / "input" / "sector_stocks" / f"{sname}.csv"
        # Rebalance dates for beta freeze: every rebalance_horizon-th date in the
        # aligned prediction index. Betas are held constant across each hold window.
        rebalance_dates = (
            common_dates[::cfg.rebalance_horizon]
            if getattr(cfg, "hedge_freeze_betas", True) else None
        )
        # Reconstruct on FULL history (ret_full) so trailing betas have a look-back,
        # then the common-date slice below trims to the test window.
        # The sector parquets were built with the UNIFORM sector factor (one peer
        # group), confirmed by reproducing the saved Residual at corr=1.000 — so the
        # hedge must use the same uniform grouping (sub_sector_column=None).
        asset_ret = compute_hedged_returns(
            ret_full, sector_csv, sname, market_ticker=cfg.market_ticker,
            window=60, min_periods=30, sub_sector_column=None,
            leave_one_out=getattr(cfg, "hedge_leave_one_out", True),
            freeze_betas_at=rebalance_dates,
        )
    else:
        asset_ret = _wide(data, "Return")
    # Idiosyncratic vol σ_i — drives the inverse-variance tilt in Kelly sizing.
    sigma = _wide(data, "Residual_Sigma")

    # Align everything to the prediction date/ticker grid.
    sel = (common_dates, common_tickers)
    pred = pred.loc[sel[0], sel[1]]
    z_score = z_score.loc[sel[0], sel[1]]
    mask = mask.loc[sel[0], sel[1]]
    asset_ret = asset_ret.loc[sel[0], sel[1]]
    sigma = sigma.loc[sel[0], sel[1]]
    beta = beta_full.loc[sel[0], sel[1]] if beta_full is not None else None
    beta_sector = (
        beta_sector_full.loc[sel[0]].reindex(columns=sel[1])
        if beta_sector_full is not None else None
    )

    # Market proxy for the Beta benchmark — taken BEFORE excluding it from trading.
    market = None
    if cfg.market_ticker in asset_ret.columns:
        market = asset_ret[cfg.market_ticker]

    # Full-history RAW returns for the Kalman hedge (Step 3): the filter must warm up
    # on pre-test history, exactly like compute_rolling_beta — so pass ret_full, not the
    # test-sliced/pnl-space asset_ret.
    market_full = ret_full[cfg.market_ticker] if cfg.market_ticker in ret_full.columns else None

    # Exclude the market proxy (and any other configured tickers) from the
    # tradeable book: its residual ≈ 0, so it carries no genuine signal.
    excluded = [t for t in cfg.exclude_tickers if t in mask.columns]
    if excluded:
        mask = mask.copy()
        mask[excluded] = 0

    return Panels(pred, z_score, mask, asset_ret, market, sigma, beta, beta_sector,
                  ret_full, market_full, sector_ret_full)


def run_model_strategy(cfg, pred, z_score, mask, asset_ret, market, sigma, beta,
                       beta_sector=None, asset_returns_full=None, market_returns_full=None,
                       sector_returns_full=None, neutralize_diag=None):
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
    else:
        weights = top_k_long_short(
            alpha, top_k=cfg.top_k,
            gross_exposure=cfg.gross_exposure,
            dollar_neutral=cfg.dollar_neutral,
        )
    # Weight neutralisation — BOTH sizers (A4: the un-neutralised topk book carried a
    # persistent net-negative peer-beta bleeding −17.7%/yr). cfg.neutralize picks the
    # design matrix; legacy configs without the field reproduce the old behavior
    # (kelly+beta_neutral → "sector", topk → "off").
    mode = getattr(cfg, "neutralize", None)
    if mode is None:
        mode = "sector" if (cfg.sizing == "kelly" and cfg.beta_neutral) else "off"
    if mode != "off":
        use_kalman = getattr(cfg, "use_kalman_hedge", False)
        # Kalman (Step 3, audit C3): each design column gets the filter fed with ITS
        # proxy series — sector beta from the peer mean, market beta from SPY.
        weights = beta_neutralize(
            weights, beta,
            beta_sector=beta_sector,
            gross_exposure=cfg.gross_exposure,
            mode=mode,
            use_kalman=use_kalman,
            market_returns=market_returns_full if use_kalman else None,
            asset_returns=asset_returns_full if use_kalman else None,
            sector_returns=sector_returns_full if use_kalman else None,
            diag_out=neutralize_diag,
        )
    weights = apply_overlapping_tranches(weights, cfg.rebalance_horizon)
    return run_backtest(
        weights, asset_ret, market_log_returns=market,
        transaction_cost_bps=cfg.transaction_cost_bps,
        annualization_factor=cfg.annualization_factor,
    )


def _fmt(summary: dict) -> str:
    keys = ["annual_return", "annual_vol", "sharpe", "sortino", "max_drawdown",
            "calmar", "beta", "annual_alpha", "hit_rate", "avg_turnover",
            "n_active_days"]
    return "\n".join(
        f"  {k:>14}: {summary[k]:,.4f}" if isinstance(summary.get(k), float)
        else f"  {k:>14}: {summary.get(k)}"
        for k in keys if k in summary
    )


def report(cfg, model_res, base_res):
    pnl = getattr(cfg, "pnl_space", "return")
    residual_diag = (pnl == "residual")
    s = model_res.summary
    n_active = s.get("n_active_days", 0)
    reliable = s.get("sharpe_reliable", n_active >= MIN_SHARPE_SAMPLE)

    print("\n" + "=" * 60)
    print("PHASE 6 - EVENT-DRIVEN STATARB BACKTEST")
    print("=" * 60)
    if residual_diag:
        print("  !! pnl-space = residual  ->  [DIAGNOSTIC - NOT TRADEABLE] !!")
        print("     Residual-space P&L is circular: the model is trained to predict the")
        print("     'Residual' column it is then scored on, and Beta=0 holds by construction.")
        print("     This restates IC, not strategy performance. Use --pnl-space return/hedged.")
    if cfg.sizing == "kelly":
        sizing_desc = "kelly  w ~ resid/sigma^2  (cap %.2f)" % cfg.max_weight
    else:
        sizing_desc = "topk  (k=%d)" % cfg.top_k
    neut = getattr(cfg, "neutralize", None)
    if neut is None:
        neut = "sector" if (cfg.sizing == "kelly" and cfg.beta_neutral) else "off"
    if neut != "off":
        sizing_desc += f"  +neutralize[{neut}]"
    print(f"  sizing: {sizing_desc} | horizon: {cfg.signal_horizon} | pnl-space: {pnl}"
          f"{'  [DIAGNOSTIC]' if residual_diag else ''}")
    if not reliable:
        print(f"  !! n_active_days={n_active} < {MIN_SHARPE_SAMPLE}: annualised Sharpe is")
        print(f"     statistically UNRELIABLE (treat as noise; trust the deflated-Sharpe CI).")
    print(f"\n[Model Strategy]\n{_fmt(model_res.summary)}")
    print(f"\n[Naive Mean-Reversion Baseline]\n{_fmt(base_res.summary)}")

    # Deflated Sharpe: is the model Sharpe real after correcting for selection bias
    # (many configs tried) and fat tails? DSR > 0.95 is the "probably real" bar.
    from research.deflated_sharpe import deflated_sharpe_ratio
    dsr = deflated_sharpe_ratio(model_res.daily_returns.values, n_trials=cfg.dsr_n_trials)
    print("\n" + "-" * 60)
    print("STATISTICAL SIGNIFICANCE (selection-bias corrected)")
    print("-" * 60)
    print(f"  PSR(0):          {dsr.psr:.3f}   (P[true Sharpe > 0], ignores trials)")
    print(f"  Deflated Sharpe: {dsr.dsr:.3f}   (after {cfg.dsr_n_trials} trials; bar > 0.95)")
    print(f"  return skew={dsr.skew:+.2f}  kurtosis={dsr.kurtosis:.1f}  "
          f"(fat tails inflate raw Sharpe)")
    if not reliable:
        print(f"  NOTE: with {n_active} active days these estimates are themselves unreliable.")

    print("\n" + "-" * 60)
    print("HW1 BUSINESS SUCCESS CRITERIA")
    print("-" * 60)
    if residual_diag:
        print("  [N/A] Residual-space P&L is a diagnostic, not tradeable performance.")
        print("        Re-run with --pnl-space return (or hedged) to evaluate criteria.")
    elif not reliable:
        print(f"  [N/A] Only {n_active} active days (< {MIN_SHARPE_SAMPLE}); Sharpe-based")
        print(f"        criteria not evaluated on a statistically meaningful sample.")
    else:
        ok_alpha = s["sharpe"] > cfg.target_sharpe and s["annual_return"] > 0
        ok_beta = abs(s.get("beta", 1.0)) <= cfg.max_abs_beta
        ok_beat = s["sharpe"] > base_res.summary["sharpe"]
        print(f"  [{'PASS' if ok_alpha else 'FAIL'}] Profitability   Sharpe {s['sharpe']:.2f} > {cfg.target_sharpe} and return > 0")
        print(f"  [{'PASS' if ok_beta else 'FAIL'}] Market neutral   |Beta| {abs(s.get('beta', 0)):.2f} <= {cfg.max_abs_beta}")
        print(f"  [{'PASS' if ok_beat else 'FAIL'}] Beats baseline   Sharpe {s['sharpe']:.2f} > {base_res.summary['sharpe']:.2f}")
    print("=" * 60)


def main():
    ap = argparse.ArgumentParser(description="Phase 6 event-driven StatArb backtest")
    ap.add_argument("--infer", action="store_true", help="force model inference")
    ap.add_argument("--data", type=str, default=None,
                    help="override data parquet (e.g. data/output/Processed_Features_regional_banks.parquet). "
                         "Required for the multi-sector model: pick ONE sector to trade; its universe must "
                         "be <= the model's n_max.")
    ap.add_argument("--predictions", type=str, default=None, help="path to predictions parquet")
    # AUDIT H2: default=None so the config's signal_horizon ("day5") is authoritative;
    # a truthy argparse default ("day40") silently overrode it on every run.
    ap.add_argument("--horizon", choices=["day1", "day5", "day40"], default=None,
                    help="override cfg.signal_horizon (default: use config = day5)")
    ap.add_argument("--sizing", choices=["kelly", "topk"], default=None,
                    help="position sizing scheme (overrides config)")
    ap.add_argument("--neutralize", choices=["off", "market", "sector", "dual"],
                    default=None,
                    help="weight-projection design (overrides config, default dual): "
                         "off | market [1,b_mkt] | sector [1,b_peer] | dual [1,b_mkt,b_peer]")
    ap.add_argument("--no-beta-neutral", action="store_true",
                    help="disable all weight neutralisation (legacy alias for --neutralize off)")
    ap.add_argument("--no-event-gating", action="store_true",
                    help="trade every day, not just post-shock days (for A/B)")
    ap.add_argument("--cost-bps", type=float, default=None,
                    help="override one-way transaction cost in bps (e.g. 0 to disable)")
    ap.add_argument("--pnl-space", choices=["return", "residual", "hedged"], default=None,
                    help="accrue P&L on total returns, factor-model residuals (ideal), or "
                         "the causal reconstructed factor-neutral hedge (real)")
    ap.add_argument("--confidence-threshold", type=float, default=None,
                    help="Confidence gate percentile [0,1). 0=disabled. "
                         "0.25=trade only top-75%% of days by conviction.")
    ap.add_argument("--confidence-metric",
                    choices=["pred_spread", "dispersion", "both"], default=None,
                    help="Metric for daily conviction gate (default: pred_spread).")
    ap.add_argument("--overlay", action="store_true",
                    help="Phase 2.2: post-process return-space P&L with a frozen-beta "
                         "portfolio-level factor overlay (requires --pnl-space return).")
    ap.add_argument("--allow-noncausal", action="store_true",
                    help="Downgrade the causal-build guard to a warning (diagnostic only).")
    ap.add_argument("--use-kalman-hedge", action="store_true",
                    help="IMPROVEMENT_PLAN Step 3: beta-neutralise with a Kalman-filtered "
                         "market beta (tracks regime breaks) instead of trailing 60d OLS.")
    ap.add_argument("--drift-in-score", action="store_true",
                    help="A7: rank on pred + horizon*trailing_drift (the tradeable-return "
                         "forecast) instead of the raw residual prediction.")
    ap.add_argument("--target-column", choices=["Hedged_Return", "Residual"], default=None,
                    help="training target the checkpoint predicts (rescale sigma parity). "
                         "Default Hedged_Return (Phase B); use Residual for a legacy model.")
    args = ap.parse_args()

    cfg = BacktestConfig()
    if args.data:
        cfg.data_path = args.data
    if args.predictions:
        cfg.predictions_path = args.predictions
    if args.horizon is not None:
        cfg.signal_horizon = args.horizon
    if args.sizing:
        cfg.sizing = args.sizing
    if args.neutralize is not None:
        cfg.neutralize = args.neutralize
    if args.no_beta_neutral:
        cfg.beta_neutral = False
        cfg.neutralize = "off"
    if args.no_event_gating:
        cfg.event_gating = False
    if args.cost_bps is not None:
        cfg.transaction_cost_bps = args.cost_bps
    if args.pnl_space:
        cfg.pnl_space = args.pnl_space
    if args.confidence_threshold is not None:
        cfg.confidence_threshold = args.confidence_threshold
    if args.confidence_metric is not None:
        cfg.confidence_metric = args.confidence_metric
    if args.allow_noncausal:
        cfg.allow_noncausal = True
    if args.use_kalman_hedge:
        cfg.use_kalman_hedge = True
    if args.drift_in_score:
        cfg.drift_in_score = True
    if args.target_column is not None:
        cfg.target_column = args.target_column

    # Audit A1: confirm the traded parquet's residual target is causal before anything
    # books P&L on it (covers both --infer and precomputed-prediction paths).
    from phase6.causal_guard import assert_causal
    assert_causal(cfg.data_full_path, allow_unconfirmed=getattr(cfg, "allow_noncausal", False))

    preds = load_predictions(cfg, force_infer=args.infer)
    (pred, z_score, mask, asset_ret, market, sigma, beta, beta_sector,
     ret_full, market_full, sector_ret_full) = prepare_panels(cfg, preds)

    # A7 drift re-inclusion: the phase2 residual target subtracts the trailing
    # intercept, so the raw prediction prices reversion RELATIVE to drift while the
    # book pays the drift in any tradeable space (A5: the −16.8%/yr drag = Σw·drift
    # exactly). The drift is causal (rolling mean through t−1), so adding it back
    # converts the score into the mean forecast of the tradeable hedged return.
    if getattr(cfg, "drift_in_score", False):
        dw = getattr(cfg, "drift_weight", None)
        if dw is None:
            dw = cfg.forecast_horizon
        drift = (ret_full.rolling(cfg.drift_lookback, min_periods=20).mean().shift(1)
                 .reindex(index=pred.index, columns=pred.columns).fillna(0.0))
        pred = pred + dw * drift
        print(f"[A7] drift-in-score ON: score = pred + {dw:g}*"
              f"drift({cfg.drift_lookback}d trailing)")

    # Diagnostic: compare causal hedged returns against phase2 residuals.
    # Only runs when --pnl-space hedged. Prints per-name tracking correlation so
    # we can distinguish beta-drift (corr < 0.80) from signal-in-factor (corr > 0.90).
    if getattr(cfg, "pnl_space", "return") == "hedged":
        _data_diag = pd.read_parquet(cfg.data_full_path)
        _dates_diag = _data_diag.index.get_level_values("Date")
        _data_diag = _data_diag[
            (_dates_diag >= pd.Timestamp(cfg.test_start)) &
            (_dates_diag <= pd.Timestamp(cfg.test_end))
        ]
        _res_wide = _wide(_data_diag, "Residual")
        _common_d = asset_ret.index.intersection(_res_wide.index)
        _common_t = asset_ret.columns.intersection(_res_wide.columns)
        _corr = asset_ret.loc[_common_d, _common_t].corrwith(
            _res_wide.loc[_common_d, _common_t]
        )
        print(f"\n[DIAGNOSTIC] Hedged-vs-Residual tracking correlation:")
        print(f"  mean={_corr.mean():.3f}  min={_corr.min():.3f}  max={_corr.max():.3f}")
        print(f"  per-name: {_corr.round(3).to_dict()}")
        print("  (>0.90 = signal-in-factor; <0.80 = beta drift)")

        # P&L-leg decomposition (audit B1.1): localizes where the tradeable P&L leaks
        from phase6.pnl_decomposition import compute_pnl_legs, sharpe_by_leg
        _legs = compute_pnl_legs(asset_ret, market, market_ticker=cfg.market_ticker)
        _leg_sharpes = sharpe_by_leg(_legs)
        print(f"\n[DIAGNOSTIC] P&L-Leg Decomposition (hedged space):")
        print(f"  Alpha Sharpe:    {_leg_sharpes['alpha_sharpe']:>7.3f}  (model signal)")
        print(f"  Market-leg Sharpe: {_leg_sharpes['market_sharpe']:>7.3f}  (unhedged SPY)")
        print(f"  Peer-leg Sharpe: {_leg_sharpes['peer_sharpe']:>7.3f}  (unhedged EW peer)")
        print(f"  (High alpha but low market/peer => hedge is working)")
        print(f"   (Low alpha => signal weak or regime-dependent)")

    neutralize_diag = {}
    model_res = run_model_strategy(cfg, pred, z_score, mask, asset_ret, market, sigma, beta,
                                   beta_sector=beta_sector,
                                   asset_returns_full=ret_full, market_returns_full=market_full,
                                   sector_returns_full=sector_ret_full,
                                   neutralize_diag=neutralize_diag)

    # Phase 2.2 overlay diagnostic (--overlay, return-space only)
    if args.overlay:
        pnl = getattr(cfg, "pnl_space", "return")
        if pnl != "return":
            print(f"\n  [--overlay ignored: requires --pnl-space return, got {pnl}]")
        elif beta is None or beta_sector is None:
            print("\n  [--overlay skipped: beta or beta_sector unavailable]")
        else:
            from phase6.engine import log_to_simple as _l2s
            from phase6.portfolio_overlay import run_overlay
            # Re-extract the held weights from the engine result
            _w = model_res.weights
            _asset_simple = _l2s(asset_ret)
            _ovl = run_overlay(
                model_res, _w, _asset_simple,
                beta_mkt=beta, beta_peer=beta_sector,
                market_ticker=cfg.market_ticker,
                rebalance_horizon=cfg.rebalance_horizon,
                annualization_factor=cfg.annualization_factor,
            )
            print("\n" + "-" * 60)
            print("PHASE 2.2 — PORTFOLIO OVERLAY (frozen-beta hedge diagnostic)")
            print("-" * 60)
            print(f"  portfolio B_mkt (mean): {_ovl['B_mkt_mean']:+.4f}  "
                  f"B_peer (mean): {_ovl['B_peer_mean']:+.4f}")
            print(f"  Overlay  Sharpe: {_ovl['sharpe']:+.4f}  "
                  f"vs  Return Sharpe: {model_res.summary['sharpe']:+.4f}  "
                  f"(lift: {_ovl['sharpe'] - model_res.summary['sharpe']:+.4f})")
            print(f"  Overlay annual_return: {_ovl['annual_return']:+.4f}  "
                  f"annual_vol: {_ovl['annual_vol']:.4f}  "
                  f"max_dd: {_ovl['max_drawdown']:+.4f}")
            lift = _ovl['sharpe'] - model_res.summary['sharpe']
            if lift > 0.2:
                print("  Interpretation: overlay helps — portfolio-level factor drag is real.")
                print("                  Per-name hedge or model re-targeting (B1.2) likely to pay off.")
            elif lift > -0.05:
                print("  Interpretation: overlay neutral — factor drag is not concentrated in")
                print("                  net portfolio beta; per-name dispersions dominate.")
            else:
                print("  Interpretation: overlay hurts — beta estimates are noisy; check beta_lookback.")

    base_res = run_naive_baseline(z_score, mask, asset_ret, market, cfg)

    report(cfg, model_res, base_res)

    # Persist artefacts.
    out = cfg.results_full_dir
    model_res.daily_returns.to_csv(out / "model_daily_returns.csv")
    model_res.equity_curve.to_csv(out / "model_equity_curve.csv")
    base_res.daily_returns.to_csv(out / "baseline_daily_returns.csv")
    # Held weights + per-date neutralisation diagnostics (A5: neutrality asserts and
    # alpha-retention-on-high-cond-days monitoring join on these).
    model_res.weights.to_csv(out / "model_weights.csv")
    if neutralize_diag.get("records"):
        pd.DataFrame(neutralize_diag["records"]).to_csv(
            out / "neutralize_diag.csv", index=False)
    pd.DataFrame([
        {"strategy": "model", **model_res.summary},
        {"strategy": "baseline", **base_res.summary},
    ]).to_csv(out / "summary.csv", index=False)
    print(f"\nArtefacts written to {out}")


if __name__ == "__main__":
    main()
