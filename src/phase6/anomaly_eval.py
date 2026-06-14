"""
Phase 6 (Direction B): Panel Anomaly-Detection EVALUATION.

The trading-free counterpart to main_backtest.py. It takes the SAME frozen
checkpoint + predictions and scores them as a spatio-temporal panel anomaly
detector, with ML ranking/detection metrics instead of P&L:

    1. Precision@K        — top-K / bottom-K hit rate (overlap + tail-landing)
    2. Regime-cond Rank-IC — per-day cross-sectional rank-IC, stratified by
                             cross-sectional dispersion (Low / Mid / High stress)
    3. Tail ROC-AUC/PR-AUC — soft anomaly scoring, raw output as the score

No sizing, no neutralisation, no Sharpe/drawdown — those live in main_backtest.py
and are intentionally untouched (the A4/A5/A7 receipts stay reproducible).

Usage (from project root):
    python -m src.phase6.anomaly_eval                       # use precomputed Predictions.parquet
    python -m src.phase6.anomaly_eval --infer               # re-run inference first
    python -m src.phase6.anomaly_eval --data data/output/Processed_Features_grid.parquet --infer
    python -m src.phase6.anomaly_eval --truth-column Residual   # score pure idiosyncratic deviation
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

# Windows consoles default to cp1255 in this environment and crash on the report's
# →/∩/σ/× glyphs (same fix as scripts/resume_fold4_cpu.py).
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).parent.parent))

from phase6.config import BacktestConfig
from phase6.causal_guard import assert_causal
from phase6.anomaly_metrics import (
    cross_sectional_dispersion,
    forward_cumulative,
    precision_sweep,
    regime_conditioned_rank_ic,
    tail_detection_auc,
)


_HORIZON = {"day1": 1, "day5": 5, "day40": 40}


def load_predictions(cfg: BacktestConfig, force_infer: bool) -> pd.DataFrame:
    """Precomputed predictions, or fresh model inference (reuses phase6.inference)."""
    if not force_infer and cfg.predictions_full_path.exists():
        print(f"-> Loading precomputed predictions: {cfg.predictions_full_path}")
        return pd.read_parquet(cfg.predictions_full_path)
    if not cfg.checkpoint_full_path.exists():
        raise FileNotFoundError(
            f"No predictions at {cfg.predictions_full_path} and no checkpoint at "
            f"{cfg.checkpoint_full_path}. Train (Phase 5) or supply --predictions."
        )
    print(f"-> Running model inference from checkpoint: {cfg.checkpoint_full_path}")
    from phase6.inference import run_inference
    return run_inference(cfg)


def build_realized(cfg: BacktestConfig, truth_column: str, horizon: int):
    """Realized H-day forward-cumulative truth panel + the tradability mask, on the
    FULL parquet (so dates near test_start get a proper look-forward), then sliced to
    the evaluation window's decision dates by the caller's alignment."""
    data = pd.read_parquet(cfg.data_full_path)
    if truth_column not in data.columns:
        raise KeyError(
            f"truth column '{truth_column}' not in {cfg.data_full_path.name}. "
            f"Available: {sorted(c for c in data.columns)}")
    target_wide = data[truth_column].unstack("Ticker")
    mask_wide = data["Mask"].unstack("Ticker") if "Mask" in data.columns else None
    realized = forward_cumulative(target_wide, horizon)
    return realized, mask_wide


def run(cfg: BacktestConfig, force_infer: bool, truth_column: str,
        tail_q: float, ks, abs_truth: bool = True):
    horizon = _HORIZON[cfg.signal_horizon]

    # Requirement #1: the residual/target pipeline MUST be causal or the whole PoC is
    # invalid (a look-ahead factor decomposition would inflate every metric below).
    assert_causal(cfg.data_full_path, allow_unconfirmed=getattr(cfg, "allow_noncausal", False))

    preds = load_predictions(cfg, force_infer)
    pred_col = f"pred_{cfg.signal_horizon}"
    pred_wide = preds[pred_col].unstack("Ticker")

    realized, mask_wide = build_realized(cfg, truth_column, horizon)
    # Direction-B anomaly model: it predicts deviation MAGNITUDE, so score against the
    # realized |H-day deviation|. The model's σ-rescaled output is already a magnitude;
    # directional tail rows then collapse (realized ≥ 0) and the magnitude row + the σ
    # vol baseline are the headline (does predicted |dev| beat trailing vol?).
    if abs_truth:
        realized = realized.abs()

    # Common grid for the header (the metric fns re-align internally too).
    common_dates = pred_wide.index.intersection(realized.index)
    common_dates = common_dates[realized.loc[common_dates].notna().any(axis=1)]

    print("\n" + "=" * 72)
    print("PHASE 6 — PANEL ANOMALY-DETECTION EVALUATION  (Direction B, no trading)")
    print("=" * 72)
    print(f"  sector parquet : {cfg.data_full_path.name}")
    print(f"  truth column   : {truth_column}  (H={horizon}-day forward cumulative)")
    print(f"  horizon / head : {cfg.signal_horizon}")
    print(f"  decision dates : {common_dates.min().date()} → {common_dates.max().date()}"
          f"  ({len(common_dates)} days)")
    print(f"  tail quantile  : {tail_q:.0%}  (anomaly = top/bottom {tail_q:.0%} per day)")
    if abs_truth:
        print(f"  MODE           : ABS-TRUTH (anomaly magnitude) — scoring predicted |deviation|;"
              f" headline = 'magnitude' AUC vs the σ vol baseline")

    exclude = tuple(cfg.exclude_tickers)

    # ── 1. Precision@K ────────────────────────────────────────────────────────
    print("\n" + "-" * 72)
    print("1. PRECISION@K  (top-K/bottom-K hit rate; 'top∩' overlaps realized top-K,")
    print("   'top→tail' = predicted top-K landing in the realized top-tail)")
    print("-" * 72)
    pk = precision_sweep(pred_wide, realized, ks=ks, tail_q=tail_q,
                         mask=mask_wide, exclude=exclude)
    for row in pk:
        print("  " + str(row))

    # ── 2. Regime-conditioned Rank-IC ─────────────────────────────────────────
    print("\n" + "-" * 72)
    print("2. REGIME-CONDITIONED RANK-IC  (per-day cross-sectional, by dispersion)")
    print("   claim holds iff high_disp mean_ic ≫ low_disp and |t| ≳ 2")
    print("-" * 72)
    regimes = regime_conditioned_rank_ic(pred_wide, realized, mask=mask_wide,
                                         exclude=exclude, method="spearman")
    for key in ("overall", "low_disp", "mid_disp", "high_disp"):
        if key in regimes:
            print(str(regimes[key]))

    # ── 3. Tail ROC-AUC / PR-AUC ──────────────────────────────────────────────
    print("\n" + "-" * 72)
    print("3. SOFT ANOMALY SCORING  (ROC-AUC: 0.5=no skill; PR-AUC baseline≈prevalence)")
    print("-" * 72)
    aucs = tail_detection_auc(pred_wide, realized, tail_q=tail_q,
                              mask=mask_wide, exclude=exclude)
    for a in aucs:
        print(str(a))

    # Honesty check for the magnitude task: a high |pred| AUC could be STATIC (the σ
    # rescale makes |pred| track each asset's persistent vol) rather than DYNAMIC
    # anomaly timing. Score the realized-magnitude label with a decision-time vol
    # column instead — if the model does not beat this, the magnitude AUC is just vol.
    vol_aucs = None
    data_cols = pd.read_parquet(cfg.data_full_path, columns=None).columns
    vol_col = next((c for c in ("Residual_Sigma", "Hedged_Return_Sigma", "Sigma")
                    if c in data_cols), None)
    if vol_col is not None:
        vol_wide = pd.read_parquet(cfg.data_full_path)[vol_col].unstack("Ticker")
        vol_wide = vol_wide.reindex(index=pred_wide.index)  # decision-time value at t
        vol_aucs = tail_detection_auc(vol_wide, realized, tail_q=tail_q,
                                      mask=mask_wide, exclude=exclude)
        vmag = next(a for a in vol_aucs if a.task == "magnitude")
        mmag = next(a for a in aucs if a.task == "magnitude")
        lift = mmag.roc_auc - vmag.roc_auc
        print(f"  {'naive-vol[' + vol_col + ']':<14s} ROC-AUC={vmag.roc_auc:.3f}  "
              f"PR-AUC={vmag.pr_auc:.3f}   ← magnitude baseline")
        print(f"  -> model magnitude lift over naive vol: {lift:+.3f} ROC-AUC "
              f"({'DYNAMIC skill' if lift > 0.02 else 'mostly STATIC vol — no dynamic edge'})")
        # Go/No-Go decision gate, side-by-side: lift > 0 ⇒ dynamic anomaly edge over vol.
        print(f"  DECISION GATE | Model AUC: {mmag.roc_auc:.3f} | "
              f"Naive AUC: {vmag.roc_auc:.3f} | Lift: {lift:+.3f}")

    print("=" * 72)

    # ── persist artefacts ─────────────────────────────────────────────────────
    out = cfg.results_full_dir / "anomaly_eval"
    out.mkdir(parents=True, exist_ok=True)
    tag = cfg.data_full_path.stem.replace("Processed_Features_", "")
    pd.DataFrame([vars(x) for x in pk]).to_csv(out / f"precision_at_k_{tag}.csv", index=False)
    pd.DataFrame([{"regime": k, **vars(v.summary)} for k, v in regimes.items()]
                 ).to_csv(out / f"regime_rank_ic_{tag}.csv", index=False)
    auc_rows = [{"source": "model", **vars(a)} for a in aucs]
    if vol_aucs is not None:
        auc_rows += [{"source": f"naive_vol[{vol_col}]", **vars(a)} for a in vol_aucs]
    pd.DataFrame(auc_rows).to_csv(out / f"tail_auc_{tag}.csv", index=False)
    print(f"Artefacts → {out}")
    return {"precision": pk, "regimes": regimes, "auc": aucs, "vol_auc": vol_aucs}


def main():
    ap = argparse.ArgumentParser(description="Phase 6 panel anomaly-detection evaluation")
    ap.add_argument("--infer", action="store_true", help="force model inference")
    ap.add_argument("--data", type=str, default=None,
                    help="sector parquet (e.g. data/output/Processed_Features_grid.parquet)")
    ap.add_argument("--predictions", type=str, default=None,
                    help="precomputed predictions parquet")
    ap.add_argument("--horizon", choices=["day1", "day5", "day40"], default=None,
                    help="override cfg.signal_horizon (default: config = day5)")
    ap.add_argument("--truth-column", choices=["Hedged_Return", "Residual"], default=None,
                    help="realized quantity to score against. Default = cfg.target_column "
                         "(the checkpoint's training target → fair ranking test). "
                         "Use 'Residual' for the pure idiosyncratic-deviation framing.")
    ap.add_argument("--target-column", choices=["Hedged_Return", "Residual"], default=None,
                    help="training target the checkpoint predicts (rescale-sigma parity "
                         "for --infer). Default = config (Hedged_Return).")
    ap.add_argument("--tail-q", type=float, default=0.10,
                    help="tail quantile defining the per-day anomaly label (default 0.10)")
    ap.add_argument("--ks", type=str, default="1,3,5,10",
                    help="comma-separated K values for Precision@K (default 1,3,5,10)")
    ap.add_argument("--no-abs-truth", dest="abs_truth", action="store_false", default=True,
                    help="Disable abs-truth mode (default ON for the Direction-B magnitude "
                         "model). Only pass this for diagnostic comparison against signed targets.")
    ap.add_argument("--allow-noncausal", action="store_true",
                    help="downgrade the causal-build guard to a warning (diagnostic only)")
    args = ap.parse_args()

    cfg = BacktestConfig()
    if args.data:
        cfg.data_path = args.data
    if args.predictions:
        cfg.predictions_path = args.predictions
    if args.horizon is not None:
        cfg.signal_horizon = args.horizon
    if args.target_column is not None:
        cfg.target_column = args.target_column
    if args.allow_noncausal:
        cfg.allow_noncausal = True

    truth_column = args.truth_column or cfg.target_column
    ks = tuple(int(x) for x in args.ks.split(",") if x.strip())
    run(cfg, force_infer=args.infer, truth_column=truth_column,
        tail_q=args.tail_q, ks=ks, abs_truth=args.abs_truth)


if __name__ == "__main__":
    main()
