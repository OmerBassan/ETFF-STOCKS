"""
Phase 6: Backtesting Configuration
"""

from dataclasses import dataclass
from pathlib import Path
import torch


@dataclass
class BacktestConfig:
    # --- Paths ---
    PROJECT_ROOT: Path = Path(__file__).parent.parent.parent
    # Primary training sector. Must specify --data on the CLI for other sectors.
    # Updated 2026-06-08: model now trained on semiconductors+grid; regional_banks
    # was the old default and caused silent wrong-sector inference.
    data_path: str = "data/output/Processed_Features_semiconductors.parquet"
    checkpoint_path: str = "checkpoints/best_model.pt"
    # Optional precomputed predictions (skip model inference if provided)
    predictions_path: str = "data/output/Predictions.parquet"
    results_dir: str = "data/output/backtest"

    # --- Model / window geometry (must match training) ---
    # Training target the deployed checkpoint predicts — the model rescales its
    # normalized output by "<target_column>_Sigma", so this MUST match training or the
    # per-asset magnitudes (and top-k ranking) are skewed. Direction-B anomaly model:
    # "Residual" (the σ-rescaled output is then predicted forward |deviation|). Set to
    # "Hedged_Return" for a Phase-B trading checkpoint instead.
    target_column: str = "Residual"
    window_size: int = 180
    # IMPROVEMENT_PLAN Step 3 (01_horizon_mismatch.md): 40 → 5 to match the retrained
    # 5-day model (the 40-day tranche structure is retired).
    forecast_horizon: int = 5
    # n_assets is inferred from the checkpoint's embedding weight when None.
    n_assets: int = None
    # Padding width used during multi-sector training (TrainingConfig.n_max_multi).
    # Inference pads the asset axis to this width so spatial attention sees the same
    # tensor shape as training. Must match the value used when the checkpoint was built.
    n_max_multi: int = 57

    # --- Out-of-sample evaluation window (unseen during training) ---
    # HW1 success criteria require testing on unseen market periods.
    # AUDIT C4 (2026-06-12): last-fold checkpoint trains through 2024-12-31; 2024 data
    # is inside its training range. Set to 2025-01-01 for a clean OOS window
    # (2025 was the final fold's validation year — used for early-stopping only;
    # 2026 YTD is the sole fully untouched window and should be the headline number).
    test_start: str = "2025-01-01"
    test_end: str = "2026-06-10"

    # --- Signal space (PLAN.md §3 Option 1 — spread-residual StatArb) ---
    # Shocks and predictions live in RESIDUAL space (peer/market-removed), not raw
    # returns. Neutrality is intrinsic to the residual, so we drop the old
    # cross-sectional de-mean. SPY is the market proxy → its residual ≈ 0, so it is
    # excluded from the tradeable book (kept only for the Beta benchmark).
    signal_space: str = "residual"            # "residual" | "return"
    shock_signal_col: str = "Residual_Normalized"  # column used for shock detection
    # P&L accrual space. "return" books realized total returns (the deployed default,
    # but leaves the peer/eigen factor exposure the residual removed UNHEDGED).
    # "residual" books the factor-model residual return — the idealized P&L of a
    # perfectly factor-hedged book; a diagnostic for whether the residual-space signal
    # (rank-IC) actually converts to money once factor exposure is removed.
    pnl_space: str = "return"                 # "return" | "residual"
    demean_alpha: bool = False                # residual is already factor-neutral
    exclude_tickers: tuple = ("SPY",)         # untradeable (market proxy)

    # --- Event detection (HW: >2σ outlier events) ---
    sigma_threshold: float = 2.0      # |Residual_Normalized| ≥ 2 ⇒ residual shock
    # TRAINING_PAINPOINTS 2026-06-07: event_gating=True was the primary backtest
    # destroyer — it inverted hit-rate (35%→~50%) and degraded Sharpe in every
    # sector by concentrating the book in the weak post-shock reversion regime.
    # Disabled by default. Use --no-event-gating flag for A/B comparison.
    event_gating: bool = False
    min_shocks: int = 1

    # --- Drift re-inclusion (A7, 2026-06-13) ---
    # The phase2 residual target subtracts the rolling intercept (trailing drift),
    # so a reversion book is structurally short drift: the A5 decomposition matched
    # the entire −16.8%/yr tradeable drag to Σw·drift exactly (per sector ±0.8%).
    # The drift is observable at decision time, so the correct mean forecast of the
    # TRADEABLE hedged return is  score = pred_residual + horizon × trailing_drift.
    # Gate check passed: cross-sectional corr(pred, drift) ≈ −0.40..−0.56, not −1 —
    # the model retains independent ranking power beyond anti-drift.
    drift_in_score: bool = False      # rank on pred + drift_weight·drift instead of raw pred
    drift_lookback: int = 60          # trailing window (days) for the drift estimate
    drift_weight: float = None        # multiplier on daily drift; None → forecast_horizon
                                      # (the theoretically-correct H-day re-inclusion, = A7).
                                      # λ-sweep (A7b) varies this over [0, H] to map the
                                      # reversion↔momentum crossover topology.

    # --- Signal ranking ---
    # Which forecast horizon drives the cross-sectional ranking.
    # Session 2026-06-07: switched back to "day5" (far head). After removing the
    # look-ahead leak, day-1 causal IC collapsed to ~0 in 3/4 sectors. The 40-day
    # cumulative residual (far head, targets[:,-1,:]) is the real signal — model-free
    # hit-rate 60–72% at H=40 vs coin-flip at H=1. Rebalance matches the hold horizon.
    signal_horizon: str = "day5"      # "day1" | "day5" — far head = 5d cumulative residual
    # Long the top-k predicted, short the bottom-k predicted (dollar-neutral).
    top_k: int = 10

    # --- Position sizing ---
    # "topk":  equal-weight top_k long / bottom_k short (rank-based; discards the
    #          continuous forecast magnitude).
    # "kelly": continuous Kelly-spirit sizing w_i ∝ ε̂_i / σ_i² over ALL active
    #          names — keeps the conviction magnitude and shrinks noisy (high-σ)
    #          names automatically. Analytical baseline for the rank-IC→PnL gap.
    # A/B grid 2026-06-12: kelly underperforms topk in every PnL space (paired
    # block-bootstrap P=0.04, −1.8 Sharpe in residual space) → topk is the default.
    sizing: str = "topk"              # "kelly" | "topk"
    max_weight: float = 0.20          # kelly: soft per-name cap (fraction of gross)
    sigma_floor: float = 1e-6         # kelly: σ below this ⇒ name dropped (no 1/σ² blow-up)

    # --- Weight neutralisation (both sizers) ---
    # Design matrix for the per-date weight projection w − X(XᵀX)⁻¹Xᵀw:
    #   "off"    — no neutralisation (legacy topk behavior).
    #   "market" — X = [1, β_SPY].
    #   "sector" — X = [1, β_peer] (legacy kelly behavior — the old beta_neutral
    #              path passed beta_sector, so its single design column was peer).
    #   "dual"   — X = [1, β_SPY, β_peer]. A4 diagnosis (2026-06-12): the topk
    #              book carried a persistent net-negative peer-factor beta bleeding
    #              −17.7%/yr (negative 72–98% of days) while corr(alpha, hedge-leg)
    #              ≈ −0.03 — the composition tilt, not the signal, destroyed
    #              tradeable PnL. Dual projection removes both tilts at source.
    neutralize: str = "dual"          # "off" | "market" | "sector" | "dual"
    # Legacy flag, honored for back-compat: with configs lacking `neutralize`,
    # beta_neutral=True maps to "sector" on the kelly path (the old behavior).
    # Superseded by `neutralize`; --no-beta-neutral forces neutralize="off".
    beta_neutral: bool = True
    beta_lookback: int = 60           # trailing window (days) for the β estimate
    beta_min_periods: int = 20        # min obs before β is defined

    # --- Portfolio ---
    gross_exposure: float = 1.0       # Σ|w| = 1.0 ⇒ 0.5 long + 0.5 short
    dollar_neutral: bool = True       # Σw = 0 (drives Beta toward 0)
    # IMPROVEMENT_PLAN Step 3 (01_horizon_mismatch.md): 40 → 5 to match the 5-day signal;
    # the overlapping-tranche average now spans 5 days instead of 40.
    rebalance_horizon: int = 5        # days between rebalances; matches forecast_horizon

    # IMPROVEMENT_PLAN Step 3 (02_beta_drift.md): when True, the kelly beta-neutralisation
    # uses a Kalman-filtered market beta (KalmanBeta) instead of the trailing 60d OLS,
    # tracking regime breaks without the lookback lag. Toggled via --use-kalman-hedge.
    use_kalman_hedge: bool = False

    # --- Confidence Key (daily selective entry for overlapping tranches) ---
    confidence_metric: str = "pred_spread"   # "pred_spread" | "dispersion" | "both"
    # AUDIT finding 5 / 04_execution_friction.md: the deterministic deadband is the
    # research-endorsed cost-aware gate — trading only the top-75% of days by
    # conviction "increases the strategy's Sharpe ratio substantially". Enabled by
    # default at 0.25; pass --confidence-threshold 0 to disable for A/B.
    confidence_threshold: float = 0.25       # percentile [0,1); 0.0 = disabled
    confidence_dispersion_lookback: int = 20  # rolling window (days) for dispersion score

    # --- Costs & accounting ---
    transaction_cost_bps: float = 5.0   # per unit turnover, one-way (bps)
    annualization_factor: int = 252

    # --- Market proxy for Beta / market-neutrality check ---
    market_ticker: str = "SPY"

    # --- Compute ---
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size: int = 16

    # --- Success thresholds (HW1 §1.1 business success criteria) ---
    target_sharpe: float = 1.5
    max_abs_beta: float = 0.20

    # --- Factor hedge options (pnl_space="hedged" only) ---
    # Step 5A: leave-one-out peer mean. Excludes stock i from its own group mean
    # before OLS, preventing the alpha move of the long book from self-cancelling
    # through the peer hedge. Critical for small universes (N~21).
    hedge_leave_one_out: bool = True
    # Step 5B: freeze hedge betas at each rebalance date for the full hold period.
    # Prevents beta drift over the 40-day hold from accumulating tracking error.
    # When True, betas are snapshotted at each rebalance date and held constant.
    hedge_freeze_betas: bool = True

    # --- Deflated Sharpe Ratio (selection-bias correction) ---
    # Honest count of strategy configurations tried on this evaluation window
    # (horizon choices × training configs: AF1/R1/R2/RunC/day5/day1…). Used to
    # deflate the reported Sharpe. DSR > 0.95 is the "probably real" bar.
    dsr_n_trials: int = 12

    @property
    def data_full_path(self) -> Path:
        return self.PROJECT_ROOT / self.data_path

    @property
    def checkpoint_full_path(self) -> Path:
        return self.PROJECT_ROOT / self.checkpoint_path

    @property
    def predictions_full_path(self) -> Path:
        return self.PROJECT_ROOT / self.predictions_path

    @property
    def results_full_dir(self) -> Path:
        p = self.PROJECT_ROOT / self.results_dir
        p.mkdir(parents=True, exist_ok=True)
        return p
