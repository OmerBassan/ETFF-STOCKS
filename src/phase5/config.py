"""
Phase 5: Training & Evaluation Configuration
"""

from dataclasses import dataclass, field
from typing import List, Dict
import torch


@dataclass
class TrainingConfig:
    # --- Data & Architecture ---
    data_path: str = "data/output/Processed_Features.parquet"
    window_size: int = 180
    # HORIZON PIVOT (2026-06-07): residual reversion lives at ~40 days (κ≈1.3,
    # half-life ~134d), not 1-5d. The far head now forecasts the 40-day CUMULATIVE
    # forward residual (the P&L of a ~monthly hold). See TRAINING_PAINPOINTS.
    # IMPROVEMENT_PLAN Step 2 (01_horizon_mismatch.md): reverted 40 → 5. The 40-day
    # horizon outlives the 3-10d actionable alpha-decay window; the cumulative target
    # is now the 5-day forward residual (the P&L of a ~weekly hold).
    forecast_horizon: int = 5
    # When True, targets are the CUMULATIVE forward target (sum over t+1..t+H), and
    # the loss/rescale sigma is scaled by sqrt(H) to keep the z-score calibrated. This
    # is the correct target for a multi-day hold. False = legacy point-in-time target.
    # Δσ VOL-INNOVATION EXPERIMENT (2026-06-14): target_column="VolFwd" is a
    # pre-aggregated H-day forward realized-vol level (added by scripts/add_volfwd_target.py),
    # so it must NOT be cumsum'd → cumulative_target=False. (Was True for the cumulative
    # Residual target.) With VolFwd_Sigma=Residual_Sigma, the engine's target_z =
    # VolFwd/σ = the realized/forecast vol RATIO (surprise), which the rank-IC loss ranks.
    cumulative_target: bool = False
    # DIRECTION B (anomaly detector): the model predicts the MAGNITUDE of the pure
    # idiosyncratic deviation, so target_column = "Residual" (the node anomaly) and
    # abs_target = True. Hedged_Return mixes in directional drift and is NOT an anomaly
    # quantity — it was the Phase-B TRADEABLE target (now retired; trading exhausted).
    # The dataset reads <target_column> + "<target_column>_Sigma".
    # Δσ VOL-INNOVATION EXPERIMENT (2026-06-14): was "Residual" (predict |deviation|
    # magnitude, which OOS merely TIED the trailing-vol baseline — model became a vol
    # proxy). Now "VolFwd" = forward realized idiosyncratic vol level; with
    # VolFwd_Sigma=Residual_Sigma the loss ranks the vol SURPRISE (realized/forecast
    # ratio). A leak-free GBM probe showed +0.067 OOS rank-IC beyond a strong HAR
    # baseline (vs +0.034 for the old magnitude target), stable across 2025/2026.
    target_column: str = "VolFwd"
    # When True, the (cumulative) target becomes |Σ deviation|. After the engine's σ
    # z-score this is |m_z| (standardized surprise), so the head learns deviation
    # MAGNITUDE not direction, and the σ-rescaled output = predicted forward |deviation|
    # — the anomaly score that phase6.anomaly_eval pits against the σ vol baseline.
    # Set False to train the legacy signed-direction objective.
    # Δσ VOL-INNOVATION EXPERIMENT (2026-06-14): False. VolFwd is already a (non-negative)
    # vol level, not a signed deviation, so the |·| transform is meaningless here.
    # Was True for the Direction-B |Residual| magnitude target.
    abs_target: bool = False
    # n_assets is inferred from data at training time (None = auto-detect).
    # Set explicitly only when you need to enforce a specific count.
    n_assets: int = None
    # n_max: fixed N-axis tensor width for N_max padding/masking. When None,
    # defaults to n_assets (no padding). Set to a fixed value to allow a model
    # trained on one constituent set to handle a different (smaller) subset.
    n_max: int = None
    # sector_name: when set, data_path is auto-derived as
    # data/output/Processed_Features_<sector_name>.parquet.
    # TRANSDUCTIVE PoC (2026-06-14): single benchmark sector = Semiconductors (SOXX).
    # Multi-Sector "Houses" rejected for this PoC — forcing universal cross-sector
    # meta-physics adds a generalization penalty under low SNR. Semis gives the highest
    # cross-sectional dispersion + clear Fabless→Foundry→Equipment structure to test
    # the spatial-attention mechanism. The parquet MUST be the --causal eigen build.
    sector_name: str = "semiconductors"

    # --- Multi-Sector Training Mode ---
    # When non-empty, enables joint training on multiple sectors with sector-stratified batches.
    # Format: {"sector_name": "path/to/Processed_Features_<sector_name>.parquet"}
    # Single-sector runs ignore this (backward compatible).
    multi_sector_paths: Dict[str, str] = field(default_factory=dict)

    # Global tensor width for multi-sector training (N_max).
    # Must be >= largest sector's asset count. Currently 57 (KRE).
    n_max_multi: int = 57

    # OOD validation sector path (e.g., defense for out-of-distribution testing).
    # Evaluated after each epoch but does NOT influence early stopping.
    ood_data_path: str = None

    # Shuffle sector order each epoch in SectorStratifiedSampler (within-sector always shuffled).
    shuffle_sector_order: bool = True

    # --- Optimization (Aggressive MVP Strategy) ---
    # Smaller batch = better regime differentiation
    batch_size: int = 16  
    # Higher LR = helps small model escape minima
    learning_rate: float = 1e-4
    # Lower decay = prevents underfitting in sparse architecture
    weight_decay: float = 5e-5

    # --- LR Schedule (CosineAnnealingWarmRestarts) ---
    # PAINPOINT FIX (fold 4): the old schedule (T_0=10, eta_min=0) drove LR to
    # ~2e-6 by epoch 29, freezing the model in a bad minimum AND triggering a
    # disruptive warm restart at epoch 10 — right after the model peaked at
    # epoch 8. See TRAINING_PAINPOINTS.md.
    #   lr_T_0: longer first cycle so no restart fires before early-stop (peak~8,
    #           patience 22) gets a chance to capture the good minimum.
    #   lr_eta_min: floor at 10% of base LR so the model never freezes.
    lr_T_0: int = 20
    lr_T_mult: int = 2
    lr_eta_min: float = 1e-5
    # Linear warmup before the cosine schedule kicks in. Ramps LR from
    # 10% of base to 100% over this many epochs, then hands off to
    # CosineAnnealingWarmRestarts. 0 = no warmup (legacy behaviour).
    # PAINPOINT FIX (2026-06-08): folds 3/4 peaked at epoch 2/17 and 7/22 —
    # the model found its optimum BEFORE warmup finished. A 5-epoch ramp then
    # drove LR upward past the good basin. Reduced to 1 epoch so the model
    # stabilises for one step before full LR engages, without destroying the
    # early minimum.
    lr_warmup_epochs: int = 1
    # Higher clip = allows "Momentum Mining" gradients to pass through
    gradient_clip: float = 5.0  
    num_epochs: int = 100  # Increased to allow Early Stopping to do its job
    
    # --- Loss Weights (Rank-IC Hybrid Engine) ---
    # IMPROVEMENT_PLAN Step 2 (06_loss_function_conflict.md): pivot off the Huber↔CCC
    # gradient war onto a differentiable rank-IC engine. Huber demoted to a minimal
    # magnitude anchor, rank-IC promoted to the dominant term, CCC kept light for Kelly
    # calibration, hard-mover focus raised.
    lambda_dist: float = 0.1        # Huber magnitude anchor (minimal — no longer dominant)
    lambda_ccc: float = 0.3         # Cross-sectional spread & correlation (CCC) — Kelly calibration
    lambda_hard: float = 0.5        # Anomaly Hybrid Loss: continuous-intensity anchor on top-K extremes
    # Phase B: single-MLP head has no experts/gate/gamma → the regime-specialisation
    # term is meaningless. Set to 0.0 (the loss also self-disables it when
    # all_expert_preds/gamma are None, but 0.0 makes the intent explicit and is asserted
    # in the notebook). Was 0.3 under the MoE.
    lambda_regime: float = 0.0      # was 0.3 (MoE expert specialisation — removed in Phase B)
    # Off by default — cosine-sim is degenerate for 1D single-head predictions.
    lambda_trend: float = 0.0
    # Off: CCC already handles spread calibration; lambda_ortho maps to lambda_var
    # in VectorTrendLoss. Keeping the field for legacy print/CLI use.
    lambda_ortho: float = 0.0
    # Legacy Momentum-Mining fields (no longer directly used by VectorTrendLoss).
    lambda_winners: float = 0.1
    lambda_losers: float = 0.1
    # R1: MoE usage load-balancing. 0 = off (no MoE active in current architecture).
    lambda_diversity: float = 0.0
    # lambda_ic: Pearson-IC rewarded the magnitude signal that inverted OOS (RunC -1.77).
    # Stays 0.0 — Pearson-IC is not part of the rank-IC engine.
    lambda_ic: float = 0.0
    # IMPROVEMENT_PLAN Step 2 (06_loss_function_conflict.md): rank-IC is now the PRIMARY
    # objective. Earlier it conflicted with a dominant Huber term; with Huber demoted to
    # 0.1 that gradient war is resolved and differentiable Spearman rank-IC (phase4/loss.py)
    # becomes the engine that monetises cross-sectional ordering.
    lambda_rank_ic: float = 1.5
    rank_ic_day: int = 0          # 0 = the only head (5d cumulative residual)
    rank_ic_tau: float = 1.0      # soft-rank temperature

    # --- Model selection ---
    # "val_auc" = Magnitude exceedance ROC-AUC on the 5d head (higher better) — the EXACT
    # metric we are judged on (lift over the trailing-vol baseline). Selecting on this
    # avoids the σ-cancellation trap that made rank_ic_day5 reward the vol baseline itself.
    # "rank_ic_day5"/"rank_ic"/"val_loss" still supported by the resilient trainer.
    selection_metric: str = "val_auc"

    # --- Validation rigor (Phase-0): purged / embargoed walk-forward ---
    # When True, training uses PurgedWalkForwardSplitter, trimming `embargo_days`
    # trading days off each fold's train_end so no 180-day input / 5-day target
    # window straddles the train→val boundary. See TRAINING_PAINPOINTS Phase-0.
    use_purged_splitter: bool = True
    # IMPROVEMENT_PLAN Step 2: embargo must equal forecast_horizon (now 5) so no training
    # target window bleeds across the train→val boundary.
    embargo_days: int = 5         # must be >= forecast_horizon (5) so no training target bleeds into val
    
    # --- Governance ---
    # Phase B walk-forward fix: folds 3-4 last run froze best.pt at epoch 1 because the
    # warm-started head sat near its ceiling and min_delta=0.01 (coarse vs epoch-to-epoch
    # rank-IC gains ~0.01) blocked any improvement. With per-fold head RE-INIT (notebook)
    # the head starts poor and must climb; patience 22→35 + min_delta 0.01→0.001 give it
    # the runway to register real gains.
    # min_delta must sit ABOVE the metric's sampling noise. Cross-sectional rank metrics
    # on N≈30 names have SE ~0.18/day; 0.001 was ~180× below noise → early-stop fired on
    # noise. 0.01 + patience 15 ride out epoch-to-epoch variance (RESEARCH_NOTES Q4).
    patience: int = 15           # was 35 (ride out per-epoch variance, not chase noise)
    min_delta: float = 0.01      # was 0.001 (below metric SE → noise-driven early stop)
    log_interval: int = 10
    checkpoint_dir: str = "checkpoints"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    
    # --- Walk-Forward Validation (Strict Boundaries) ---
    fold_configs: List[Dict] = field(default_factory=lambda: [
        {"train_start": "2016-01-01", "train_end": "2020-12-31", "val_start": "2021-01-01", "val_end": "2021-12-31"},
        {"train_start": "2016-01-01", "train_end": "2021-12-31", "val_start": "2022-01-01", "val_end": "2022-12-31"},
        {"train_start": "2016-01-01", "train_end": "2022-12-31", "val_start": "2023-01-01", "val_end": "2023-12-31"},
        {"train_start": "2016-01-01", "train_end": "2023-12-31", "val_start": "2024-01-01", "val_end": "2024-12-31"},
        {"train_start": "2016-01-01", "train_end": "2024-12-31", "val_start": "2025-01-01", "val_end": "2025-12-31"},
    ])
