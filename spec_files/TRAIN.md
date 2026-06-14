# TRAIN.md — Training Pipeline & Walk-Forward Validation

## Overview

Phase 5 is the training orchestration layer. It owns everything between "processed feature parquets" and "saved checkpoints": dataset construction, walk-forward splitting, the training loop, validation, metrics, and model selection.

The model being trained — `ETFForecaster` — integrates the Phase 3 backbone (dual-axis transformer) and the Phase 4 MoE prediction head into a single end-to-end module. Phase 5 does not define the architecture; it drives it.

---

## The Model

`ETFForecaster` (defined in `src/model.py`) wires Phase 3 and Phase 4 together:

```
features (B, T, N, 5)
    ↓  AssetEmbedding          project C channels → embed_dim=16
    ↓  TemporalSparseALiBi     per-asset recency-biased attention along T
    ↓  RMTFilter               Marchenko-Pastur correlation prior (B, N, N)
    ↓  SpatialAttention        dual-channel cross-asset attention + RMT bias
    ↓  ContextAggregator       5 learnable future tokens → (B, N, 80)
    ↓  MoEGate                 sigmoid routing via context + σ + γ + H → (B, N, 4)
    ↓  ExpertEnsemble          4 MLPs → gate-weighted Z-score → rescale by σ
predictions (B, 1, N)          sigma-scaled 40d cumulative residual forecast
```

The model returns four tensors: the final predictions, the gate probabilities, the context vectors, and per-expert raw predictions. The latter two are consumed by the loss function during training and discarded at inference.

Key instantiation parameters:

| Parameter | Value | Meaning |
|-----------|-------|---------|
| `sub_embed_dim` | 16 | Embedding dimension throughout backbone |
| `n_experts` | 4 | Gate + ensemble size |
| `expert_hidden` | [256, 128] | MLP hidden dims per expert |
| `context_dim` | 80 | 5 tokens × 16 dims, backbone output width |
| `dropout` | 0.1 | Applied in backbone and expert MLPs |

---

## Dataset Construction

### Sliding Windows

`ETFDataset` converts a multi-index `(Date, Ticker)` parquet into a sequence of 180-day input windows with a 40-day target horizon. Each window `[t, t+180)` predicts the **cumulative residual** over `[t+180, t+220)`.

**Input channels (5):** `Wavelet_Trend_Norm`, `Wavelet_Medium_Norm`, `Wavelet_Short_Norm`, `Volume_Normalized`, `Residual_Normalized`.

**Auxiliary per-asset scalars (not backbone input):** `Hurst`, `Mask`, `Residual_Sigma` (loss scale, also scaled by √H for cumulative targets), raw sigma (gate signal).

**Cumulative target:** The 40-day target is the sum of individual daily residuals over the horizon, normalized by `Residual_Sigma × √H`. This puts predictions and targets in the same Z-score space regardless of horizon length.

### Padding to N_max

Each sector has a different number of assets. All tensors are right-padded along the asset axis to `n_max` — a fixed global width. An `active_asset_mask` boolean tensor `(N_max,)` marks real assets vs. padding slots. This mask propagates through the model (spatial attention, loss gating, metrics) so padding never contributes to gradients or evaluation.

A single batch output is a 7-tuple:

```
features       (T=180, N_max, 5)
mask           (T, N_max)          temporal validity (pre-IPO / missing)
sigma_gate     (N_max,)            raw volatility (regime signal for gate)
sigma_loss     (N_max,)            residual sigma × √H (loss rescaling)
hurst          (N_max,)            Hurst exponent per asset
targets        (H=40, N_max)       cumulative residuals (Z-score units)
active_mask    (N_max,)  bool      real asset vs. padding
```

---

## Walk-Forward Validation

### Structure

Training uses **5-fold walk-forward cross-validation**. Each fold advances the validation year by one:

| Fold | Train | Validation |
|------|-------|------------|
| 0 | 2016–2019 | 2020 |
| 1 | 2016–2020 | 2021 |
| 2 | 2016–2021 | 2022 |
| 3 | 2016–2022 | 2023 |
| 4 | 2016–2023 | 2024–2025 |

The model is re-initialized and retrained from scratch on each fold. There is no weight sharing or transfer between folds.

### Purged Splitter & Embargo

A plain train/val date split is not safe for time series: a 180-day input window that straddles the boundary leaks future information into training. The `PurgedWalkForwardSplitter` removes the last `embargo_days = 40` trading days from the training end, creating a gap equal to the forecast horizon. No input window in the training set can include data from the validation period.

```
train data  ...  [ purge gap = 40d ]  |  validation data
                 ↑ last train window  ↑ first val window
```

### Multi-Sector Mode

When multiple sector parquets are provided, `MultiSectorPurgedWalkForwardSplitter` builds a `ConcatDataset` for each fold — all sectors share the same fold date boundaries, and each is purged independently.

Batching in multi-sector mode uses `SectorStratifiedSampler`: every batch is drawn **entirely from one sector**. This prevents the gradient from mixing assets across sector boundaries within a single update, which is important because the spatial attention layer reasons about cross-asset structure within a sector.

At each epoch the sampler's seed is updated via `set_epoch(epoch)` to produce a different batch order, while remaining deterministic for reproducibility.

---

## Training Loop

### Optimizer & Schedule

- **Optimizer:** AdamW (`lr=1e-4`, `weight_decay=5e-5`)
- **LR Schedule:** `CosineAnnealingWarmRestarts` with a 1-epoch linear warmup
  - `T_0 = 20` epochs (full cosine cycle length)
  - `T_mult = 2` (each restart doubles the cycle)
  - `eta_min = 1e-5` (floor at 10% of base LR)
  - The warmup stabilizes the first few batches before the cosine cycle begins

### Forward Pass

Each batch goes through:

1. **`model.forward()`** with `training=True` — enables expert dropout in the gate
2. **Target construction** — takes the last day of the 40-day target slice, divides by `sigma_loss` to produce Z-score targets, clips to ±5σ to suppress outliers
3. **Loss computation** — passes `(pred, target_z, gate_probs, all_expert_preds, gamma, sigma_loss)` to `VectorTrendLoss`
4. **Backward + gradient clip** at `max_norm=5.0`
5. **Optimizer step**

### Early Stopping & Checkpointing

- Monitored metric: **validation loss** (total weighted loss on the val set)
- Patience: **15 epochs** — training stops if val loss does not improve for 15 consecutive epochs
- Best checkpoint saved per fold to `checkpoints/fold{k}_best.pt`
- At fold end, the best checkpoint is reloaded for final evaluation

### Logging

TensorBoard scalars are written every `log_interval = 10` batches during training, and once per epoch for validation. OOD validation (when configured) is logged separately and does **not** affect early stopping — it is a monitoring signal only.

---

## Loss Function

The training objective is a weighted sum of four active components, all computed in Z-score space:

| Component | λ | What it trains |
|-----------|---|---------------|
| **L_dist** (Huber, δ=1.0) | 1.0 | Main prediction accuracy; Huber transition at 1σ reduces fat-tail influence |
| **L_hard** | 0.5 | Hard example mining — Top-5 winners and Bottom-5 losers by \|target\|; forces the model to get extreme cross-sectional moves right |
| **L_regime** | 0.3 | Regime specialization — expert k's MSE weighted by γ[k] (HMM posterior for Bull/Bear/Crisis) |
| **L_ccc** | 1.0 | Concordance Correlation Coefficient — jointly penalizes mean bias, scale mismatch, and correlation; calibration target for Kelly sizing |

All four terms gate on `sigma > 0` so padded asset slots contribute zero gradient.

---

## Metrics & Model Selection

Validation produces a full metrics dict. The **model selection metric** is `rank_ic_day5` — the cross-sectional Spearman rank correlation between predicted and actual 40-day returns, averaged over the validation set.

| Metric | What it measures |
|--------|-----------------|
| `rank_ic_day5` | Spearman IC on the 40d head ← **model selection** |
| `ic` | Pearson cross-sectional correlation |
| `hit_rate` | Direction accuracy |
| `top10_return` | Mean return of top-10 predicted basket |
| `top10_minus_universe` | Selection alpha over equal-weight universe |
| `top10_minus_bottom10` | Long-short spread |
| `ls_sharpe` | Approximate annualized L/S Sharpe (√(252/40) annualization) |
| `mse`, `mae` | Regression error in prediction space |

Rank-IC is the selection metric because it is scale-invariant and directly measures whether the model correctly ranks assets — the property that drives the long/short book — independent of the absolute magnitude of predictions.

---

## Configuration Summary

Key `TrainingConfig` values:

| Field | Value | Notes |
|-------|-------|-------|
| `window_size` | 180 | Input lookback in trading days |
| `forecast_horizon` | 40 | Cumulative target horizon |
| `cumulative_target` | True | Sums H-day residuals, scales σ by √H |
| `n_max_multi` | 57 | Global tensor width (largest sector) |
| `batch_size` | 16 | Smaller = better regime differentiation per batch |
| `learning_rate` | 1e-4 | |
| `weight_decay` | 5e-5 | |
| `gradient_clip` | 5.0 | |
| `embargo_days` | 40 | Must be ≥ forecast_horizon to prevent target bleed |
| `patience` | 15 | Early stopping patience |
| `num_epochs` | 100 | Maximum epochs per fold |
| `selection_metric` | `rank_ic_day5` | Spearman IC on 40d head |
| `lr_T_0` | 20 | Cosine restart cycle length |
| `lr_T_mult` | 2 | Cycle doubling per restart |
| `lr_eta_min` | 1e-5 | LR floor |

---

## Full Phase 5 Flow

```
Processed_Features_<sector>.parquet
    ↓
ETFDataset: 180-day windows, cumulative targets, N_max padding
    ↓
PurgedWalkForwardSplitter (or MultiSectorPurgedWalkForwardSplitter)
  → 5 folds with 40-day embargo gap
    ↓
Per-fold training:
  ETFForecaster (Phase 3 backbone + Phase 4 MoE)
  AdamW + CosineAnnealingWarmRestarts + 1-epoch warmup
  VectorTrendLoss (L_dist + L_hard + L_regime + L_ccc)
  Early stopping on val_loss, patience=15
  Best checkpoint saved by rank_ic_day5
    ↓
checkpoints/fold{k}_best.pt
    ↓
Phase 6: backtesting / deployment
```
