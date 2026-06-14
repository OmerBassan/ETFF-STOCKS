"""
Phase 5: Main Training Script
Orchestrates walk-forward validation training
"""

import math
import torch
import torch.optim as optim
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from torch.utils.tensorboard import SummaryWriter

from model import ETFForecaster
from phase4.loss import VectorTrendLoss
from phase5.config import TrainingConfig
from phase5.dataset import (
    WalkForwardSplitter, PurgedWalkForwardSplitter, create_dataloader,
    MultiSectorPurgedWalkForwardSplitter, SectorStratifiedSampler, create_multisector_dataloader
)
from phase5.engine import train_one_epoch, evaluate


def _selection_score(val_metrics: dict, selection_metric: str):
    """
    Pull the configured selection metric from val_metrics. Falls back to -val_loss
    (still higher-is-better) when the metric is missing or NaN, so checkpointing never
    silently reverts to minimizing total loss.
    """
    s = val_metrics.get(selection_metric)
    if s is None or (isinstance(s, float) and s != s):  # missing or NaN
        return -val_metrics['loss']
    return float(s)


def _is_improvement(score: float, best: float, higher_is_better: bool, min_delta: float) -> bool:
    """Direction-aware improvement test. val_auc -> higher_is_better=True (mode='max')."""
    return (score > best + min_delta) if higher_is_better else (score < best - min_delta)


def _format_loss_line(label: str, total: float, components: dict) -> str:
    """Return e.g. 'Train Loss: 1.84 | l_dist: 0.95 | l_ccc: 0.81 | ...' for active components."""
    skip = {'total_loss', 'loss'}
    active = [
        (k, v) for k, v in components.items()
        if k not in skip and isinstance(v, float) and abs(v) > 1e-9 and not math.isnan(v)
    ]
    parts = [f"{label} Loss: {total:.4f}"] + [f"{k}: {v:.4f}" for k, v in active]
    return " | ".join(parts)


def main():
    """Main training loop"""

    # Load config
    config = TrainingConfig()

    # Detect multi-sector mode
    multi_sector_mode = bool(config.multi_sector_paths)

    # === MULTI-SECTOR MODE ===
    if multi_sector_mode:
        return _run_multi_sector(config)

    # === SINGLE-SECTOR MODE (Backward Compat) ===
    # Auto-derive sector data_path when sector_name is set.
    if config.sector_name and config.data_path == "data/output/Processed_Features.parquet":
        config.data_path = f"data/output/Processed_Features_{config.sector_name}.parquet"

    # Infer n_assets from data when not explicitly set.
    if config.n_assets is None:
        import pandas as pd
        _d = pd.read_parquet(Path(config.data_path) if Path(config.data_path).is_absolute()
                             else Path(__file__).parent.parent.parent / config.data_path)
        config.n_assets = int(_d.index.get_level_values("Ticker").nunique())
        del _d
    if config.n_max is None:
        config.n_max = config.n_assets

    print("=" * 70)
    print("ETF FORECASTER - PHASE 5 TRAINING (Single-Sector)")
    print("=" * 70)
    print(f"\nConfiguration:")
    print(f"  Device: {config.device}")
    print(f"  Batch Size: {config.batch_size}")
    print(f"  Learning Rate: {config.learning_rate}")
    print(f"  Epochs: {config.num_epochs}")
    print(f"  Patience: {config.patience}")
    print(f"  Gradient Clip: {config.gradient_clip}")
    print(f"\nLoss Weights:")
    print(f"  lambda_dist: {config.lambda_dist}")
    print(f"  lambda_ccc: {config.lambda_ccc}")
    print(f"  lambda_hard: {config.lambda_hard}")
    print(f"  lambda_regime: {config.lambda_regime}")
    print(f"  lambda_rank_ic: {config.lambda_rank_ic}")
    print(f"  lambda_var (ortho): {config.lambda_ortho}")

    # Create checkpoint directory
    checkpoint_dir = Path(config.checkpoint_dir)
    checkpoint_dir.mkdir(exist_ok=True)

    # Create walk-forward splits (purged/embargoed by default — Phase-0)
    print(f"\nCreating walk-forward splits from: {config.data_path}")
    _ds_geom = dict(window_size=config.window_size, forecast_horizon=config.forecast_horizon,
                    cumulative_target=getattr(config, "cumulative_target", False),
                    target_column=getattr(config, "target_column", "Residual"),
                    abs_target=getattr(config, "abs_target", False))
    if getattr(config, "use_purged_splitter", False):
        print(f"  Using PurgedWalkForwardSplitter (embargo={config.embargo_days} trading days)")
        print(f"  Horizon={config.forecast_horizon}d cumulative_target={_ds_geom['cumulative_target']}")
        splitter = PurgedWalkForwardSplitter(config.fold_configs, embargo_days=config.embargo_days,
                                             **_ds_geom)
    else:
        splitter = WalkForwardSplitter(config.fold_configs, **_ds_geom)
    folds = splitter.create_folds(config.data_path)
    
    print(f"Created {len(folds)} folds")
    
    # Train each fold
    for fold_idx, (train_dataset, val_dataset) in enumerate(folds):
        fold_config = config.fold_configs[fold_idx]
        
        print("\n" + "=" * 70)
        print(f"FOLD {fold_idx + 1}/{len(folds)}")
        print("=" * 70)
        print(f"  Train: {fold_config['train_start']} to {fold_config['train_end']}")
        print(f"  Val:   {fold_config['val_start']} to {fold_config['val_end']}")
        print(f"  Train windows: {len(train_dataset)}")
        print(f"  Val windows: {len(val_dataset)}")
        
        # Create dataloaders
        train_loader = create_dataloader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=False  # CRITICAL: No shuffling
        )
        val_loader = create_dataloader(
            val_dataset,
            batch_size=config.batch_size,
            shuffle=False
        )
        
        # Initialize model. Use n_max as the embedding table size so the model
        # can handle the full padded tensor width (n_max >= n_assets always).
        print("\nInitializing model...")
        model = ETFForecaster(
            n_assets=config.n_max,
            sub_embed_dim=16,
            n_input_features=6,   # IMPROVEMENT_PLAN Step 2: + Wavelet_HF_Norm (cD1)
            spatial_heads=1,
            temporal_heads=1,
            n_experts=4,
            expert_hidden=[256, 128],
            dropout=0.1
        ).to(config.device)
        
        n_params = model.get_num_parameters()
        print(f"  Parameters: {n_params:,}")
        
        # Initialize optimizer
        optimizer = optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        
        # Initialize loss function (VectorTrendLoss; see phase4/loss.py).
        # abs_target must mirror dataset abs_target so L_hard mines only anomalies.
        loss_fn = VectorTrendLoss(
            lambda_dist=config.lambda_dist,
            lambda_trend=config.lambda_trend,
            lambda_hard=config.lambda_hard,
            lambda_var=config.lambda_ortho,
            lambda_regime=config.lambda_regime,
            lambda_diversity=config.lambda_diversity,
            lambda_ic=config.lambda_ic,
            lambda_rank_ic=config.lambda_rank_ic,
            lambda_ccc=config.lambda_ccc,
            rank_ic_day=config.rank_ic_day,
            rank_ic_tau=config.rank_ic_tau,
            abs_target=config.abs_target,
        )
        
        # Training loop — select on cfg.selection_metric. val_auc => maximize (mode='max');
        # val_loss => minimize. CRITICAL: minimizing total loss instead of maximizing the
        # judged metric would statistically invalidate the PoC.
        higher_is_better = config.selection_metric != "val_loss"
        best_score = -float('inf') if higher_is_better else float('inf')
        best_epoch = 0
        patience_counter = 0

        writer = SummaryWriter(log_dir=str(checkpoint_dir / f"runs/fold{fold_idx}"))

        print(f"\nStarting training... (selecting on {config.selection_metric}, "
              f"mode={'max' if higher_is_better else 'min'})")
        for epoch in range(1, config.num_epochs + 1):
            # Train
            train_metrics = train_one_epoch(
                model, train_loader, optimizer, loss_fn,
                config.device, epoch, config.log_interval, config.gradient_clip
            )

            # Validate
            val_metrics = evaluate(model, val_loader, loss_fn, config.device,
                              forecast_horizon=config.forecast_horizon)

            # --- Terminal epoch summary ---
            print(f"\nEpoch {epoch}/{config.num_epochs}:")
            print(f"  {_format_loss_line('Train', train_metrics['total_loss'], train_metrics)}")
            print(f"  {_format_loss_line('Val',   val_metrics['loss'],         val_metrics)}")
            print(f"  AUC: {val_metrics.get('val_auc', float('nan')):.4f} | "
                  f"RankIC: {val_metrics['rank_ic']:.4f} | "
                  f"Hit: {val_metrics['hit_rate']:.1f}%")

            # --- TensorBoard scalars ---
            writer.add_scalar("Loss/train_total", train_metrics['total_loss'], epoch)
            writer.add_scalar("Loss/val_total", val_metrics['loss'], epoch)
            for k, v in train_metrics.items():
                if k != 'total_loss' and isinstance(v, float):
                    writer.add_scalar(f"Train/{k}", v, epoch)
            for k, v in val_metrics.items():
                if isinstance(v, float) and v == v:  # skip NaN
                    writer.add_scalar(f"Val/{k}", v, epoch)

            # Early stopping / checkpointing on the selection metric (direction-aware).
            score = _selection_score(val_metrics, config.selection_metric)
            if _is_improvement(score, best_score, higher_is_better, config.min_delta):
                best_score = score
                best_epoch = epoch
                patience_counter = 0

                # Save checkpoint
                checkpoint_path = checkpoint_dir / f"fold{fold_idx}_best.pt"
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': val_metrics['loss'],
                    'selection_metric': config.selection_metric,
                    'best_score': best_score,
                    'val_metrics': val_metrics
                }, checkpoint_path)
                print(f"  [SAVED] best {config.selection_metric}={score:.4f} -> {checkpoint_path}")
            else:
                patience_counter += 1
                print(f"  [PATIENCE] {patience_counter}/{config.patience} "
                      f"(best {config.selection_metric}={best_score:.4f} @ ep{best_epoch})")

                if patience_counter >= config.patience:
                    print(f"\n  Early stopping at epoch {epoch}")
                    break

        writer.close()

        # Load best checkpoint and evaluate
        print(f"\nLoading best checkpoint...")
        checkpoint = torch.load(checkpoint_dir / f"fold{fold_idx}_best.pt")
        model.load_state_dict(checkpoint['model_state_dict'])

        final_metrics = evaluate(model, val_loader, loss_fn, config.device,
                              forecast_horizon=config.forecast_horizon)

        print("\n" + "=" * 70)
        print(f"FOLD {fold_idx + 1} FINAL RESULTS (Validation Year Only)")
        print("=" * 70)
        print(f"  Best Epoch: {checkpoint['epoch']}")
        print(f"  Hit Rate: {final_metrics['hit_rate']:.2f}%")
        print(f"  Top-10 Return: {final_metrics['top10_return']:.2f}%")
        print(f"  MSE: {final_metrics['mse']:.4f}")
        print(f"  MAE: {final_metrics['mae']:.4f}")
        print(f"  Loss: {final_metrics['loss']:.4f}")
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)


def _run_multi_sector(config):
    """Multi-sector training with sector-stratified batches and OOD validation."""

    n_max = config.n_max_multi

    # Verify all sector parquets exist
    for name, path in config.multi_sector_paths.items():
        path_obj = Path(path) if Path(path).is_absolute() else Path.cwd() / path
        if not path_obj.exists():
            raise FileNotFoundError(f"Sector parquet missing: {path_obj}")

    print("=" * 70)
    print("ETF FORECASTER - PHASE 5 TRAINING (Multi-Sector)")
    print("=" * 70)
    print(f"\nConfiguration:")
    print(f"  Device: {config.device}")
    print(f"  Batch Size: {config.batch_size}")
    print(f"  Learning Rate: {config.learning_rate}")
    print(f"  Epochs: {config.num_epochs}")
    print(f"  Patience: {config.patience}")
    print(f"  Gradient Clip: {config.gradient_clip}")
    print(f"  N_max (Global): {n_max}")
    print(f"  Sectors: {list(config.multi_sector_paths.keys())}")
    if config.ood_data_path:
        print(f"  OOD Path: {config.ood_data_path}")
    print(f"\nLoss Weights:")
    print(f"  lambda_dist: {config.lambda_dist}")
    print(f"  lambda_ccc: {config.lambda_ccc}")
    print(f"  lambda_hard: {config.lambda_hard}")
    print(f"  lambda_regime: {config.lambda_regime}")
    print(f"  lambda_rank_ic: {config.lambda_rank_ic}")
    print(f"  lambda_var (ortho): {config.lambda_ortho}")

    # Create checkpoint directory
    checkpoint_dir = Path(config.checkpoint_dir)
    checkpoint_dir.mkdir(exist_ok=True)

    # Create multi-sector walk-forward splitter
    print(f"\nCreating multi-sector walk-forward splits...")
    ms_splitter = MultiSectorPurgedWalkForwardSplitter(
        fold_configs=config.fold_configs,
        sector_data_paths=config.multi_sector_paths,
        n_max=n_max,
        ood_data_path=config.ood_data_path,
        embargo_days=config.embargo_days,
        window_size=config.window_size,
        forecast_horizon=config.forecast_horizon,
        cumulative_target=getattr(config, "cumulative_target", False),
        target_column=getattr(config, "target_column", "Residual"),
        abs_target=getattr(config, "abs_target", False),
    )
    folds = ms_splitter.create_folds()

    print(f"Created {len(folds)} folds with {len(config.multi_sector_paths)} training sectors")

    # Train each fold
    for fold_idx, fold in enumerate(folds):
        train_dataset = fold["train_dataset"]
        val_dataset = fold["val_dataset"]
        ood_dataset = fold.get("ood_dataset")
        sector_names = fold.get("sector_names", [])

        fold_config = config.fold_configs[fold_idx]

        print("\n" + "=" * 70)
        print(f"FOLD {fold_idx + 1}/{len(folds)}")
        print("=" * 70)
        print(f"  Train: {fold_config['train_start']} to {fold_config['train_end']}")
        print(f"  Val:   {fold_config['val_start']} to {fold_config['val_end']}")
        print(f"  Train windows (total): {len(train_dataset)}")
        print(f"  Val windows (total): {len(val_dataset)}")
        if ood_dataset:
            print(f"  OOD windows: {len(ood_dataset)}")

        # Create dataloaders with sector-stratified batching.
        # batch_size / shuffle / drop_last live on the (batch) sampler.
        train_sampler = SectorStratifiedSampler(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=config.shuffle_sector_order,
            seed=42 + fold_idx,
            drop_last=True,
            sequential_bootstrap=True,                  # IMPROVEMENT_PLAN Step 2
            forecast_horizon=config.forecast_horizon,
        )
        train_loader = create_multisector_dataloader(train_dataset, train_sampler)

        # Validation: keep every window (drop_last=False), sequential order.
        val_sampler = SectorStratifiedSampler(
            val_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            drop_last=False,
        )
        val_loader = create_multisector_dataloader(val_dataset, val_sampler)

        ood_loader = None
        if ood_dataset:
            ood_loader = create_dataloader(ood_dataset, batch_size=config.batch_size, shuffle=False)

        # Initialize model with n_max embedding table
        print("\nInitializing model...")
        model = ETFForecaster(
            n_assets=n_max,
            sub_embed_dim=16,
            n_input_features=6,   # IMPROVEMENT_PLAN Step 2: + Wavelet_HF_Norm (cD1)
            spatial_heads=1,
            temporal_heads=1,
            n_experts=4,
            expert_hidden=[256, 128],
            dropout=0.1
        ).to(config.device)

        n_params = model.get_num_parameters()
        print(f"  Parameters: {n_params:,}")

        # Initialize optimizer
        optimizer = optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )

        # Initialize loss function
        # abs_target must mirror dataset abs_target so L_hard mines only anomalies.
        loss_fn = VectorTrendLoss(
            lambda_dist=config.lambda_dist,
            lambda_trend=config.lambda_trend,
            lambda_hard=config.lambda_hard,
            lambda_var=config.lambda_ortho,
            lambda_regime=config.lambda_regime,
            lambda_diversity=config.lambda_diversity,
            lambda_ic=config.lambda_ic,
            lambda_rank_ic=config.lambda_rank_ic,
            lambda_ccc=config.lambda_ccc,
            rank_ic_day=config.rank_ic_day,
            rank_ic_tau=config.rank_ic_tau,
            abs_target=config.abs_target,
        )

        # Training loop — select on cfg.selection_metric (val_auc => maximize).
        higher_is_better = config.selection_metric != "val_loss"
        best_score = -float('inf') if higher_is_better else float('inf')
        best_epoch = 0
        patience_counter = 0

        writer = SummaryWriter(log_dir=str(checkpoint_dir / f"runs/fold{fold_idx}"))

        print(f"\nStarting multi-sector training... (selecting on {config.selection_metric}, "
              f"mode={'max' if higher_is_better else 'min'})")
        for epoch in range(1, config.num_epochs + 1):
            # Update sampler epoch for deterministic shuffling
            train_sampler.set_epoch(epoch)

            # Train
            train_metrics = train_one_epoch(
                model, train_loader, optimizer, loss_fn,
                config.device, epoch, config.log_interval, config.gradient_clip
            )

            # Validate (in-distribution)
            val_metrics = evaluate(model, val_loader, loss_fn, config.device,
                              forecast_horizon=config.forecast_horizon)

            # --- Terminal epoch summary ---
            print(f"\nEpoch {epoch}/{config.num_epochs}:")
            print(f"  {_format_loss_line('Train',      train_metrics['total_loss'], train_metrics)}")
            print(f"  {_format_loss_line('[In-Dist] Val', val_metrics['loss'],      val_metrics)}")
            print(f"  RankIC: {val_metrics['rank_ic']:.4f} | "
                  f"Sharpe: {val_metrics.get('ls_sharpe', float('nan')):.2f} | "
                  f"Hit: {val_metrics['hit_rate']:.1f}%")

            # OOD validation (if available)
            if ood_loader is not None:
                ood_metrics = evaluate(model, ood_loader, loss_fn, config.device,
                              forecast_horizon=config.forecast_horizon)
                print(f"  [OOD/Defense] Loss: {ood_metrics['loss']:.4f} | "
                      f"Hit: {ood_metrics['hit_rate']:.1f}% | "
                      f"RankIC: {ood_metrics.get('rank_ic', 0):.4f}")
                for k, v in ood_metrics.items():
                    if isinstance(v, float) and v == v:
                        writer.add_scalar(f"OOD/{k}", v, epoch)

            # --- TensorBoard scalars ---
            writer.add_scalar("Loss/train_total", train_metrics['total_loss'], epoch)
            writer.add_scalar("Loss/val_total", val_metrics['loss'], epoch)
            for k, v in train_metrics.items():
                if k != 'total_loss' and isinstance(v, float):
                    writer.add_scalar(f"Train/{k}", v, epoch)
            for k, v in val_metrics.items():
                if isinstance(v, float) and v == v:  # skip NaN
                    writer.add_scalar(f"Val/{k}", v, epoch)

            # Early stopping / checkpointing on the selection metric (direction-aware).
            score = _selection_score(val_metrics, config.selection_metric)
            if _is_improvement(score, best_score, higher_is_better, config.min_delta):
                best_score = score
                best_epoch = epoch
                patience_counter = 0

                # Save checkpoint
                checkpoint_path = checkpoint_dir / f"fold{fold_idx}_best.pt"
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': val_metrics['loss'],
                    'selection_metric': config.selection_metric,
                    'best_score': best_score,
                    'val_metrics': val_metrics
                }, checkpoint_path)
                print(f"  [SAVED] best {config.selection_metric}={score:.4f} -> {checkpoint_path}")
            else:
                patience_counter += 1
                print(f"  [PATIENCE] {patience_counter}/{config.patience} "
                      f"(best {config.selection_metric}={best_score:.4f} @ ep{best_epoch})")

                if patience_counter >= config.patience:
                    print(f"\n  Early stopping at epoch {epoch}")
                    break

        writer.close()

        # Load best checkpoint and evaluate
        print(f"\nLoading best checkpoint...")
        checkpoint = torch.load(checkpoint_dir / f"fold{fold_idx}_best.pt")
        model.load_state_dict(checkpoint['model_state_dict'])

        final_metrics = evaluate(model, val_loader, loss_fn, config.device,
                              forecast_horizon=config.forecast_horizon)

        print("\n" + "=" * 70)
        print(f"FOLD {fold_idx + 1} FINAL RESULTS (In-Distribution)")
        print("=" * 70)
        print(f"  Best Epoch: {checkpoint['epoch']}")
        print(f"  Hit Rate: {final_metrics['hit_rate']:.2f}%")
        print(f"  Top-10 Return: {final_metrics['top10_return']:.2f}%")
        print(f"  MSE: {final_metrics['mse']:.4f}")
        print(f"  MAE: {final_metrics['mae']:.4f}")
        print(f"  Loss: {final_metrics['loss']:.4f}")

    print("\n" + "=" * 70)
    print("MULTI-SECTOR TRAINING COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
