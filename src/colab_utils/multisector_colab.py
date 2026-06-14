"""
Multi-Sector Training Helpers for Colab

Bridges the multi-sector infrastructure (built and tested in src/phase5/dataset.py
+ src/phase5/engine.py) onto the Colab/Drive runtime, with checkpoint resilience via
CheckpointManager. Deliberately REUSES the tested local components instead of the
single-sector DriveETFDataset/ResilientTrainer path, which it does not touch:

  - MultiSectorPurgedWalkForwardSplitter : aligned per-sector folds + OOD set
  - SectorStratifiedSampler              : single-sector-per-batch guarantee
  - create_multisector_dataloader        : batch-sampler dataloader
  - engine.train_one_epoch / evaluate    : 7-tuple + active_mask aware

Drive layout assumed (same as DriveManager.ensure_structure):
  data/output/Processed_Features_<sector>.parquet   (one per training sector)
  data/output/Processed_Features_defense.parquet     (OOD, optional)
  checkpoints/fold<i>/{latest,best}.pt                (via CheckpointManager)

Note on metrics: evaluate() concatenates predictions across batches and computes
cross-sectional metrics globally; padded slots (target=0, pred=0) are included as in
the local _run_multi_sector path. The loss itself masks padding via sigma. This keeps
Colab parity with the local trainer; per-sector metric breakdown is a future refinement.
"""

import math
import time

import torch
import torch.optim as optim

from phase5.dataset import (
    MultiSectorPurgedWalkForwardSplitter,
    SectorStratifiedSampler,
    create_multisector_dataloader,
    create_dataloader,
)
from phase5.engine import train_one_epoch, evaluate


def make_optimizer_scheduler(model, cfg):
    """Create AdamW optimizer + LR scheduler from TrainingConfig.

    Chains a linear warmup (cfg.lr_warmup_epochs epochs, 10%→100% of base LR)
    before CosineAnnealingWarmRestarts.  Set cfg.lr_warmup_epochs=0 to skip the
    warmup and get the legacy cosine-only behaviour.

    Returns:
        (optimizer, scheduler)  — pass scheduler to train_multisector_fold.
    """
    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=cfg.lr_T_0,
        T_mult=cfg.lr_T_mult,
        eta_min=cfg.lr_eta_min,
    )
    warmup_epochs = getattr(cfg, "lr_warmup_epochs", 0)
    if warmup_epochs > 0:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs,
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs],
        )
    else:
        scheduler = cosine
    return optimizer, scheduler


def resolve_sector_paths(dm, cfg):
    """Map cfg.multi_sector_paths / cfg.ood_data_path (Drive-relative) to absolute Drive paths.

    Args:
        dm: DriveManager
        cfg: TrainingConfig with multi_sector_paths (dict name->rel path) and ood_data_path

    Returns:
        (sector_data_paths: dict[name -> abs path], ood_abs_path or None)
    """
    sector_data_paths = {
        name: str(dm.get_path(rel)) for name, rel in cfg.multi_sector_paths.items()
    }
    ood = str(dm.get_path(cfg.ood_data_path)) if cfg.ood_data_path else None
    return sector_data_paths, ood


def build_multisector_folds(dm, cfg):
    """Build ALL aligned multi-sector folds (+ OOD) from parquets on Drive.

    Returns the list of fold dicts produced by MultiSectorPurgedWalkForwardSplitter:
    {"train_dataset", "val_dataset", "ood_dataset", "sector_names"}.

    NOTE: this materialises every fold's pivoted arrays at once. On memory-constrained
    Colab instances prefer build_one_multisector_fold(dm, cfg, fold_idx) inside the loop.
    """
    sector_data_paths, ood = resolve_sector_paths(dm, cfg)
    splitter = MultiSectorPurgedWalkForwardSplitter(
        fold_configs=cfg.fold_configs,
        sector_data_paths=sector_data_paths,
        n_max=cfg.n_max_multi,
        ood_data_path=ood,
        embargo_days=cfg.embargo_days,
        window_size=cfg.window_size,
        forecast_horizon=cfg.forecast_horizon,
        cumulative_target=getattr(cfg, "cumulative_target", False),
        target_column=getattr(cfg, "target_column", "Residual"),
        abs_target=getattr(cfg, "abs_target", False),
    )
    return splitter.create_folds()


def build_one_multisector_fold(dm, cfg, fold_idx):
    """Build a SINGLE multi-sector fold (memory-friendly for Colab).

    Constructs the splitter over just cfg.fold_configs[fold_idx], so only one fold's
    datasets are held in RAM at a time. Returns the single fold dict.
    """
    sector_data_paths, ood = resolve_sector_paths(dm, cfg)
    splitter = MultiSectorPurgedWalkForwardSplitter(
        fold_configs=[cfg.fold_configs[fold_idx]],
        sector_data_paths=sector_data_paths,
        n_max=cfg.n_max_multi,
        ood_data_path=ood,
        embargo_days=cfg.embargo_days,
        window_size=cfg.window_size,
        forecast_horizon=cfg.forecast_horizon,
        cumulative_target=getattr(cfg, "cumulative_target", False),
        target_column=getattr(cfg, "target_column", "Residual"),
        abs_target=getattr(cfg, "abs_target", False),
    )
    return splitter.create_folds()[0]


def make_multisector_loaders(fold, cfg, fold_idx):
    """Construct train/val/ood loaders for one fold.

    Train uses a shuffled SectorStratifiedSampler (drop_last=True) with
    sequential-bootstrap ordering (inverse target-overlap weighting, IMPROVEMENT_PLAN
    Step 2 — same wiring as phase5/main_train.py); val uses a sequential one
    (drop_last=False); OOD uses the plain sequential dataloader.
    Returns (train_loader, train_sampler, val_loader, ood_loader_or_None).
    """
    train_ds = fold["train_dataset"]
    val_ds = fold["val_dataset"]
    ood_ds = fold.get("ood_dataset")

    train_sampler = SectorStratifiedSampler(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=cfg.shuffle_sector_order,
        seed=42 + fold_idx,
        drop_last=True,
        sequential_bootstrap=True,                  # IMPROVEMENT_PLAN Step 2 (audit C1)
        forecast_horizon=cfg.forecast_horizon,
    )
    train_loader = create_multisector_dataloader(train_ds, train_sampler)

    val_sampler = SectorStratifiedSampler(
        val_ds, batch_size=cfg.batch_size, shuffle=False, drop_last=False
    )
    val_loader = create_multisector_dataloader(val_ds, val_sampler)

    ood_loader = None
    if ood_ds is not None:
        ood_loader = create_dataloader(ood_ds, batch_size=cfg.batch_size, shuffle=False)

    return train_loader, train_sampler, val_loader, ood_loader


def train_multisector_fold(
    model,
    fold,
    cfg,
    device,
    optimizer,
    loss_fn,
    ckpt_mgr,
    scheduler=None,
    start_epoch=0,
    best_val_loss=float("inf"),
    best_score=None,
    min_delta=0.001,
):
    """Train one multi-sector fold with Colab checkpoint resilience + OOD eval.

    Mirrors ResilientTrainer.train_fold semantics (selection metric, min_delta,
    latest/best/hourly checkpoints, early stopping) but drives the tested multi-sector
    engine functions. Returns (best_val_loss, best_score).

    Args:
        model, optimizer, loss_fn, scheduler: standard training objects
        fold: one dict from build_multisector_folds
        cfg: TrainingConfig (uses num_epochs, batch_size, selection_metric, patience,
             gradient_clip, log_interval, shuffle_sector_order, n_max_multi)
        device: "cuda"/"cpu"
        ckpt_mgr: CheckpointManager(dm, fold_idx)
        start_epoch / best_val_loss / best_score: resume state (from latest.pt)
        min_delta: minimum selection-metric improvement to count
    """
    fold_idx = ckpt_mgr.fold_idx
    train_loader, train_sampler, val_loader, ood_loader = make_multisector_loaders(
        fold, cfg, fold_idx
    )

    higher_is_better = cfg.selection_metric != "val_loss"
    if best_score is None:
        best_score = -float("inf") if higher_is_better else float("inf")
    epochs_without_improvement = 0
    start_time = time.time()

    # TensorBoard writer — writes to checkpoints/fold{N}/runs/ on Drive.
    try:
        from torch.utils.tensorboard import SummaryWriter
        tb_dir = ckpt_mgr.checkpoint_dir / "runs"
        writer = SummaryWriter(log_dir=str(tb_dir))
    except ImportError:
        writer = None

    print(f"  Sectors: {fold.get('sector_names')}  | n_max: {cfg.n_max_multi}")
    print(f"  Train windows: {len(fold['train_dataset'])} | "
          f"Val windows: {len(fold['val_dataset'])}"
          + (f" | OOD windows: {len(fold['ood_dataset'])}" if ood_loader else ""))

    for epoch in range(start_epoch, cfg.num_epochs):
        epoch_start = time.time()
        train_sampler.set_epoch(epoch)

        train_metrics = train_one_epoch(
            model, train_loader, optimizer, loss_fn, device,
            epoch + 1, cfg.log_interval, cfg.gradient_clip,
        )
        val_metrics = evaluate(model, val_loader, loss_fn, device,
                               forecast_horizon=cfg.forecast_horizon)
        val_loss = val_metrics["loss"]

        # OOD evaluation (does NOT influence selection / early stopping)
        ood_metrics = None
        if ood_loader is not None:
            ood_metrics = evaluate(model, ood_loader, loss_fn, device,
                                   forecast_horizon=cfg.forecast_horizon)

        current_lr = optimizer.param_groups[0]["lr"]

        # ── Epoch display ────────────────────────────────────────────────────
        # Primary metrics: Rank-IC (base-rate-immune) + return-delta vs baseline.
        # Sharpe: approximate annualised L/S on the far head (H=5 cumulative);
        #         optimistic due to overlapping windows — use as direction signal.
        # Hit-rate last (de-emphasised): a persistent drift gives 60-70% with zero edge.
        W = 66

        def _val_block(tag, m):
            nan = float('nan')
            ric_d5  = m.get('rank_ic', nan)       # single 5d head = H-day cumulative target
            t10u    = m.get('top10_minus_universe', nan)
            t10b10  = m.get('top10_minus_bottom10', nan)
            sharpe  = m.get('ls_sharpe', nan)
            hit     = m.get('hit_rate', nan)
            loss    = m.get('loss', nan)
            auc     = m.get('val_auc', nan)       # magnitude exceedance AUC (selection metric)
            lines = [
                f"  [{tag}]",
                f"    val_AUC={auc:.4f}  (>0.50 = lift over trailing-vol baseline)",
                f"    RankIC(H5)={ric_d5:+.4f}",
                f"    top10-universe={t10u:+.3f}%   top10-bot10={t10b10:+.3f}%",
                f"    ~Sharpe(H5)={sharpe:+.2f}   hit={hit:.1%}   loss={loss:.4f}",
            ]
            return "\n".join(lines)

        print(f"\n{'='*W}")
        print(f"  Fold {fold_idx} | Epoch {epoch+1}/{cfg.num_epochs}")
        print(f"{'='*W}")

        # Training loss components — dynamic: all active keys from VectorTrendLoss
        skip = {'total_loss'}
        active_parts = [
            f"{k}={v:.3f}" for k, v in train_metrics.items()
            if k not in skip and isinstance(v, float) and abs(v) > 1e-9 and not math.isnan(v)
        ]
        print(f"  Train loss={train_metrics['total_loss']:.4f}  [{' '.join(active_parts)}]")
        print(f"  LR={current_lr:.2e}")
        print(f"  {'-'*62}")

        print(_val_block("In-Dist  ", val_metrics))
        if ood_metrics is not None:
            print(_val_block("OOD/Def  ", ood_metrics))

        # Build checkpoint state
        state = {
            "epoch": epoch,
            "fold": fold_idx,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_metrics["total_loss"],
            "val_loss": val_loss,
            "best_val_loss": best_val_loss,
            "elapsed_time": time.time() - start_time,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "val_metrics": {k: v for k, v in val_metrics.items()
                            if not hasattr(v, "shape")},  # drop arrays for json/torch safety
        }
        ckpt_mgr.save_checkpoint(state, "latest")

        # TensorBoard scalars
        if writer is not None:
            writer.add_scalar("Loss/train_total", train_metrics["total_loss"], epoch + 1)
            writer.add_scalar("Loss/val_total", val_loss, epoch + 1)
            for k, v in train_metrics.items():
                if k != "total_loss" and isinstance(v, float):
                    writer.add_scalar(f"Train/{k}", v, epoch + 1)
            for k, v in val_metrics.items():
                if isinstance(v, float) and v == v:  # skip NaN
                    writer.add_scalar(f"Val/{k}", v, epoch + 1)
            if ood_metrics is not None:
                for k, v in ood_metrics.items():
                    if isinstance(v, float) and v == v:
                        writer.add_scalar(f"OOD/{k}", v, epoch + 1)

        # Selection (mirror ResilientTrainer)
        if cfg.selection_metric == "val_loss":
            improvement = best_val_loss - val_loss
            improved = improvement > min_delta
            if improved:
                best_val_loss = val_loss
        else:
            score = val_metrics.get(cfg.selection_metric)
            if score is None:
                score = -val_loss
            improvement = score - best_score
            improved = improvement > min_delta
            if improved:
                best_score = score
                best_val_loss = min(best_val_loss, val_loss)

        if improved:
            state["best_val_loss"] = best_val_loss
            state["best_score"] = best_val_loss if cfg.selection_metric == "val_loss" else best_score
            state["selection_metric"] = cfg.selection_metric
            ckpt_mgr.save_checkpoint(state, "best")
            epochs_without_improvement = 0
            print(f"  [BEST] {cfg.selection_metric} improved by {improvement:.6f}")
        else:
            epochs_without_improvement += 1
            print(f"  [PATIENCE] {epochs_without_improvement}/{cfg.patience}")

        ckpt_mgr.save_if_hourly(state)

        if scheduler is not None:
            scheduler.step()

        print(f"  Epoch time: {(time.time()-epoch_start)/60:.1f} min")

        if epochs_without_improvement >= cfg.patience:
            print(f"\n[EARLY STOPPING] fold {fold_idx} at epoch {epoch+1} "
                  f"(best val {best_val_loss:.4f})")
            break

    if writer is not None:
        writer.close()

    return best_val_loss, best_score
