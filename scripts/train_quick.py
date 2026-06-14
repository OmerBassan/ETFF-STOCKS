"""
Quick single-fold trainer — produces checkpoints/best_model.pt for an
end-to-end Phase 6 backtest without the full 5-fold / 100-epoch schedule.

NOT a substitute for full training; it exists to smoke-test the pipeline and
generate a usable (undertrained) checkpoint.

Usage:
    python scripts/train_quick.py [n_epochs] [max_train_batches]
"""

import sys
from pathlib import Path

import torch
import torch.optim as optim

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from model import ETFForecaster
from phase4.loss import VectorTrendLoss
from phase5.config import TrainingConfig
from phase5.dataset import ETFDataset, create_dataloader
from phase5.engine import evaluate, _build_loss_targets


def main():
    n_epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    max_batches = int(sys.argv[2]) if len(sys.argv) > 2 else None

    cfg = TrainingConfig()
    print(f"Device: {cfg.device} | epochs: {n_epochs} | max_train_batches: {max_batches}")

    # Fold 0 only.
    fold = cfg.fold_configs[0]
    import pandas as pd
    data = pd.read_parquet(ROOT / cfg.data_path)
    dates = data.index.get_level_values("Date")

    train_data = data[(dates >= fold["train_start"]) & (dates <= fold["train_end"])]
    val_data = data[(dates >= fold["val_start"]) & (dates <= fold["val_end"])]

    # Mirror the deployed anomaly config: cumulative |deviation| magnitude target.
    ds_kwargs = dict(
        window_size=cfg.window_size,
        forecast_horizon=cfg.forecast_horizon,
        cumulative_target=cfg.cumulative_target,
        target_column=cfg.target_column,
        abs_target=cfg.abs_target,
    )
    train_ds = ETFDataset(train_data, **ds_kwargs)
    val_ds = ETFDataset(val_data, **ds_kwargs)
    print(f"Train windows: {len(train_ds)} | Val windows: {len(val_ds)}")

    train_loader = create_dataloader(train_ds, batch_size=cfg.batch_size, shuffle=False)
    val_loader = create_dataloader(val_ds, batch_size=cfg.batch_size, shuffle=False)

    # Phase B: single-MLP head (n_experts=1) — MoE proved to be clones (A2).
    model = ETFForecaster(
        n_assets=cfg.n_assets, sub_embed_dim=16, spatial_heads=1, temporal_heads=1,
        n_experts=1, expert_hidden=[256, 128], dropout=0.1
    ).to(cfg.device)
    print(f"Parameters: {model.get_num_parameters():,}")

    optimizer = optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    loss_fn = VectorTrendLoss(
        lambda_dist=cfg.lambda_dist,
        lambda_trend=cfg.lambda_trend,
        lambda_hard=cfg.lambda_hard,
        lambda_var=cfg.lambda_ortho,
        lambda_regime=cfg.lambda_regime,
        lambda_diversity=cfg.lambda_diversity,
        lambda_ic=cfg.lambda_ic,
        lambda_rank_ic=cfg.lambda_rank_ic,
        lambda_ccc=cfg.lambda_ccc,
        rank_ic_day=cfg.rank_ic_day,
        rank_ic_tau=cfg.rank_ic_tau,
        abs_target=cfg.abs_target,
    )

    ckpt_dir = ROOT / cfg.checkpoint_dir
    ckpt_dir.mkdir(exist_ok=True)
    # Select on val_auc (maximize) for consistency with main_train / the resilient trainer.
    # Falls back to -val_loss only if val_auc is missing/NaN.
    best_auc = -float("inf")

    for epoch in range(1, n_epochs + 1):
        model.train()
        running = 0.0
        for bidx, (feats, mask, sigma_gate, sigma_loss, hurst, targets) in enumerate(train_loader):
            if max_batches and bidx >= max_batches:
                break
            feats, mask = feats.to(cfg.device), mask.to(cfg.device)
            sigma_gate, sigma_loss = sigma_gate.to(cfg.device), sigma_loss.to(cfg.device)
            hurst, targets = hurst.to(cfg.device), targets.to(cfg.device)

            preds, gate, _, expert_preds = model(
                feats, mask, sigma_loss, hurst=hurst, training=True, sigma_gate=sigma_gate
            )
            pred_for_loss, target_z = _build_loss_targets(preds, targets, sigma_loss)
            loss, _ = loss_fn(pred_for_loss, target_z, gate_probs=gate,
                              all_expert_preds=expert_preds, sigma=sigma_loss)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip)
            optimizer.step()
            running += loss.item()
            if (bidx + 1) % 10 == 0:
                print(f"  epoch {epoch} batch {bidx+1} loss {running/(bidx+1):.4f}")

        val = evaluate(model, val_loader, loss_fn, cfg.device,
                       forecast_horizon=cfg.forecast_horizon)
        score = val.get("val_auc")
        if score is None or (isinstance(score, float) and score != score):
            score = -val["loss"]   # fallback (still higher-is-better)
        print(f"Epoch {epoch}: train {running/max(1,bidx+1):.4f} | val_auc {val.get('val_auc', float('nan')):.4f} "
              f"| val {val['loss']:.4f} | hit {val['hit_rate']:.3f}")

        if score > best_auc + cfg.min_delta:
            best_auc = score
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                        "val_loss": val["loss"], "best_score": best_auc,
                        "selection_metric": cfg.selection_metric, "val_metrics": val},
                       ckpt_dir / "best_model.pt")
            print(f"  [SAVED] {ckpt_dir / 'best_model.pt'} (val_auc={val.get('val_auc', float('nan')):.4f})")

    print("Done.")


if __name__ == "__main__":
    main()
