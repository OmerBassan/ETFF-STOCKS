"""
Resume multi-sector FOLD 4 (the last fold / deployment model) on CPU.

Why this exists: the Colab notebook (notebooks/train_colab.ipynb) drives training
through colab_utils.multisector_colab, but its DriveManager imports google.colab,
so the notebook cannot run on a local PC. This script reproduces the notebook's
EXACT fold-4 setup (same model constructor, optimizer, scheduler, loss, sampler)
and resumes from the uploaded checkpoints on CPU.

Resume contract (mirrors the notebook, with one fix):
  - model + optimizer state loaded from checkpoints/fold4/latest.pt (epoch 26)
  - start_epoch = latest.epoch + 1 = 27
  - best_score / best_val_loss seeded from checkpoints/fold4/best.pt
    (FIX: latest.pt has no 'best_score'; the notebook would reset it to -inf and
     clobber the good best.pt on the first resumed epoch)
  - LR scheduler fast-forwarded start_epoch steps so the cosine/warmup schedule
    continues from where the GPU run left off instead of restarting.

Every epoch writes checkpoints/fold4/latest.pt, so it is safe to Ctrl+C at any
time and re-run this script to continue.

Env knobs:
  MAX_EPOCHS=<int>   cap total epochs (default = cfg.num_epochs = 100). Useful to
                     bound CPU time, e.g. MAX_EPOCHS=35.
"""

import os
import shutil
import sys
from pathlib import Path

# The Colab trainer/checkpoint code prints ✓/🏆/💾/⏳. On Windows the default
# console/locale encoding (e.g. cp1255) can't encode these and crashes mid-save
# when stdout is redirected to a file. Force UTF-8 so those prints never abort a run.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

import torch

# --- Path wiring (mirror the notebook: CODE_ROOT for `import src.*`, SRC_ROOT for `from model import`) ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
for p in (str(PROJECT_ROOT), str(SRC_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from phase5.config import TrainingConfig
from model import ETFForecaster
from phase4.loss import VectorTrendLoss
from colab_utils.checkpoint_manager import CheckpointManager
from colab_utils.multisector_colab import (
    build_one_multisector_fold,
    train_multisector_fold,
    make_optimizer_scheduler,
)

FOLD_IDX = 4                      # last fold, val 2025 = deployment model
DEVICE = "cpu"


class LocalDriveManager:
    """Minimal stand-in for colab_utils.DriveManager backed by the local repo.

    CheckpointManager and multisector_colab only use .get_path() and .save_json();
    we implement just those, rooted at the project directory.
    """

    def __init__(self, project_root: Path):
        self.project_root = Path(project_root)

    def get_path(self, relative_path):
        return self.project_root / relative_path

    def ensure_structure(self):
        for d in ("data/output", "checkpoints", "logs"):
            (self.project_root / d).mkdir(parents=True, exist_ok=True)

    def save_json(self, data, relative_path):
        import json
        path = self.get_path(relative_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f, indent=2)


def _seed_fold_checkpoints(fold_dir: Path):
    """Copy the uploaded flat checkpoints/{best,latest}.pt into checkpoints/fold4/.

    CheckpointManager reads/writes checkpoints/fold{idx}/{latest,best}.pt. The user
    uploaded them at the flat checkpoints/ root. Copy (don't move) so the originals
    are preserved. Only seeds files that don't already exist in the fold dir.
    """
    fold_dir.mkdir(parents=True, exist_ok=True)
    flat = fold_dir.parent
    for name in ("latest.pt", "best.pt"):
        dst = fold_dir / name
        src = flat / name
        if not dst.exists() and src.exists():
            shutil.copy2(src, dst)
            print(f"  seeded {dst}  (from {src})")


def main():
    torch.manual_seed(42)
    cfg = TrainingConfig()

    # --- Multi-sector config: identical to notebook cell §6 ---
    cfg.multi_sector_paths = {
        "semiconductors": "data/output/Processed_Features_semiconductors.parquet",
        "grid":           "data/output/Processed_Features_grid.parquet",
        "regional_banks": "data/output/Processed_Features_regional_banks.parquet",
        "utilities":      "data/output/Processed_Features_utilities.parquet",
    }
    cfg.ood_data_path = "data/output/Processed_Features_defense.parquet"
    cfg.n_max_multi = 57
    cfg.n_assets = cfg.n_max_multi
    cfg.device = DEVICE

    max_epochs = int(os.environ.get("MAX_EPOCHS", cfg.num_epochs))
    cfg.num_epochs = max_epochs

    # Config sanity (subset of the notebook asserts that matter for parity)
    assert cfg.forecast_horizon == 5, cfg.forecast_horizon
    assert cfg.cumulative_target is True
    assert cfg.selection_metric == "rank_ic_day5", cfg.selection_metric
    assert cfg.target_column == "Hedged_Return", cfg.target_column
    assert cfg.lambda_rank_ic == 1.5 and cfg.lambda_dist == 0.1 and cfg.lambda_ccc == 0.3

    print("=" * 66)
    print(f"  RESUME FOLD {FOLD_IDX} ON CPU")
    print("=" * 66)
    print(f"  Device       : {DEVICE}  (threads={torch.get_num_threads()})")
    print(f"  Horizon      : {cfg.forecast_horizon}d  cumulative={cfg.cumulative_target}")
    print(f"  Sectors      : {list(cfg.multi_sector_paths.keys())}")
    print(f"  Selection    : {cfg.selection_metric} (higher better)")
    print(f"  Patience     : {cfg.patience} | num_epochs cap: {cfg.num_epochs}")
    print("=" * 66)

    dm = LocalDriveManager(PROJECT_ROOT)
    dm.ensure_structure()

    fold_dir = dm.get_path(f"checkpoints/fold{FOLD_IDX}")
    _seed_fold_checkpoints(fold_dir)

    # --- Build fold 4 datasets (memory-friendly single-fold build) ---
    print("\nBuilding fold 4 datasets (this reads all 4 sector parquets + OOD)...")
    fold = build_one_multisector_fold(dm, cfg, FOLD_IDX)

    # --- Model: EXACT notebook constructor (n_experts=1 single-MLP head, dropout default) ---
    model = ETFForecaster(
        n_assets=cfg.n_max_multi,
        sub_embed_dim=16,
        n_input_features=6,
        n_experts=1,
    ).to(DEVICE)
    assert model.pred_n_future == 1, model.pred_n_future

    optimizer, scheduler = make_optimizer_scheduler(model, cfg)

    criterion = VectorTrendLoss(
        lambda_dist=cfg.lambda_dist, lambda_ccc=cfg.lambda_ccc,
        lambda_trend=cfg.lambda_trend, lambda_regime=cfg.lambda_regime,
        lambda_hard=cfg.lambda_hard, lambda_var=cfg.lambda_ortho,
        lambda_diversity=cfg.lambda_diversity, lambda_ic=cfg.lambda_ic,
        lambda_rank_ic=cfg.lambda_rank_ic, rank_ic_day=cfg.rank_ic_day,
        rank_ic_tau=cfg.rank_ic_tau, abs_target=cfg.abs_target,
    )

    ckpt_mgr = CheckpointManager(dm, FOLD_IDX)

    # --- Resume state ---
    # Load directly with map_location="cpu": the checkpoints were saved on CUDA and
    # CheckpointManager.load_* uses a bare torch.load that fails on a CPU-only box.
    latest_path = fold_dir / "latest.pt"
    if not latest_path.exists():
        raise FileNotFoundError(f"No latest.pt in {fold_dir} — nothing to resume.")
    latest = torch.load(latest_path, map_location="cpu", weights_only=False)
    model.load_state_dict(latest["model_state_dict"])
    optimizer.load_state_dict(latest["optimizer_state_dict"])
    start_epoch = latest["epoch"] + 1
    best_val_loss = latest.get("best_val_loss", float("inf"))

    # FIX: seed best_score from best.pt (latest.pt lacks it). Without this the
    # first resumed epoch always "improves" over -inf and clobbers best.pt.
    best_path = fold_dir / "best.pt"
    best = torch.load(best_path, map_location="cpu", weights_only=False) if best_path.exists() else None
    best_score = None
    if best is not None:
        best_score = best.get("best_score")
        best_val_loss = min(best_val_loss, best.get("best_val_loss", best_val_loss))
    print(f"\n  Resuming at epoch {start_epoch}")
    print(f"  best_score (rank_ic_day5) = {best_score}")
    print(f"  best_val_loss             = {best_val_loss:.6f}")

    if start_epoch >= cfg.num_epochs:
        print(f"\n  start_epoch ({start_epoch}) >= num_epochs ({cfg.num_epochs}); "
              f"raise MAX_EPOCHS to train further. Nothing to do.")
        return

    # Fast-forward the LR scheduler so the schedule continues from epoch `start_epoch`
    # rather than restarting at step 0 (the notebook does not persist scheduler state).
    for _ in range(start_epoch):
        scheduler.step()
    print(f"  LR after fast-forward     = {optimizer.param_groups[0]['lr']:.2e}")

    # --- Train ---
    bvl, bs = train_multisector_fold(
        model, fold, cfg, DEVICE, optimizer, criterion, ckpt_mgr,
        scheduler=scheduler, start_epoch=start_epoch,
        best_val_loss=best_val_loss, best_score=best_score, min_delta=cfg.min_delta,
    )
    print("\n" + "=" * 66)
    print(f"  FOLD {FOLD_IDX} DONE.  best_val_loss={bvl:.4f}  best_score={bs}")
    print(f"  best checkpoint: {fold_dir / 'best.pt'}")
    print("=" * 66)


if __name__ == "__main__":
    main()
