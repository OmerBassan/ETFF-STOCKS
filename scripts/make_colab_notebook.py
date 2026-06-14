"""
DEPRECATED — do NOT run this script. The notebook at notebooks/train_colab.ipynb
is now hand-maintained (multi-sector path, sequential bootstrap, correct loss λs).
Running this generator would OVERWRITE the notebook with a stale single-sector
version that is missing the IMPROVEMENT_PLAN Step 2 fixes (audit C1/C2, 2026-06-12).

If you need to regenerate the notebook, update this script first to match the
hand-maintained version, then remove this guard.
"""
raise RuntimeError(
    "make_colab_notebook.py is deprecated and would overwrite the fixed "
    "notebooks/train_colab.ipynb with a stale single-sector build. "
    "Read the docstring before proceeding."
)

# ---- original generator preserved below for reference ----
if False:

import json
import uuid
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "notebooks" / "train_colab.ipynb"


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": uuid.uuid4().hex[:12],
        "metadata": {},
        "source": _lines(text),
    }


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "id": uuid.uuid4().hex[:12],
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": _lines(text),
    }


def _lines(text: str):
    """Split a block into newline-terminated lines (nbformat source format)."""
    text = text.strip("\n")
    lines = text.split("\n")
    return [ln + "\n" for ln in lines[:-1]] + [lines[-1]]


cells = []

# ── 0. Title ────────────────────────────────────────────────────────────────
cells.append(md(r"""
# ETF Forecaster — M4 GPU Training (Spread-Residual / Eigen-Factor)

Walk-forward training of the **Regime-Aware MoE Transformer** on **factor-residual**
targets (Avellaneda–Lee). The residual is computed by the Phase-2 engine as
**SPY + RMT-cleaned PCA eigenportfolios** (`factor_method="eigen"`).

**This notebook trains; it does not recompute features.** It consumes the
already-regenerated `Processed_Features.parquet` (13 columns incl.
`Residual*`, `Shock_Resid`).

**Model contract (post-refactor):**
- **5 input channels:** `[Wavelet_Trend, Wavelet_Medium, Wavelet_Short, Volume, Residual_Normalized]`
- **Dual sigma:** raw `Sigma` → MoE/HMM gate (regime); `Residual_Sigma` → loss/rescale
- **Targets:** future residuals (z-scored by residual σ)
- **Resilient:** 3-tier Drive checkpointing (latest / best / hourly) + auto-resume

**Run order:** Phase 1 → Phase 2 (eigen residuals) → **this notebook (M4)** →
download `best_model.pt` → `python -m src.phase6.main_backtest --infer` (M5).
"""))

# ── 1. Prerequisites ────────────────────────────────────────────────────────
cells.append(md(r"""
## 1 · Prerequisites — what must already be on Google Drive

Place the project on Drive under **`MyDrive/ETF_FORECASTER/`** like so:

```
MyDrive/ETF_FORECASTER/
├── code/
│   └── src/                         ← the repo's src/ (model.py, phase2..6, colab_utils)
└── data/
    └── output/
        └── Processed_Features.parquet   ← the EIGEN-regenerated file (python -m src.phase2.main)
```

> ⚠️ Make sure `Processed_Features.parquet` is the **eigen** build (run
> `python -m src.phase2.main` locally with `factor_method="eigen"`). An old
> 4-channel / raw-return file will not match the 5-channel model.

The optional **one-time upload** cell below can push a local zip of `src/` and the
parquet to Drive if you prefer not to use the Drive web UI.
"""))

# ── 2. Runtime check ────────────────────────────────────────────────────────
cells.append(md("## 2 · Runtime & GPU"))
cells.append(code(r"""
# Confirm a GPU runtime (Runtime → Change runtime type → GPU).
!nvidia-smi
import torch
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
"""))

cells.append(code(r"""
# Training-time deps not guaranteed on the Colab base image.
# (Wavelets/Hurst are PRECOMPUTED in the parquet, so PyWavelets is only needed if
#  you ever recompute features here — installed anyway for safety.)
!pip -q install pyarrow hmmlearn PyWavelets
"""))

# ── 3. Mount Drive + paths ──────────────────────────────────────────────────
cells.append(md("## 3 · Mount Drive and wire `sys.path`"))
cells.append(code(r"""
from google.colab import drive
drive.mount('/content/drive')
"""))

cells.append(code(r"""
import sys
from pathlib import Path

PROJECT_NAME = "ETF_FORECASTER"
PROJECT_ROOT = Path("/content/drive/MyDrive") / PROJECT_NAME
CODE_ROOT    = PROJECT_ROOT / "code"          # contains src/
SRC_ROOT     = CODE_ROOT / "src"

# Two entries are required:
#   CODE_ROOT  → enables `import src.phase5.metrics` (used inside ResilientTrainer)
#   SRC_ROOT   → enables `from model import ...`, `from phase4...`, `import colab_utils...`
for p in (str(CODE_ROOT), str(SRC_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

DATA_PARQUET = PROJECT_ROOT / "data" / "output" / "Processed_Features.parquet"

print("PROJECT_ROOT:", PROJECT_ROOT)
ok = True
for label, path in [("code/src", SRC_ROOT), ("model.py", SRC_ROOT / "model.py"),
                    ("colab_utils", SRC_ROOT / "colab_utils"),
                    ("Processed_Features.parquet", DATA_PARQUET)]:
    exists = path.exists()
    ok = ok and exists
    print(f"  [{'OK ' if exists else 'MISSING'}] {label}: {path}")
assert ok, "Upload the missing items to Drive (see §1) before continuing."
"""))

# ── 3b. Optional one-time upload ────────────────────────────────────────────
cells.append(md(r"""
### 3b · (Optional) one-time upload from a local zip

Skip if you already populated Drive. Otherwise zip your repo's `src/` →
`src.zip` locally and have `Processed_Features.parquet` ready, then run this and
pick both files.
"""))
cells.append(code(r"""
# from google.colab import files
# import zipfile, shutil
#
# (CODE_ROOT).mkdir(parents=True, exist_ok=True)
# (PROJECT_ROOT / "data" / "output").mkdir(parents=True, exist_ok=True)
#
# print("Upload src.zip (zip of the repo's src/ folder):")
# up = files.upload()
# for name in up:
#     if name.endswith(".zip"):
#         with zipfile.ZipFile(name) as z:
#             z.extractall(CODE_ROOT)          # → code/src/...
#         print("extracted", name, "→", CODE_ROOT)
#
# print("Upload Processed_Features.parquet:")
# up = files.upload()
# for name in up:
#     if name.endswith(".parquet"):
#         shutil.move(name, str(DATA_PARQUET))
#         print("moved", name, "→", DATA_PARQUET)
"""))

# ── 4. Data sanity ──────────────────────────────────────────────────────────
cells.append(md("## 4 · Data sanity — confirm the eigen residual build"))
cells.append(code(r"""
import pandas as pd
df = pd.read_parquet(DATA_PARQUET)
need = ["Wavelet_Trend_Norm", "Wavelet_Medium_Norm", "Wavelet_Short_Norm",
        "Volume_Normalized", "Residual_Normalized", "Residual", "Residual_Sigma",
        "Sigma", "Mask", "Hurst", "Return"]
missing = [c for c in need if c not in df.columns]
assert not missing, f"Parquet missing required columns: {missing}"

n_dates = df.index.get_level_values("Date").nunique()
n_tk    = df.index.get_level_values("Ticker").nunique()
shock   = float(df["Shock_Resid"].mean()) if "Shock_Resid" in df else float("nan")
print(f"rows={len(df):,}  dates={n_dates:,}  tickers={n_tk}")
print(f"Residual_Normalized range: [{df['Residual_Normalized'].min():.2f}, {df['Residual_Normalized'].max():.2f}]")
print(f"Residual_Sigma > 0 always: {bool((df['Residual_Sigma'] > 0).all())}")
print(f">2σ residual-shock rate: {100*shock:.2f}%   (expect ~8–9% for the eigen build)")
"""))

# ── 5. Imports + Drive manager ──────────────────────────────────────────────
cells.append(md("## 5 · Imports, config, Drive manager"))
cells.append(code(r"""
import torch
import pandas as pd          # used for the purge/embargo train_end trim
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

from phase5.config import TrainingConfig
from phase5.dataset import create_dataloader
from model import ETFForecaster
from phase4.loss import VectorTrendLoss
from colab_utils.drive_manager import DriveManager
from colab_utils.checkpoint_manager import CheckpointManager
from colab_utils.resilient_trainer import ResilientTrainer
from colab_utils.drive_dataset import DriveETFDataset

cfg = TrainingConfig()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# DriveManager points at MyDrive/ETF_FORECASTER and reads
# data/output/Processed_Features.parquet + caches under cache/processed_tensors.
dm = DriveManager(project_name=PROJECT_NAME)
dm.ensure_structure()

print("Device:", DEVICE)
print("Epochs:", cfg.num_epochs, "| batch:", cfg.batch_size, "| LR:", cfg.learning_rate,
      "| patience:", cfg.patience)
print("Window/horizon:", cfg.window_size, "/", cfg.forecast_horizon, "| n_assets:", cfg.n_assets)
print(f"Folds: {len(cfg.fold_configs)}")
for i, f in enumerate(cfg.fold_configs):
    print(f"  fold {i}: train {f['train_start']}..{f['train_end']}  |  val {f['val_start']}..{f['val_end']}")
"""))

# ── 5b. Optional cache reset ────────────────────────────────────────────────
cells.append(md(r"""
### 5b · (Optional) clear stale tensor cache

`DriveETFDataset` auto-reprocesses caches that predate the residual fields, but if
you regenerated the parquet you can force a clean rebuild here.
"""))
cells.append(code(r"""
CLEAR_CACHE = False  # set True to wipe cache/processed_tensors before training
if CLEAR_CACHE:
    import shutil
    cache_dir = dm.get_path("cache/processed_tensors")
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
        print("cleared", cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
"""))

# ── 6. Walk-forward training ────────────────────────────────────────────────
cells.append(md(r"""
## 6 · Walk-forward training (resilient, auto-resume)

Each fold trains a **fresh** model (no leakage across folds) and checkpoints to
`checkpoints/fold{i}/` on Drive. If the runtime disconnects, just re-run this
cell — it resumes every fold from its `latest.pt`.

Set `ONLY_LAST_FOLD = True` to train only the final fold (val = most recent year),
which is the model the Phase-6 backtest will use.
"""))
cells.append(code(r"""
ONLY_LAST_FOLD = False   # True → train just the final fold (fastest path to a backtest model)

# Tag for this run's per-epoch metrics log. Bump it per experiment (e.g. "causal_v1",
# "causal_diversity") so each run gets its own results/<tag>/metrics.csv to compare.
RUN_TAG = "causal_v1"

fold_items = list(enumerate(cfg.fold_configs))
if ONLY_LAST_FOLD:
    fold_items = fold_items[-1:]

for fold_idx, fold in fold_items:
    fc = {**fold, "fold_idx": fold_idx}
    # Phase-0 purge/embargo: trim the LAST `embargo_days` trading days off train_end
    # so no 180-day input / 5-day target window straddles the train→val boundary.
    # DriveETFDataset's cache key encodes the date range, so this gets its own cache.
    if getattr(cfg, "use_purged_splitter", False):
        purged_end = (pd.Timestamp(fc["train_end"]) - pd.tseries.offsets.BDay(cfg.embargo_days)).strftime("%Y-%m-%d")
        print(f"  purge: train_end {fc['train_end']} -> {purged_end} (embargo {cfg.embargo_days} BDays)")
        fc = {**fc, "train_end": purged_end}
    print("\n" + "#" * 70)
    print(f"# FOLD {fold_idx}  train {fc['train_start']}..{fc['train_end']}  "
          f"val {fc['val_start']}..{fc['val_end']}")
    print("#" * 70)

    train_ds = DriveETFDataset(dm, fc, is_train=True,
                               window_size=cfg.window_size,
                               forecast_horizon=cfg.forecast_horizon, use_cache=True)
    val_ds   = DriveETFDataset(dm, fc, is_train=False,
                               window_size=cfg.window_size,
                               forecast_horizon=cfg.forecast_horizon, use_cache=True)
    print(f"train windows: {len(train_ds)} | val windows: {len(val_ds)} "
          f"| assets: {train_ds.n_assets}")
    if train_ds.n_assets != val_ds.n_assets:
        print(f"  ⚠️ train/val asset counts differ ({train_ds.n_assets} vs {val_ds.n_assets})")

    train_loader = create_dataloader(train_ds, batch_size=cfg.batch_size, shuffle=False)
    val_loader   = create_dataloader(val_ds, batch_size=cfg.batch_size, shuffle=False)

    model = ETFForecaster(n_assets=cfg.n_assets).to(DEVICE)   # 5-channel default
    optimizer = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    # LR floor (eta_min) + longer first cycle (T_0) — see TRAINING_PAINPOINTS.md (fold 4 LR collapse).
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=cfg.lr_T_0, T_mult=cfg.lr_T_mult, eta_min=cfg.lr_eta_min)
    # AUDIT C2: lambda_dist / lambda_ccc / lambda_trend / lambda_regime MUST be passed
    # explicitly — omitting them falls back to the pre-pivot constructor defaults
    # (dist=1.0, ccc=1.0), silently recreating the Huber<->CCC gradient war.
    criterion = VectorTrendLoss(lambda_dist=cfg.lambda_dist, lambda_ccc=cfg.lambda_ccc,
                                lambda_trend=cfg.lambda_trend, lambda_regime=cfg.lambda_regime,
                                lambda_hard=cfg.lambda_hard, lambda_var=cfg.lambda_ortho,
                                lambda_diversity=cfg.lambda_diversity, lambda_ic=cfg.lambda_ic,
                                lambda_rank_ic=cfg.lambda_rank_ic, rank_ic_day=cfg.rank_ic_day,
                                rank_ic_tau=cfg.rank_ic_tau, abs_target=cfg.abs_target)

    ckpt_mgr = CheckpointManager(dm, fold_idx)
    trainer  = ResilientTrainer(model, optimizer, criterion, ckpt_mgr, DEVICE,
                                patience=cfg.patience, min_delta=0.01, scheduler=scheduler,
                                selection_metric=cfg.selection_metric,
                                metrics_csv=dm.get_path(f"results/{RUN_TAG}/metrics.csv"),
                                run_tag=RUN_TAG)

    # Warm-start from the previous fold's best.pt when beginning this fold fresh.
    # This preserves the feature manifold learned by fold N-1 instead of discarding
    # it via random re-init — fold 0 is the only fold with a strong Rank-IC signal,
    # so later folds benefit from inheriting its encoder weights. The subsequent
    # auto-resume block overwrites these weights when resuming a mid-fold interruption
    # (latest.pt exists), which is correct: the warm-start already happened that session.
    if fold_idx > 0:
        prev_best_path = dm.get_path(f"checkpoints/fold{fold_idx - 1}/best.pt")
        if prev_best_path.exists():
            prev_ckpt = torch.load(prev_best_path, map_location=DEVICE, weights_only=False)
            model.load_state_dict(prev_ckpt["model_state_dict"])
            print(f"↳ Warm-start fold {fold_idx} from fold {fold_idx - 1} best.pt "
                  f"(epoch {prev_ckpt.get('epoch', '?')}, "
                  f"val {prev_ckpt.get('val_loss', float('nan')):.4f})")
        else:
            print(f"  ⚠️ No fold {fold_idx - 1} best.pt found — fold {fold_idx} starts from scratch")

    # Auto-resume from the fold's latest checkpoint, if any.
    start_epoch = 0
    latest = ckpt_mgr.load_latest()
    if latest is not None:
        model.load_state_dict(latest["model_state_dict"])
        optimizer.load_state_dict(latest["optimizer_state_dict"])
        trainer.best_val_loss = latest.get("best_val_loss", float("inf"))
        trainer.best_score = latest.get("best_score", trainer.best_score)
        start_epoch = latest["epoch"] + 1
        print(f"↻ Resuming fold {fold_idx} from epoch {start_epoch} "
              f"(best val {trainer.best_val_loss:.4f})")

    trainer.train_fold(train_loader, val_loader,
                       num_epochs=cfg.num_epochs, start_epoch=start_epoch)
    print(f"✓ Fold {fold_idx} done. Best val loss: {trainer.best_val_loss:.4f}")
"""))

# ── 7. Export best checkpoint ───────────────────────────────────────────────
cells.append(md(r"""
## 7 · Export `best_model.pt` for the Phase-6 backtest

Phase 6 loads `checkpoints/best_model.pt`. The deployment model is the **last
fold** (validated on the most recent year, which is the backtest window). This
copies that fold's `best.pt` to `checkpoints/best_model.pt` on Drive and offers a
local download.
"""))
cells.append(code(r"""
import shutil

DEPLOY_FOLD = len(cfg.fold_configs) - 1     # last fold = most recent validation year
src_best = dm.get_path(f"checkpoints/fold{DEPLOY_FOLD}/best.pt")
dst_best = dm.get_path("checkpoints/best_model.pt")

assert src_best.exists(), f"No best.pt for fold {DEPLOY_FOLD} at {src_best} — train it first."
shutil.copy2(src_best, dst_best)
ck = torch.load(dst_best, map_location="cpu", weights_only=False)
print(f"✓ Exported fold {DEPLOY_FOLD} → {dst_best}")
print(f"  epoch={ck.get('epoch')}  val_loss={ck.get('val_loss')}")

try:
    from google.colab import files
    files.download(str(dst_best))
except Exception as e:
    print("(skip auto-download:", e, ")  — grab it from Drive:", dst_best)
"""))

# ── 8. Next steps ───────────────────────────────────────────────────────────
cells.append(md(r"""
## 8 · After training → Phase 6 (M5)

1. Put the downloaded `best_model.pt` at `checkpoints/best_model.pt` in your local repo.
2. Run the residual-StatArb backtest:
   ```bash
   python -m src.phase6.main_backtest --infer
   ```
   It scores Sharpe (>1.5 target), market-neutral Beta (≈0), and beats the naive
   **residual**-reversion baseline. SPY is excluded from the tradeable book.
3. **M5 ablation:** re-run Phase 2 with `factor_method` ∈ `market` / `asset_class`
   / `eigen` (and sweep `max_factors`) to compare factor definitions.

**Recovery:** if Colab disconnects mid-fold, just re-run §6 — each fold resumes
from its `latest.pt` on Drive.
"""))

nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "toc_visible": True},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print(f"Wrote {OUT}  ({len(cells)} cells)")
