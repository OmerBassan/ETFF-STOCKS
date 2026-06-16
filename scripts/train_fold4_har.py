"""
Time-boxed transformer retry: retrain ONLY fold 4 (train<=2024 purged, val 2025) on the
VolFwd target WITH the 3 HAR realized-vol input channels (9 input features total).
Faithfully mirrors main_train's single-fold loop (AdamW, no scheduler, select on val_auc,
patience/min_delta from config). Saves checkpoints/fold4_har_best.pt.
"""
import os
os.environ["TQDM_DISABLE"] = "1"
import sys
import pandas as pd
import torch
import torch.optim as optim

sys.path.insert(0, "src")
from model import ETFForecaster
from phase4.loss import VectorTrendLoss
from phase5.config import TrainingConfig
from phase5.dataset import ETFDataset, create_dataloader
from phase5.engine import train_one_epoch, evaluate

HAR = ("HARv5_Norm", "HARv20_Norm", "HARv60_Norm")
N_FEAT = 6 + len(HAR)
cfg = TrainingConfig()
path = f"data/output/Processed_Features_{cfg.sector_name}.parquet"
data = pd.read_parquet(path)
n = data.index.get_level_values("Ticker").nunique()

# fold 4 (index 4): train 2016->2024 (purged), val 2025
fc = cfg.fold_configs[4]
all_dates = data.index.get_level_values("Date").unique().sort_values()
val_start = pd.Timestamp(fc["val_start"])
prior = all_dates[all_dates < val_start]
purged_end = prior[-(cfg.embargo_days + 1)]
d = data.index.get_level_values("Date")
train_data = data[(d >= pd.Timestamp(fc["train_start"])) & (d <= purged_end)]
val_data = data[(d >= val_start) & (d <= pd.Timestamp(fc["val_end"]))]


def mk(dd):
    return ETFDataset(dd, window_size=cfg.window_size, forecast_horizon=cfg.forecast_horizon,
                      n_max=n, cumulative_target=cfg.cumulative_target,
                      target_column=cfg.target_column, abs_target=cfg.abs_target,
                      extra_feature_cols=HAR)


trl = create_dataloader(mk(train_data), batch_size=cfg.batch_size)
val = create_dataloader(mk(val_data), batch_size=cfg.batch_size)
print(f"fold4 HAR retry | train windows {len(trl.dataset)} val {len(val.dataset)} | "
      f"n_feat={N_FEAT} target={cfg.target_column}")

torch.manual_seed(42)
model = ETFForecaster(n_assets=n, sub_embed_dim=16, n_input_features=N_FEAT, spatial_heads=1,
                      temporal_heads=1, n_experts=4, expert_hidden=[256, 128], dropout=0.1)
opt = optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
lf = VectorTrendLoss(lambda_dist=cfg.lambda_dist, lambda_hard=cfg.lambda_hard,
                     lambda_rank_ic=cfg.lambda_rank_ic, lambda_ccc=cfg.lambda_ccc,
                     rank_ic_day=cfg.rank_ic_day, rank_ic_tau=cfg.rank_ic_tau,
                     abs_target=cfg.abs_target)

best, best_ep, patience = -1e9, 0, 0
for ep in range(1, cfg.num_epochs + 1):
    tm = train_one_epoch(model, trl, opt, lf, "cpu", ep, 10_000, cfg.gradient_clip)
    vm = evaluate(model, val, lf, "cpu", forecast_horizon=cfg.forecast_horizon)
    score = vm["val_auc"] if vm["val_auc"] == vm["val_auc"] else -vm["loss"]
    flag = ""
    if score > best + cfg.min_delta:
        best, best_ep, patience = score, ep, 0
        torch.save({"epoch": ep, "model_state_dict": model.state_dict(),
                    "best_score": best, "selection_metric": "val_auc",
                    "n_input_features": N_FEAT, "val_metrics": vm},
                   "checkpoints/fold4_har_best.pt")
        flag = " [SAVED]"
    else:
        patience += 1
    print(f"ep{ep:3d} val_auc={vm['val_auc']:.4f} rank_ic={vm['rank_ic']:.4f} "
          f"loss={vm['loss']:.3f}{flag}")
    if patience >= cfg.patience:
        print(f"early stop @ {ep} (best val_auc={best:.4f} @ ep{best_ep})")
        break
print(f"DONE best val_auc={best:.4f} @ ep{best_ep}")
