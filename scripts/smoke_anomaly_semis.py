"""
CPU smoke for the Anomaly Hybrid Loss on Semiconductors (transductive single-sector).
Bounded run (few epochs, capped batches) to validate gradient health + val_auc lift
BEFORE committing Colab GPU time. NOT a substitute for the full GPU PoC.

Watches: train loss components, gradient norm, and per-epoch val_auc (already
sigma-cancelled => >0.50 means skill ABOVE the trailing-vol baseline).
"""
import sys
from pathlib import Path
import numpy as np
import torch
import torch.optim as optim

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from model import ETFForecaster
from phase4.loss import VectorTrendLoss
from phase5.config import TrainingConfig
from phase5.dataset import ETFDataset, create_dataloader
from phase5.engine import evaluate, _build_loss_targets

N_EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 8
MAX_BATCHES = int(sys.argv[2]) if len(sys.argv) > 2 else 60
FOLD_IDX = int(sys.argv[3]) if len(sys.argv) > 3 else 0

cfg = TrainingConfig()
torch.manual_seed(0); np.random.seed(0)
import pandas as pd
path = ROOT / "data/output/Processed_Features_semiconductors.parquet"
data = pd.read_parquet(path)
dates = data.index.get_level_values("Date")
n_assets = int(data.index.get_level_values("Ticker").nunique())

fold = cfg.fold_configs[FOLD_IDX]   # fold 0 = val 2021 (calm); fold 4 = val 2025 (high-disp)
tr = data[(dates >= fold["train_start"]) & (dates <= fold["train_end"])]
va = data[(dates >= fold["val_start"]) & (dates <= fold["val_end"])]

ds_kwargs = dict(window_size=cfg.window_size, forecast_horizon=cfg.forecast_horizon,
                 cumulative_target=cfg.cumulative_target, target_column=cfg.target_column,
                 abs_target=cfg.abs_target)
train_ds = ETFDataset(tr, **ds_kwargs)
val_ds = ETFDataset(va, **ds_kwargs)
train_loader = create_dataloader(train_ds, batch_size=cfg.batch_size, shuffle=False)
val_loader = create_dataloader(val_ds, batch_size=cfg.batch_size, shuffle=False)
print(f"FOLD {FOLD_IDX}: train {fold['train_start']}..{fold['train_end']} | val {fold['val_start']}..{fold['val_end']}")
print(f"semis tickers={n_assets} | train windows={len(train_ds)} val windows={len(val_ds)} "
      f"| target={cfg.target_column} abs={cfg.abs_target} sel={cfg.selection_metric}")

model = ETFForecaster(n_assets=n_assets, sub_embed_dim=16, n_input_features=6,
                      spatial_heads=1, temporal_heads=1, n_experts=1,
                      expert_hidden=[256, 128], dropout=0.1).to(cfg.device)
opt = optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
loss_fn = VectorTrendLoss(lambda_bce=1.0, lambda_rank=1.0, lambda_hard=cfg.lambda_hard,
                          pos_weight=10.0, bce_threshold=1.5, rank_top_frac=0.5,
                          rank_margin=0.5, abs_target=cfg.abs_target)

higher_is_better = True   # val_auc
best_auc = -float("inf"); best_epoch = 0
print(f"params={model.get_num_parameters():,} | epochs={N_EPOCHS} max_batches={MAX_BATCHES}\n")

for epoch in range(1, N_EPOCHS + 1):
    model.train()
    run = {}; gnorm_acc = 0.0; nb = 0
    for bidx, batch in enumerate(train_loader):
        if bidx >= MAX_BATCHES:
            break
        feats, mask, sig_g, sig_l, hurst, targets = [b.to(cfg.device) for b in batch[:6]]
        preds, gate, _, exp = model(feats, mask, sig_l, hurst=hurst, training=True, sigma_gate=sig_g)
        pfl, tz = _build_loss_targets(preds, targets, sig_l)
        loss, d = loss_fn(pfl, tz, gate_probs=gate, all_expert_preds=exp, sigma=sig_l)
        opt.zero_grad(); loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip)
        opt.step()
        gnorm_acc += float(gnorm); nb += 1
        for k, v in d.items():
            run[k] = run.get(k, 0.0) + v
    run = {k: v / max(1, nb) for k, v in run.items()}
    val = evaluate(model, val_loader, loss_fn, cfg.device, forecast_horizon=cfg.forecast_horizon)
    auc = val.get("val_auc", float("nan"))
    flag = ""
    if auc > best_auc + cfg.min_delta:
        best_auc = auc; best_epoch = epoch; flag = "  [BEST]"
    print(f"ep{epoch:>2}: train_total={run.get('total',0):.4f} "
          f"[bce={run.get('l_bce',0):.3f} rank={run.get('l_rank',0):.3f} hard={run.get('l_hard',0):.3f}] "
          f"| grad={gnorm_acc/max(1,nb):.2f} | val_auc={auc:.4f} rankIC={val.get('rank_ic',0):+.4f}{flag}")

print(f"\nbest val_auc={best_auc:.4f} @ ep{best_epoch}  "
      f"(>0.50 => skill above trailing-vol baseline; plateau-at-3 check = did BEST advance past ep3?)")
