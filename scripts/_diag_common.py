"""
Shared forward-pass helper for the Phase-A diagnostics
(diag_expert_clones.py, diag_reconcile_val_backtest.py).

Mirrors src/phase6/inference.py exactly (gamma proxy, sigma routing, n_max
padding, cumulative-target geometry) but also captures gate_probs and the raw
per-expert predictions, which the inference path discards.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from phase4.regime_proxy import compute_gamma_proxy          # noqa: E402
from phase5.dataset import ETFDataset, create_dataloader     # noqa: E402
from phase6.inference import load_model                      # noqa: E402

SECTOR_PARQUETS = {
    "semiconductors": "data/output/Processed_Features_semiconductors.parquet",
    "grid": "data/output/Processed_Features_grid.parquet",
    "regional_banks": "data/output/Processed_Features_regional_banks.parquet",
    "utilities": "data/output/Processed_Features_utilities.parquet",
}
CHECKPOINT = PROJECT_ROOT / "checkpoints" / "best_model.pt"

WINDOW = 180
HORIZON = 5
N_MAX = 57


def run_model_over_window(model, parquet_path, start, end,
                          window=WINDOW, horizon=HORIZON, n_max=N_MAX,
                          batch_size=16, device="cpu"):
    """
    Run the model over every window whose DECISION date falls in [start, end].

    Returns dict with torch tensors (already filtered to in-range decision dates):
        preds        (B, 1, N_max)  — sigma-rescaled forecast (the deployed signal)
        targets      (B, 1, N_max)  — H-day cumulative forward residual (raw)
        gate_probs   (B, N_max, E)  — sigmoid gate values
        expert_preds (B, N_max, E)  — per-expert forecast, sigma-rescaled like preds
        sigma_loss   (B, N_max)
        dates        list[Timestamp] — decision dates
        n_real       int             — real (non-padding) asset count
        tickers      list[str]
    """
    data = pd.read_parquet(PROJECT_ROOT / parquet_path)
    dates_idx = data.index.get_level_values("Date")
    buffer_start = pd.Timestamp(start) - pd.tseries.offsets.BDay(window + horizon)
    sliced = data[(dates_idx >= buffer_start) & (dates_idx <= pd.Timestamp(end))]

    dataset = ETFDataset(sliced, window_size=window, forecast_horizon=horizon,
                         n_max=n_max, cumulative_target=True)
    if len(dataset) == 0:
        raise ValueError(f"No windows for {parquet_path} in [{start}, {end}]")

    loader = create_dataloader(dataset, batch_size=batch_size, shuffle=False)
    decision_dates = [dataset.dates[i + window - 1] for i in range(len(dataset))]

    preds_l, tgts_l, gates_l, experts_l, sigmas_l = [], [], [], [], []
    with torch.no_grad():
        for batch in loader:
            features, mask, sigma_gate, sigma_loss, hurst, targets = batch[:6]
            active_mask = batch[6].to(device) if len(batch) >= 7 else None
            features = features.to(device)
            mask = mask.to(device)
            sigma_gate = sigma_gate.to(device)
            sigma_loss = sigma_loss.to(device)
            hurst = hurst.to(device)
            gamma = compute_gamma_proxy(features, sigma_gate)

            predictions, gate_probs, _, all_expert_preds = model(
                features, mask, sigma_loss, gamma=gamma, hurst=hurst,
                training=False, sigma_gate=sigma_gate, active_mask=active_mask,
            )
            # all_expert_preds is (B, N, E, 1) in z-space; rescale by the same
            # sigma as the blended head so experts and preds share units.
            expert_resc = all_expert_preds.squeeze(-1) * sigma_loss.unsqueeze(-1)

            preds_l.append(predictions.cpu())            # (B, 1, N)
            tgts_l.append(targets[:, -1:, :].cpu())      # (B, 1, N) far head
            gates_l.append(gate_probs.cpu())             # (B, N, E)
            experts_l.append(expert_resc.cpu())          # (B, N, E)
            sigmas_l.append(sigma_loss.cpu())            # (B, N)

    preds = torch.cat(preds_l)
    targets = torch.cat(tgts_l)
    gates = torch.cat(gates_l)
    experts = torch.cat(experts_l)
    sigmas = torch.cat(sigmas_l)

    keep = np.array([(d >= pd.Timestamp(start)) and (d <= pd.Timestamp(end))
                     for d in decision_dates])
    keep_t = torch.from_numpy(keep)
    return {
        "preds": preds[keep_t],
        "targets": targets[keep_t],
        "gate_probs": gates[keep_t],
        "expert_preds": experts[keep_t],
        "sigma_loss": sigmas[keep_t],
        "dates": [d for d, k in zip(decision_dates, keep) if k],
        "n_real": dataset.n_assets,
        "tickers": list(dataset.tickers),
    }


def load_checkpoint(device="cpu"):
    return load_model(CHECKPOINT, device=device)
