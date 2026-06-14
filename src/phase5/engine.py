"""
Phase 5: Training & Evaluation Engine
"""

import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm


def _build_loss_targets(predictions, targets, sigma):
    """
    Reconcile model output with VectorTrendLoss expectations.

    Args:
        predictions: (B, 1, N) — sigma-scaled 5d forecast
        targets:     (B, H, N) — raw future log returns over the horizon
        sigma:       (B, N)    — local volatility

    Returns:
        pred_for_loss: (B, N, 1) — sigma-scaled prediction
        target_z:      (B, N, 1) — Z-score 5d cumulative residual target
    """
    day40 = targets[:, -1, :]     # (B, N) — T+H cumulative residual
    target_raw = day40.unsqueeze(-1)                          # (B, N, 1)
    target_z = target_raw / sigma.unsqueeze(-1).clamp(min=1e-8)
    # Clip to ±5 sigma. Guards warm-up windows where sigma≈1e-6 → huge z-score.
    target_z = target_z.clamp(-5.0, 5.0)
    pred_for_loss = predictions.transpose(1, 2)               # (B, N, 1)
    return pred_for_loss, target_z


def _day_pair(targets):
    """Reduce (B, H, N) raw targets to (B, 1, N) far-head for metrics."""
    return targets[:, -1:, :]  # (B, 1, N)


def train_one_epoch(model, dataloader, optimizer, loss_fn, device, epoch, log_interval=10, gradient_clip=5.0):
    """
    Train for one epoch
    
    Args:
        model: ETFForecaster model
        dataloader: Training DataLoader
        optimizer: Optimizer (AdamW)
        loss_fn: MomentumMiningLoss
        device: torch device
        epoch: Current epoch number
        log_interval: Log every N batches
        gradient_clip: Max gradient norm
    
    Returns:
        dict: {
            'total_loss': float,
            'mse_all': float,
            'mse_hard': float,
            'mse_winners': float,
            'mse_losers': float,
            'l_ortho': float
        }
    """
    model.train()

    total_loss = 0.0
    loss_components = {}
    running = {'loss': 0.0, 'l_dist': 0.0, 'l_ccc': 0.0}

    n_batches = len(dataloader)

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}", unit="batch",
                leave=False, miniters=log_interval)

    for batch_idx, batch in enumerate(pbar):
        # Unpack — 7-tuple when active_mask is present (sector/N_max mode), else 6.
        if len(batch) == 7:
            returns, mask, sigma_gate, sigma_loss, hurst, targets, active_mask = batch
            active_mask = active_mask.to(device)
        else:
            returns, mask, sigma_gate, sigma_loss, hurst, targets = batch
            active_mask = None

        # Move to device
        returns = returns.to(device)
        mask = mask.to(device)
        sigma_gate = sigma_gate.to(device)
        sigma_loss = sigma_loss.to(device)
        hurst = hurst.to(device)
        targets = targets.to(device)

        # Forward pass (training=True for noise injection). Residual sigma rescales
        # the output; raw sigma drives the gate regime signal.
        predictions, gate_weights, context, expert_preds = model(
            returns, mask, sigma_loss, hurst=hurst, training=True,
            sigma_gate=sigma_gate, active_mask=active_mask
        )

        # Build [Day 1, Day 5] target pair in Z-score space.
        # targets: (B, H, N) future residuals → take first and last horizon days,
        # z-scored by the residual sigma.
        pred_for_loss, target_z = _build_loss_targets(predictions, targets, sigma_loss)

        # VectorTrendLoss: pred is sigma-scaled, target is Z-score, sigma un-scales pred.
        loss, loss_dict = loss_fn(
            pred_for_loss, target_z, gate_probs=gate_weights,
            all_expert_preds=expert_preds, sigma=sigma_loss
        )

        # Backward pass
        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)

        # Optimizer step
        optimizer.step()

        # Accumulate losses — dynamic: picks up any key VectorTrendLoss adds in future.
        total_loss += loss.item()
        for key, val in loss_dict.items():
            if key != 'total':
                loss_components[key] = loss_components.get(key, 0.0) + val

        # Update tqdm postfix with moving averages of key signals.
        n = batch_idx + 1
        running['loss']   += loss.item()
        running['l_dist'] += loss_dict.get('l_dist', 0.0)
        running['l_ccc']  += loss_dict.get('l_ccc', 0.0)
        pbar.set_postfix(
            loss=f"{running['loss']/n:.4f}",
            l_dist=f"{running['l_dist']/n:.4f}",
            l_ccc=f"{running['l_ccc']/n:.4f}",
        )

    # Average losses
    avg_total_loss = total_loss / n_batches
    for key in loss_components:
        loss_components[key] /= n_batches

    return {
        'total_loss': avg_total_loss,
        **loss_components
    }


def _compute_ls_sharpe(all_preds: torch.Tensor, all_targets: torch.Tensor,
                        k: int = 10, forecast_horizon: int = 40) -> float:
    """
    Approximate annualised L/S Sharpe from validation windows.

    Per window: rank assets by the single 5d-head prediction, compute
    (mean target of top-k) - (mean target of bottom-k) where the target is the
    H-day cumulative residual (all_targets[:, 0, :] — the only slot from _day_pair).
    Padding slots (target == 0) are excluded.

    Windows are overlapping (stride = 1 day), so the raw Sharpe is optimistic;
    treat as a direction signal rather than a deployment number. Annualisation
    assumes ~252/forecast_horizon non-overlapping periods per year.
    """
    pred_far = all_preds[:, 0, :]    # (T, N) — single 5d head
    tgt_far  = all_targets[:, 0, :]  # (T, N) — 5d cumulative residual

    ls = []
    for i in range(pred_far.shape[0]):
        valid = tgt_far[i] != 0
        nv = int(valid.sum())
        if nv < 4:
            continue
        kk = min(k, nv // 4)
        pv = pred_far[i][valid]
        tv = tgt_far[i][valid]
        top_ret = tv[torch.topk(pv,  kk).indices].mean().item()
        bot_ret = tv[torch.topk(-pv, kk).indices].mean().item()
        ls.append(top_ret - bot_ret)

    if len(ls) < 2:
        return float('nan')
    arr = np.array(ls, dtype=np.float64)
    periods_per_year = 252.0 / forecast_horizon
    return float(arr.mean() / (arr.std(ddof=1) + 1e-8) * np.sqrt(periods_per_year))


def _roc_auc(scores, labels):
    """
    ROC-AUC via the Mann-Whitney U statistic (tie-averaged ranks). This is the
    in-training proxy for the Phase-6 magnitude exceedance AUC: `labels` is the
    standardized-magnitude exceedance (|z| > threshold), `scores` is the model's
    standardized magnitude prediction. Returns NaN if either class is empty.
    """
    labels = np.asarray(labels, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    n_pos = float(labels.sum())
    n_neg = float(len(labels) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    order = scores.argsort()
    ranks = np.empty(len(scores), dtype=np.float64)
    s_sorted = scores[order]
    n = len(s_sorted)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0   # average 1-based rank for ties
        i = j + 1
    sum_pos = ranks[labels == 1].sum()
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def evaluate(model, dataloader, loss_fn, device, forecast_horizon: int = 5):
    """
    Evaluate on validation set
    
    Args:
        model: ETFForecaster model
        dataloader: Validation DataLoader
        loss_fn: MomentumMiningLoss
        device: torch device
    
    Returns:
        dict: {
            'loss': float,
            'hit_rate': float,
            'top10_return': float,
            'mse': float,
            'mae': float
        }
    """
    from .metrics import evaluate_predictions
    
    model.eval()

    total_loss = 0.0
    val_loss_components = {}
    all_predictions = []
    all_targets = []
    # val_auc accumulators — standardized magnitude score vs exceedance label, matching
    # the BCE objective (RESEARCH_NOTES Q1/Q4: select on the exact metric we are judged on).
    auc_thr = getattr(loss_fn, 'bce_threshold', 1.5)
    auc_scores = []
    auc_labels = []

    with torch.no_grad():
        for batch in dataloader:
            if len(batch) == 7:
                returns, mask, sigma_gate, sigma_loss, hurst, targets, active_mask = batch
                active_mask = active_mask.to(device)
            else:
                returns, mask, sigma_gate, sigma_loss, hurst, targets = batch
                active_mask = None

            # Move to device
            returns = returns.to(device)
            mask = mask.to(device)
            sigma_gate = sigma_gate.to(device)
            sigma_loss = sigma_loss.to(device)
            hurst = hurst.to(device)
            targets = targets.to(device)

            # Forward pass (training=False, no noise)
            predictions, gate_weights, context, expert_preds = model(
                returns, mask, sigma_loss, hurst=hurst, training=False,
                sigma_gate=sigma_gate, active_mask=active_mask
            )

            # Loss in Z-score space (same contract as training).
            pred_for_loss, target_z = _build_loss_targets(predictions, targets, sigma_loss)
            loss, loss_dict = loss_fn(
                pred_for_loss, target_z, gate_probs=gate_weights,
                all_expert_preds=expert_preds, sigma=sigma_loss
            )
            total_loss += loss.item()
            for key, val in loss_dict.items():
                if key != 'total':
                    val_loss_components[key] = val_loss_components.get(key, 0.0) + val

            # Store [Day 1, Day 5] raw pairs for metrics: predictions (B,2,N), targets (B,2,N)
            all_predictions.append(predictions.cpu())
            all_targets.append(_day_pair(targets).cpu())

            # val_auc: standardized magnitude prediction vs standardized exceedance label.
            # sigma cancels (score=pred/σ, label=|target|/σ > thr), so this measures skill
            # ABOVE the trailing-vol baseline rather than the vol scaling itself.
            sig = sigma_loss.clamp(min=1e-8)
            vm = (sigma_loss > 1e-8)
            zp = (predictions[:, 0, :] / sig)
            tz = (targets[:, -1, :] / sig).clamp(-5.0, 5.0)
            auc_scores.append(zp[vm].cpu())
            auc_labels.append((tz[vm] > auc_thr).float().cpu())

    n_batches = len(dataloader)

    # Concatenate all predictions and targets
    all_predictions = torch.cat(all_predictions, dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    # Calculate metrics
    metrics = evaluate_predictions(all_predictions, all_targets)
    metrics['loss'] = total_loss / n_batches
    # Magnitude exceedance ROC-AUC (the selection metric, cfg.selection_metric="val_auc").
    metrics['val_auc'] = (
        _roc_auc(torch.cat(auc_scores).numpy(), torch.cat(auc_labels).numpy())
        if auc_scores else float('nan')
    )
    # Approximate annualised L/S Sharpe on the far head (H-day cumulative residual).
    # Optimistic due to overlapping windows — use as a direction signal.
    metrics['ls_sharpe'] = _compute_ls_sharpe(all_predictions, all_targets,
                                               forecast_horizon=forecast_horizon)

    # Expose per-component val losses for TensorBoard / epoch summary.
    for key, val in val_loss_components.items():
        metrics[f"val_{key}"] = val / n_batches

    return metrics
