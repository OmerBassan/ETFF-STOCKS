"""
Phase 5: Evaluation Metrics
Single-head prediction: 5d cumulative residual at index 0 of the head axis.
"""

import torch
import numpy as np


def _get_day(tensor, idx):
    """
    Extract head slice `idx` from a prediction tensor.

    Handles shapes:
        (B, 1, N) or (B, 2, N) → returns (B, N)   [head axis is dim 1]
        (B, N, 1) or (B, N, 2) → returns (B, N)   [head axis is dim 2]
    """
    if tensor.ndim == 3:
        if tensor.shape[1] <= tensor.shape[2]:
            # head axis is dim 1 (e.g. (B, 1, N) or (B, 2, N))
            return tensor[:, idx, :]
        else:
            # head axis is dim 2 (e.g. (B, N, 1) or (B, N, 2))
            return tensor[:, :, idx]
    return tensor  # Already 2D


def _get_day5(tensor):
    """The deployed 5d head is always at index 0 of the head axis."""
    return _get_day(tensor, 0)


def calculate_hit_rate(predictions, targets, mask=None):
    """
    Calculate percentage of correct direction predictions on Day 5.
    
    Args:
        predictions: (B, 2, N) or (B, N, 2) — [Day 1, Day 5]
        targets: (B, 2, N) or (B, N, 2) — [Day 1, Day 5]
        mask: Optional mask
    
    Returns:
        float: Hit rate (0-1)
    """
    pred_d5   = _get_day5(predictions)
    target_d5 = _get_day5(targets)
    
    pred_sign   = torch.sign(pred_d5)
    target_sign = torch.sign(target_d5)
    
    correct       = (pred_sign == target_sign).float()
    non_zero_mask = (target_d5 != 0).float()
    
    if mask is not None:
        non_zero_mask = non_zero_mask * mask
    
    if non_zero_mask.sum() > 0:
        return ((correct * non_zero_mask).sum() / non_zero_mask.sum()).item()
    return 0.0


def calculate_top_k_return(predictions, targets, k=10):
    """
    Calculate average return of top-K predicted assets based on Day 5 signal.
    
    Args:
        predictions: (B, 2, N) or (B, N, 2) — [Day 1, Day 5]
        targets: (B, 2, N) or (B, N, 2) — [Day 1, Day 5]
        k: Number of top assets to select
    
    Returns:
        float: Average Day-5 return of top-K basket (in %)
    """
    pred_d5   = _get_day5(predictions)   # (B, N)
    target_d5 = _get_day5(targets)       # (B, N)
    
    B, N = pred_d5.shape
    
    # Rank by predicted Day 5 return
    top_k_indices  = torch.topk(pred_d5, k=min(k, N), dim=1).indices   # (B, k)
    top_k_returns  = torch.gather(target_d5, 1, top_k_indices)          # (B, k)
    
    return top_k_returns.mean().item() * 100  # Percentage


def calculate_baseline_metrics(predictions, targets, k=10):
    """
    Baseline-relative selection metrics on the Day-5 signal.

    These answer "did the ranking add value over a no-skill baseline" — the raw
    top-K return on its own is dominated by whatever the cross-section did that
    window, so it is not a skill measure. Targets here are *residuals* (the factor
    model has already removed the market/SPY component, see ETFDataset), so the
    correct no-skill baseline is the cross-sectional universe mean (~0 by
    construction), NOT SPY. A SPY benchmark would mix residual and total-return
    spaces and is therefore intentionally omitted at this stage.

    All selections are made among VALID assets only (target != 0, the padding
    convention), so padded slots can never be picked into the basket.

    Returns (all returns in %, rates in 0-1):
        universe_mean_return     : mean Day-5 residual across the valid universe
        top10_minus_universe     : top-K basket return minus universe mean  ← selection alpha
        bottom10_return          : bottom-K basket return (worst-ranked)
        top10_minus_bottom10     : long-short spread (monotonicity of the ranking)
        top10_beat_universe_rate : fraction of top-K names that beat the universe mean
    """
    pred_d5   = _get_day5(predictions)   # (B, N)
    target_d5 = _get_day5(targets)       # (B, N)
    B, N = pred_d5.shape

    uni_means, top_minus_uni, bot_rets, top_minus_bot, hit_rates = ([] for _ in range(5))

    for b in range(B):
        valid = target_d5[b] != 0
        n_valid = int(valid.sum().item())
        if n_valid < 2:
            continue
        p = pred_d5[b][valid]
        t = target_d5[b][valid]
        kk = min(k, n_valid)

        uni_mean = t.mean()
        top_idx = torch.topk(p, kk).indices       # best-predicted
        bot_idx = torch.topk(-p, kk).indices       # worst-predicted
        top_ret = t[top_idx].mean()
        bot_ret = t[bot_idx].mean()

        uni_means.append(uni_mean.item())
        top_minus_uni.append((top_ret - uni_mean).item())
        bot_rets.append(bot_ret.item())
        top_minus_bot.append((top_ret - bot_ret).item())
        hit_rates.append((t[top_idx] > uni_mean).float().mean().item())

    if not uni_means:
        return {
            'universe_mean_return': 0.0,
            'top10_minus_universe': 0.0,
            'bottom10_return': 0.0,
            'top10_minus_bottom10': 0.0,
            'top10_beat_universe_rate': 0.0,
        }

    return {
        'universe_mean_return':     float(np.mean(uni_means)) * 100,
        'top10_minus_universe':     float(np.mean(top_minus_uni)) * 100,
        'bottom10_return':          float(np.mean(bot_rets)) * 100,
        'top10_minus_bottom10':     float(np.mean(top_minus_bot)) * 100,
        'top10_beat_universe_rate': float(np.mean(hit_rates)),
    }


def calculate_mse(predictions, targets, mask=None):
    """
    Mean Squared Error across both Day 1 and Day 5.
    
    Args:
        predictions: (B, 2, N) or (B, N, 2)
        targets: (B, 2, N) or (B, N, 2)
        mask: Optional mask
    
    Returns:
        float: MSE
    """
    squared_error = (predictions - targets) ** 2
    
    if mask is not None:
        squared_error = squared_error * mask
        return (squared_error.sum() / mask.sum()).item()
    return squared_error.mean().item()


def calculate_mae(predictions, targets, mask=None):
    """
    Mean Absolute Error across both Day 1 and Day 5.
    
    Args:
        predictions: (B, 2, N) or (B, N, 2)
        targets: (B, 2, N) or (B, N, 2)
        mask: Optional mask
    
    Returns:
        float: MAE
    """
    abs_error = torch.abs(predictions - targets)
    
    if mask is not None:
        abs_error = abs_error * mask
        return (abs_error.sum() / mask.sum()).item()
    return abs_error.mean().item()


def calculate_ic(predictions, targets, day_index=0):
    """
    Information Coefficient: average per-day cross-sectional PEARSON correlation.

    Args:
        predictions: (B, 1, N) or (B, N, 1) — single 5d head
        targets:     (B, 1, N) or (B, N, 1)
        day_index:   head index (0 = the only head)

    Returns:
        float: mean per-day IC in [-1, 1]
    """
    pred_d5   = _get_day(predictions, day_index)   # (B, N)
    target_d5 = _get_day(targets, day_index)       # (B, N)
    eps = 1e-8

    ics = []
    for b in range(pred_d5.shape[0]):
        valid = target_d5[b] != 0
        if valid.sum() < 2:
            continue
        p = pred_d5[b][valid]
        t = target_d5[b][valid]
        p = p - p.mean()
        t = t - t.mean()
        denom = p.norm() * t.norm() + eps
        ics.append(((p * t).sum() / denom).item())

    if not ics:
        return 0.0
    return float(np.mean(ics))


def calculate_rank_ic(predictions, targets, day_index=0):
    """
    Rank IC: average per-day cross-sectional SPEARMAN correlation (Pearson on ranks).
    Padded assets masked via `target == 0`.

    Args:
        predictions: (B, 1, N) or (B, N, 1) — single 5d head
        targets:     (B, 1, N) or (B, N, 1)
        day_index:   head index (0 = the only head)

    Returns:
        float: mean per-day rank-IC in [-1, 1]
    """
    pred_d5   = _get_day(predictions, day_index).cpu().numpy()   # (B, N)
    target_d5 = _get_day(targets, day_index).cpu().numpy()       # (B, N)
    eps = 1e-8

    def _rank(x):
        # dense ranks via argsort-of-argsort
        order = x.argsort()
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(len(x))
        return ranks

    rics = []
    for b in range(pred_d5.shape[0]):
        valid = target_d5[b] != 0
        if valid.sum() < 2:
            continue
        pr = _rank(pred_d5[b][valid])
        tr = _rank(target_d5[b][valid])
        pr = pr - pr.mean()
        tr = tr - tr.mean()
        denom = np.linalg.norm(pr) * np.linalg.norm(tr) + eps
        rics.append(float((pr * tr).sum() / denom))

    if not rics:
        return 0.0
    return float(np.mean(rics))


def evaluate_predictions(predictions, targets, mask=None):
    """
    Calculate all metrics for single-head 5d predictions.

    Args:
        predictions: (B, 1, N) or (B, N, 1) — single 5d head
        targets:     (B, 1, N) or (B, N, 1)
        mask:        optional mask

    Returns:
        dict including 'rank_ic_day5' (the model-selection metric).
    """
    rank_ic_val = calculate_rank_ic(predictions, targets, day_index=0)
    metrics = {
        'hit_rate':     calculate_hit_rate(predictions, targets, mask),
        'top10_return': calculate_top_k_return(predictions, targets, k=10),
        'mse':          calculate_mse(predictions, targets, mask),
        'mae':          calculate_mae(predictions, targets, mask),
        'ic':           calculate_ic(predictions, targets, day_index=0),
        'rank_ic':      rank_ic_val,
        'rank_ic_day5': rank_ic_val,   # alias used by selection_metric in config
    }
    metrics.update(calculate_baseline_metrics(predictions, targets, k=10))
    return metrics
