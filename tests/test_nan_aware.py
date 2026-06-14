"""
Tests for VectorTrendLoss robustness: extreme inputs, zero sigma,
and gradient health under noisy conditions.

Replaces the old MomentumMiningLoss / NaN-patching script (pre-M2), which
tested a code path that no longer exists after the residual-target refactor.
"""
import torch
import pytest

from src.phase4.loss import VectorTrendLoss

B, N = 4, 20   # batch, assets


def _make_pred_target(b=B, n=N, seed=0):
    torch.manual_seed(seed)
    pred   = torch.randn(b, n, 2)   # (B, N, 2) — day1 and day40 z-scored residuals
    target = torch.randn(b, n, 2)
    return pred, target


# ── Baseline ─────────────────────────────────────────────────────────────────

def test_loss_finite_normal_inputs():
    pred, target = _make_pred_target()
    criterion = VectorTrendLoss(lambda_rank_ic=1.0)
    loss, d = criterion(pred, target)
    assert torch.isfinite(loss), f"Loss not finite: {loss.item()}"
    assert loss.item() > 0


def test_loss_dict_keys():
    pred, target = _make_pred_target()
    criterion = VectorTrendLoss(lambda_rank_ic=1.0, lambda_hard=0.1)
    _, d = criterion(pred, target)
    for k in ("l_dist", "l_trend", "l_hard", "total"):
        assert k in d, f"Missing key '{k}' in loss_dict"


# ── Robustness ────────────────────────────────────────────────────────────────

def test_loss_large_predictions():
    pred   = torch.randn(B, N, 2) * 100   # extreme scale
    target = torch.randn(B, N, 2)
    criterion = VectorTrendLoss(lambda_rank_ic=1.0)
    loss, _ = criterion(pred, target)
    assert torch.isfinite(loss), "Loss not finite with large predictions"


def test_loss_constant_predictions():
    # All predictions identical → rank-IC loss should still be finite
    pred   = torch.zeros(B, N, 2)
    target = torch.randn(B, N, 2)
    criterion = VectorTrendLoss(lambda_rank_ic=1.0)
    loss, _ = criterion(pred, target)
    assert torch.isfinite(loss), "Loss not finite with constant predictions"


def test_loss_with_gate_probs():
    pred, target = _make_pred_target()
    gate_probs = torch.softmax(torch.randn(B, N, 4), dim=-1)
    criterion = VectorTrendLoss(lambda_rank_ic=1.0, lambda_hard=0.1)
    loss, _ = criterion(pred, target, gate_probs=gate_probs)
    assert torch.isfinite(loss)


# ── Gradient health ───────────────────────────────────────────────────────────

def test_backward_no_nan():
    pred, target = _make_pred_target()
    pred = pred.requires_grad_(True)
    criterion = VectorTrendLoss(lambda_rank_ic=1.0, lambda_hard=0.1)
    loss, _ = criterion(pred, target)
    loss.backward()
    assert pred.grad is not None
    assert not torch.isnan(pred.grad).any(), "NaN in gradients"
    assert not torch.isinf(pred.grad).any(), "Inf in gradients"


def test_backward_large_scale_no_nan():
    pred   = (torch.randn(B, N, 2) * 10).requires_grad_(True)
    target = torch.randn(B, N, 2)
    criterion = VectorTrendLoss(lambda_rank_ic=1.0)
    loss, _ = criterion(pred, target)
    loss.backward()
    assert not torch.isnan(pred.grad).any(), "NaN grad with large-scale inputs"
