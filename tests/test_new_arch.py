"""
Smoke tests: forward pass, loss, and backward pass for the current
5-channel / 4-expert ETFForecaster architecture.
"""
import torch
import pytest

from src.model import ETFForecaster
from src.phase4.loss import VectorTrendLoss
from src.phase5.engine import _build_loss_targets

# ── Shared fixtures ───────────────────────────────────────────────────────────

B, T, N, C = 2, 180, 19, 6   # batch, time, assets, channels (6: + Wavelet_HF_Norm)
H = 40                         # forecast horizon (cumulative)


@pytest.fixture(scope="module")
def model():
    m = ETFForecaster(n_assets=N, sub_embed_dim=16, n_experts=4,
                      expert_hidden=[256, 128], dropout=0.1)
    m.train()
    return m


@pytest.fixture(scope="module")
def batch():
    torch.manual_seed(0)
    feat   = torch.randn(B, T, N, C)
    mask   = torch.ones(B, T, N)
    sg     = torch.rand(B, N) * 0.02 + 0.005   # sigma_gate (raw vol)
    sl     = torch.rand(B, N) * 0.01 + 0.003   # sigma_loss (residual sigma)
    hurst  = torch.rand(B, N) * 0.3 + 0.35     # H ∈ [0.35, 0.65]
    active = torch.ones(B, N, dtype=torch.bool)
    tgt    = torch.randn(B, H, N)               # cumulative residual targets
    return feat, mask, sg, sl, hurst, active, tgt


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_forward_shape(model, batch):
    feat, mask, sg, sl, hurst, active, _ = batch
    preds, gate_probs, context, expert_preds = model(
        feat, mask, sl, hurst=hurst, training=True,
        sigma_gate=sg, active_mask=active,
    )
    assert preds.shape == (B, 2, N),               f"preds: {preds.shape}"
    assert gate_probs.shape == (B, N, 4),          f"gate_probs: {gate_probs.shape}"
    assert context.shape == (B, N, 160),           f"context: {context.shape}"
    assert expert_preds.shape == (B, N, 4, 2),     f"expert_preds: {expert_preds.shape}"


def test_forward_no_nan(model, batch):
    feat, mask, sg, sl, hurst, active, _ = batch
    preds, gate_probs, *_ = model(
        feat, mask, sl, hurst=hurst, training=True,
        sigma_gate=sg, active_mask=active,
    )
    assert not torch.isnan(preds).any(),      "NaN in predictions"
    assert not torch.isinf(preds).any(),      "Inf in predictions"
    assert not torch.isnan(gate_probs).any(), "NaN in gate_probs"


def test_gate_probs_valid(model, batch):
    feat, mask, sg, sl, hurst, active, _ = batch
    _, gate_probs, *_ = model(
        feat, mask, sl, hurst=hurst, training=False,
        sigma_gate=sg, active_mask=active,
    )
    assert (gate_probs >= 0).all() and (gate_probs <= 1).all(), \
        "Gate probs outside [0, 1]"


def test_loss_finite(model, batch):
    feat, mask, sg, sl, hurst, active, tgt = batch
    preds, gate_probs, _, expert_preds = model(
        feat, mask, sl, hurst=hurst, training=True,
        sigma_gate=sg, active_mask=active,
    )
    pred_for_loss, target_z = _build_loss_targets(preds, tgt, sl)
    criterion = VectorTrendLoss(lambda_rank_ic=1.0, rank_ic_day=0)
    loss, loss_dict = criterion(pred_for_loss, target_z, gate_probs=gate_probs,
                                all_expert_preds=expert_preds)
    assert not torch.isnan(loss), f"NaN loss: {loss_dict}"
    assert not torch.isinf(loss), f"Inf loss: {loss_dict}"
    assert loss.item() > 0,       "Loss must be positive"


def test_backward_no_nan(model, batch):
    feat, mask, sg, sl, hurst, active, tgt = batch
    model.zero_grad()
    preds, gate_probs, _, expert_preds = model(
        feat, mask, sl, hurst=hurst, training=True,
        sigma_gate=sg, active_mask=active,
    )
    pred_for_loss, target_z = _build_loss_targets(preds, tgt, sl)
    criterion = VectorTrendLoss(lambda_rank_ic=1.0, rank_ic_day=0)
    loss, _ = criterion(pred_for_loss, target_z, gate_probs=gate_probs,
                        all_expert_preds=expert_preds)
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert not torch.isnan(p.grad).any(), f"NaN grad in {name}"
            assert not torch.isinf(p.grad).any(), f"Inf grad in {name}"


def test_eval_mode_no_nan(model, batch):
    feat, mask, sg, sl, hurst, active, _ = batch
    model.eval()
    with torch.no_grad():
        preds, gate_probs, *_ = model(
            feat, mask, sl, hurst=hurst, training=False,
            sigma_gate=sg, active_mask=active,
        )
    assert not torch.isnan(preds).any(), "NaN in eval predictions"
    model.train()
