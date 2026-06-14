"""
Active-mask correctness tests — validates the N_max padding/masking pipeline.

Verifies that inactive (padded) asset slots:
  1. produce zero gradient in the embedding table;
  2. contribute zero weight in Kelly sizing;
  3. do not leak information through spatial attention;
  4. contribute zero to L_dist;
  5. are never selected as extreme movers by L_hard.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from model import ETFForecaster                   # noqa: E402
from phase4.loss import VectorTrendLoss           # noqa: E402
from phase3.spatial_attention import SpatialAttention  # noqa: E402
from phase6.portfolio import kelly_long_short     # noqa: E402


# ── helpers ──────────────────────────────────────────────────────────────────

def _make_batch(n_active: int, n_max: int, T: int = 20, device="cpu"):
    """
    Minimal batch with n_active real assets and (n_max - n_active) padded slots.
    Returns (features, mask, sigma_gate, sigma_loss, hurst, targets, active_mask).
    """
    B = 1
    features   = torch.randn(B, T, n_max, 6, device=device)  # 6 channels (+ Wavelet_HF_Norm)
    mask       = torch.ones(B, T, n_max, device=device)
    sigma_gate = torch.rand(B, n_max, device=device).abs() + 0.01
    sigma_loss = torch.rand(B, n_max, device=device).abs() + 0.01
    hurst      = torch.full((B, n_max), 0.5, device=device)
    targets    = torch.randn(B, 5, n_max, device=device)
    active     = torch.ones(B, n_max, dtype=torch.bool, device=device)

    # Zero-out padded slots (indices n_active … n_max-1)
    features[:, :, n_active:, :]  = 0.0
    mask[:, :, n_active:]          = 0.0
    sigma_gate[:, n_active:]       = 0.0
    sigma_loss[:, n_active:]       = 0.0
    hurst[:, n_active:]            = 0.5
    targets[:, :, n_active:]       = 0.0
    active[:, n_active:]           = False

    return features, mask, sigma_gate, sigma_loss, hurst, targets, active


# ── test 1 ───────────────────────────────────────────────────────────────────

def test_inactive_asset_zero_gradient():
    """Inactive embedding rows must receive zero gradient after a full forward+backward."""
    N_ACTIVE, N_MAX = 4, 6
    model = ETFForecaster(n_assets=N_MAX, n_experts=2, expert_hidden=[32, 16])
    model.train()

    features, mask, sigma_gate, sigma_loss, hurst, targets, active = _make_batch(N_ACTIVE, N_MAX)

    preds, gate, _, expert_preds = model(
        features, mask, sigma_loss, hurst=hurst, training=True,
        sigma_gate=sigma_gate, active_mask=active
    )

    loss_fn = VectorTrendLoss(lambda_hard=0.0, lambda_trend=0.0, lambda_var=0.0,
                               lambda_regime=0.0)
    # Build targets in (B, N, 2) Z-score shape
    from phase5.engine import _build_loss_targets
    pred_for_loss, target_z = _build_loss_targets(preds, targets, sigma_loss)
    loss, _ = loss_fn(pred_for_loss, target_z, gate_probs=gate,
                      all_expert_preds=expert_preds, sigma=sigma_loss)
    loss.backward()

    emb_grad = model.asset_embed.embeddings.weight.grad  # (N_MAX, embed_dim)
    assert emb_grad is not None, "No gradient on embedding weight"
    inactive_grad_norm = emb_grad[N_ACTIVE:].norm().item()
    assert inactive_grad_norm == 0.0, (
        f"Inactive embedding rows have non-zero gradient: {inactive_grad_norm:.6f}"
    )


# ── test 2 ───────────────────────────────────────────────────────────────────

def test_inactive_asset_zero_weight_kelly():
    """Kelly sizing must assign exactly zero weight to inactive (sigma=0) assets."""
    N_ACTIVE, N_MAX = 5, 8
    dates = pd.date_range("2025-01-01", periods=1, freq="B")
    tickers = [f"T{i}" for i in range(N_MAX)]

    alpha_vals = np.random.randn(N_MAX) * 0.01
    sigma_vals = np.random.rand(N_MAX) * 0.02 + 0.005
    # Zero out inactive slots
    alpha_vals[N_ACTIVE:] = 0.0
    sigma_vals[N_ACTIVE:] = 0.0

    alpha = pd.DataFrame([alpha_vals], index=dates, columns=tickers)
    sigma = pd.DataFrame([sigma_vals], index=dates, columns=tickers)

    weights = kelly_long_short(alpha, sigma, gross_exposure=1.0, max_weight=1.0,
                               sigma_floor=1e-6)
    inactive_weights = weights.iloc[0, N_ACTIVE:].values
    assert np.all(inactive_weights == 0.0), (
        f"Inactive Kelly weights are non-zero: {inactive_weights}"
    )


# ── test 3 ───────────────────────────────────────────────────────────────────

def test_spatial_attention_no_inactive_leakage():
    """Active node outputs must be identical whether inactive nodes exist or not."""
    N_ACTIVE, N_MAX = 3, 5
    B, T, D = 1, 4, 32
    attn = SpatialAttention(embed_dim=D, n_heads=1, dropout=0.0)
    attn.eval()

    x = torch.randn(B, T, N_MAX, D)
    mask = torch.ones(B, T, N_MAX)
    active = torch.ones(B, N_MAX, dtype=torch.bool)
    active[:, N_ACTIVE:] = False

    with torch.no_grad():
        # With inactive nodes present but masked
        out_masked = attn(x, mask=mask, active_mask=active)
        # Without any inactive nodes (trim to N_ACTIVE)
        out_trim   = attn(x[:, :, :N_ACTIVE, :], mask=mask[:, :, :N_ACTIVE])

    # Active-node outputs should be numerically close (identical up to float precision)
    np.testing.assert_allclose(
        out_masked[:, :, :N_ACTIVE, :].detach().numpy(),
        out_trim.detach().numpy(),
        atol=1e-5,
        err_msg="Active node outputs differ when inactive nodes are present"
    )


# ── test 4 ───────────────────────────────────────────────────────────────────

def test_loss_dist_ignores_padding():
    """L_dist must be zero for a batch where only padding assets are present."""
    B, N, H = 1, 6, 2
    n_active = 3
    loss_fn = VectorTrendLoss(lambda_hard=0.0, lambda_trend=0.0, lambda_var=0.0,
                               lambda_regime=0.0)

    pred   = torch.randn(B, N, H)
    target = torch.randn(B, N, H)
    # sigma = 0 for all → every asset is "inactive"
    sigma  = torch.zeros(B, N)

    _, loss_dict = loss_fn(pred, target, sigma=sigma)
    assert loss_dict["l_dist"] == 0.0, (
        f"L_dist is non-zero for all-inactive batch: {loss_dict['l_dist']}"
    )

    # Now activate only the first n_active assets — L_dist should be positive
    sigma2 = torch.zeros(B, N)
    sigma2[:, :n_active] = 0.05
    _, loss_dict2 = loss_fn(pred, target, sigma=sigma2)
    assert loss_dict2["l_dist"] > 0.0, "L_dist is zero even with active assets"


# ── test 5 ───────────────────────────────────────────────────────────────────

def test_loss_hard_ignores_padding():
    """L_hard must never select zero-padded (sigma=0) assets as extreme movers."""
    B, N = 1, 10
    n_active = 4
    loss_fn = VectorTrendLoss(lambda_hard=1.0, lambda_trend=0.0, lambda_var=0.0,
                               lambda_regime=0.0)

    # Give inactive assets extremely large target values so they'd be chosen
    # if masking weren't working.
    target = torch.zeros(B, N, 2)
    target[:, n_active:, 1] = 100.0   # inactive assets have "huge" day-5 returns

    pred  = torch.zeros(B, N, 2)
    sigma = torch.zeros(B, N)
    sigma[:, :n_active] = 0.05        # only n_active are real

    _, loss_dict = loss_fn(pred, target, sigma=sigma)
    # If the inactive assets were selected, l_hard would be enormous (≈ 100²).
    # A well-masked l_hard must be small (≈ 0 since pred and active targets both ≈ 0).
    assert loss_dict["l_hard"] < 1.0, (
        f"L_hard picked inactive (sigma=0) assets as extreme movers: {loss_dict['l_hard']:.2f}"
    )


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))
