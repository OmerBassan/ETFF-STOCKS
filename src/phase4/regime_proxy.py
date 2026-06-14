"""
Shared regime-proxy: a soft 3-class regime posterior from observable signals.

This is the synthetic γ that stands in for the (never-wired) HMM posterior in the
MoE gate. The model audit found a train/serve mismatch: the checkpoint was trained
with this γ proxy (via colab_utils.resilient_trainer) but inference fed γ=zeros, so
the gate saw a degenerate input exactly when traded. Serving the SAME proxy fixes it.

IMPORTANT: the body below must stay byte-for-byte equivalent to
`colab_utils.resilient_trainer.ResilientTrainer._compute_gamma_proxy`. If you change
the regime definition in one place, change it in the other (or refactor the trainer
to call this function — deferred to the Phase 5 retrain to avoid touching the GPU
training path mid-stream).
"""

import torch


def compute_gamma_proxy(features: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """
    Build a soft 3-class regime posterior from observable signals.

    Bull   (Expert 0): assets with positive recent wavelet trend
    Bear   (Expert 1): assets with negative recent wavelet trend
    Crisis (Expert 2): assets with above-average cross-sectional volatility

    Args:
        features: (B, T, N, C) — channel 0 is Wavelet_Trend.
        sigma:    (B, N)       — volatility for the crisis class (raw/gate vol,
                                 i.e. sigma_gate — matches the trainer).

    Returns:
        gamma: (B, N, 3) — soft regime posteriors summing to 1.
    """
    # Average wavelet trend over last 5 timesteps for stability
    trend = features[:, -5:, :, 0].mean(dim=1)            # (B, N)

    p_bull = torch.sigmoid( trend * 2.0)                  # (B, N)
    p_bear = torch.sigmoid(-trend * 2.0)                  # (B, N)

    # Crisis: normalise sigma within each batch, flag high-vol assets
    sigma_mean = sigma.mean(dim=1, keepdim=True)
    sigma_std  = sigma.std(dim=1, keepdim=True).clamp(min=1e-8)
    p_crisis   = torch.sigmoid((sigma - sigma_mean) / sigma_std * 2.0)  # (B, N)

    gamma = torch.stack([p_bull, p_bear, p_crisis], dim=-1)  # (B, N, 3)
    return gamma / gamma.sum(dim=-1, keepdim=True)
