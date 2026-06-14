"""
MoE Gate (Router) - Sigmoid Gating, All Experts Active
All 4 experts contribute to every prediction, no top-k selection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HurstRouter(nn.Module):
    """
    Learned soft switch: maps centered Hurst exponent to per-expert logit bias.

    H - 0.5 > 0  (trending)       → model learns to boost momentum experts
    H - 0.5 < 0  (mean-reverting) → model learns to boost reversion experts
    H - 0.5 ≈ 0  (random walk)    → near-zero bias, gate decides on its own

    Initialized to zero so it starts neutral and the model learns the routing.
    Additive to gate logits before sigmoid — does not interfere with existing
    context/sigma/gamma routing.
    """

    def __init__(self, n_experts: int):
        super().__init__()
        self.router = nn.Linear(1, n_experts, bias=True)
        nn.init.zeros_(self.router.weight)
        nn.init.zeros_(self.router.bias)

    def forward(self, hurst: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hurst: (B, N) — Hurst values in [0, 1]
        Returns:
            (B, N, n_experts) — additive logit bias
        """
        h_centered = hurst.unsqueeze(-1) - 0.5   # trending>0, reversion<0, random≈0
        return self.router(h_centered)


class MoEGate(nn.Module):
    """
    MoE Gate with Sigmoid Gating (All 4 Experts Always Active)

    Design change from Top-2 Softmax:
    - Sigmoid replaces Softmax: experts don't compete for probability mass
    - All experts always active: every expert gets gradients every batch
    - Expert starvation is impossible by design
    - Two-stage dropout prevents all-logits = -inf NaN edge case
    - HurstRouter adds a learned regime-aware logit bias on top of the gate
    """

    def __init__(self, context_dim=160, n_experts=4, hidden_dim=128, regime_dim=3):
        """
        Args:
            context_dim: Dimension of context vector (default 160)
            n_experts: Number of expert networks (default 4)
            hidden_dim: Hidden layer size for the gate (default 128)
            regime_dim: Extra dimensions for HMM posteriors (default 3)
        """
        super().__init__()
        self.context_dim = context_dim
        self.n_experts = n_experts

        # Context (160) + Sigma (1) + HMM γ (3) = 164
        input_dim = context_dim + 1 + regime_dim

        # Gate network: input_dim → hidden_dim → n_experts
        self.gate = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_experts)
        )

        # Hurst soft switch: additive logit bias keyed on H regime
        self.hurst_router = HurstRouter(n_experts)

    def forward(self, context, sigma, gamma, hurst=None, training=True, expert_dropout=0.05):
        """
        Sigmoid Gating with Two-Stage Expert Dropout + Hurst soft switch.

        Args:
            context: (B, N, context_dim) - context vectors from Phase 3
            sigma: (B, N) - local volatility
            gamma: (B, N, 3) - HMM regime posteriors [P(Bull), P(Bear), P(Crisis)]
            hurst: (B, N) - Hurst exponent per asset (None → neutral 0.5)
            training: bool - whether in training mode (enables dropout)
            expert_dropout: float - Probability that ANY dropout happens this pass

        Returns:
            gate_probs: (B, N, n_experts) - independent sigmoid gate values per expert
        """
        B, N, _ = context.shape

        # Concatenate context, sigma, and gamma: (B, N, context_dim + 1 + 3)
        gate_input = torch.cat([
            context,
            sigma.unsqueeze(-1),
            gamma
        ], dim=-1)

        # Base logits from context/sigma/gamma
        logits = self.gate(gate_input)   # (B, N, n_experts)

        # Hurst soft switch: add learned regime bias
        if hurst is None:
            hurst = torch.full((B, N), 0.5, device=context.device)
        logits = logits + self.hurst_router(hurst)   # additive, zero-init → starts neutral

        if training and expert_dropout > 0.0:
            # Two-stage dropout:
            # Stage 1: single coin flip per (B, N) – does dropout happen at all?
            should_drop = torch.rand(B, N, 1, device=logits.device) < expert_dropout  # (B, N, 1)
            # Stage 2: uniformly pick ONE expert index to drop
            drop_target = torch.randint(0, self.n_experts, (B, N, 1), device=logits.device)  # (B, N, 1)
            expert_range = torch.arange(self.n_experts, device=logits.device)  # (n_experts,)
            # drop_mask: True only for the one chosen expert AND only if should_drop is True
            drop_mask = should_drop & (expert_range == drop_target)  # (B, N, n_experts)
            logits = logits.masked_fill(drop_mask, float('-inf'))

        # Sigmoid gate: each expert is independent, values in (0, 1)
        gate_probs = torch.sigmoid(logits)

        # Defensive NaN guard (should never trigger with two-stage dropout)
        gate_probs = torch.nan_to_num(gate_probs, nan=0.5)

        return gate_probs

    def get_gate_entropy(self, gate_probs):
        """
        Calculate binary entropy per expert (for interpretability).
        High entropy (near 0.5) = uncertain. Low entropy (near 0 or 1) = saturated.

        Args:
            gate_probs: (B, N, n_experts) - sigmoid gate values

        Returns:
            (B, N, n_experts) - per-expert binary entropy
        """
        eps = 1e-8
        h = -(gate_probs * torch.log(gate_probs + eps)
              + (1 - gate_probs) * torch.log(1 - gate_probs + eps))
        return h
