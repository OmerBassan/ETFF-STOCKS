"""
Expert Networks - MLP Predictors
4 independent experts that predict the 5d cumulative residual Z-score.
"""

import torch
import torch.nn as nn


class Expert(nn.Module):
    """
    Single Expert Network (MLP).

    Receives the 80-dim context (5 tokens × 16 dims) and predicts a single
    normalized Z-score: the 5d cumulative residual return.
    """

    def __init__(self, input_dim=80, hidden_dims=[256, 128], output_dim=1, dropout=0.2):
        """
        Args:
            input_dim:   Context dimension (80 = 5 tokens × 16 dims).
            hidden_dims: Hidden layer sizes.
            output_dim:  Prediction points (1: single 5d head).
            dropout:     Dropout probability.
        """
        super().__init__()

        layers = []
        curr_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(curr_dim, h_dim),
                nn.LayerNorm(h_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            ])
            curr_dim = h_dim
        
        layers.append(nn.Linear(curr_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, context):
        """
        Args:
            context: (B, N, 80) - context vectors

        Returns:
            (B, N, 1) - normalized prediction Z-score (5d cumulative residual)
        """
        return self.net(context)


class ExpertEnsemble(nn.Module):
    """
    Ensemble of Expert Networks — All Always Active

    All experts run on every forward pass.
    Gate values (sigmoid) weight each expert's contribution independently.
    No top-k selection, no expert starvation.
    """

    def __init__(self, n_experts=4, **expert_kwargs):
        """
        Args:
            n_experts: Number of experts (default 4)
            **expert_kwargs: Arguments for Expert constructor
        """
        super().__init__()
        self.n_experts = n_experts

        self.experts = nn.ModuleList([
            Expert(**expert_kwargs) for _ in range(n_experts)
        ])

    def forward(self, context, gate_probs):
        """
        Run all experts and combine with sigmoid gate weights.

        Args:
            context:    (B, N, 80) — context vectors
            gate_probs: (B, N, n_experts) — independent sigmoid gate values

        Returns:
            weighted_preds:  (B, N, 1) — combined forecast
            all_predictions: (B, N, n_experts, 1) — raw forecast from each expert
        """
        # Run all experts: list of (B, N, 1), stacked to (B, N, n_experts, 1)
        all_predictions = torch.stack(
            [expert(context) for expert in self.experts], dim=2
        )  # (B, N, n_experts, 1)

        # Normalize gate weights so they sum to 1 (like a softmax but from sigmoids)
        gate_weights = gate_probs / (gate_probs.sum(dim=-1, keepdim=True) + 1e-8)  # (B, N, n_experts)
        weighted_preds = (all_predictions * gate_weights.unsqueeze(-1)).sum(dim=2)  # (B, N, 1)

        return weighted_preds, all_predictions

    def get_all_predictions(self, context):
        """
        Args:
            context: (B, N, 80)

        Returns:
            (B, N, n_experts, 1) — predictions from all experts
        """
        return torch.stack(
            [expert(context) for expert in self.experts], dim=2
        )


def rescale_predictions(normalized_preds, sigma):
    """
    Rescale normalized Z-score predictions by local volatility.

    Args:
        normalized_preds: (B, N, 1) — Z-score prediction
        sigma:            (B, N)    — local volatility

    Returns:
        (B, N, 1) — sigma-scaled predictions
    """
    return normalized_preds * sigma.unsqueeze(-1)
