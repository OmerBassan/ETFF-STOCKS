"""
Asset Embedding Layer - Signal Projection
Projects per-asset input channels into the model's local embedding space.
"""

import torch
import torch.nn as nn


class AssetEmbedding(nn.Module):
    """
    Projects raw per-asset feature channels into the model's local embedding space.

    The former per-stock identity (nn.Embedding) has been removed: in multi-sector
    training the asset ordering is alphabetical within each sector batch, so slot k
    maps to a different company in every sector — the table learned a slot artifact,
    not a stock identity. Signal channels (factor loadings, z-scores, residuals)
    already carry all valid stock-specific information in a causal, transferable way.

    Output: (B, T, N, embed_dim) — signal projection only.
    """

    def __init__(self, embed_dim=16, n_input_channels=5):
        """
        Args:
            embed_dim:        Embedding dimension (output per asset per timestep).
            n_input_channels: Number of input feature channels per asset per timestep.
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.n_input_channels = n_input_channels

        self.signal_projection = nn.Linear(n_input_channels, embed_dim)
        nn.init.xavier_uniform_(self.signal_projection.weight)

    def forward(self, features):
        """
        Args:
            features: (B, T, N, C) — input feature channels

        Returns:
            (B, T, N, embed_dim) — projected signal
        """
        B, T, N, C = features.shape
        assert C == self.n_input_channels, f"Expected {self.n_input_channels} channels, got {C}"
        return self.signal_projection(features)
