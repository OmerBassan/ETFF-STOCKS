"""
Temporal ALiBi Attention Block
Time-series attention with recency bias
"""

import torch
import torch.nn as nn
from .alibi import ALiBiAttention, SparseALiBiAttention


class TemporalSparseALiBiAttention(nn.Module):
    """
    Temporal sparse attention with ALiBi recency bias

    
    Processes each asset's time series independently with:
    1. ALiBi distance penalty (recent days weighted higher)
    2. Attention masking for missing data
    3. Residual connections and layer normalization
    
    This enforces "Recency Bias" - the model prioritizes current
    economic regime over distant history.
    """
    
    def __init__(self, embed_dim=17, n_heads=1, sparsity_factor=5.0, dropout=0.1):
        """
        Args:
            embed_dim: Dimension of input (1 return + 16 identity = 17)
            n_heads: Number of attention heads (must divide 17, so use 1)
            sparsity_factor: Controls number of active queries K = sparsity_factor * ln(T)
            dropout: Dropout probability
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.sparsity_factor = sparsity_factor
        
        # ALiBi attention
        self.attn = SparseALiBiAttention(
            embed_dim=embed_dim,
            n_heads=n_heads,
            sparsity_factor=sparsity_factor,
            dropout=dropout
        )
        
        # Layer normalization
        self.norm = nn.LayerNorm(embed_dim)
        
        # Feedforward network
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(embed_dim)
    
    def forward(self, x, mask=None):
        """
        Args:
            x: (B, T, N, D) - embedded features
            mask: (B, T, N) - attention mask (1=valid, 0=missing)

        Returns:
            (B, T, N, D) - temporally attended features
        """
        B, T, N, D = x.shape

        # Fold assets into the batch dim so all N assets are processed in one
        # kernel call instead of N sequential Python iterations.
        # (B, T, N, D) -> (B, N, T, D) -> (B*N, T, D)
        x_flat = x.permute(0, 2, 1, 3).reshape(B * N, T, D)

        mask_flat = None
        if mask is not None:
            # (B, T, N) -> (B, N, T) -> (B*N, T)
            mask_flat = mask.permute(0, 2, 1).reshape(B * N, T)

        attn_out = self.attn(x_flat, mask=mask_flat)       # (B*N, T, D)
        x_flat = self.norm(x_flat + attn_out)
        x_flat = self.norm2(x_flat + self.ffn(x_flat))

        # Unfold: (B*N, T, D) -> (B, N, T, D) -> (B, T, N, D)
        return x_flat.reshape(B, N, T, D).permute(0, 2, 1, 3)
