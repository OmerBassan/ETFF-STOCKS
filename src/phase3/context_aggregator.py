"""
Context Aggregator - Future Query Tokens
Cross-attention to create compressed context vectors
"""

import torch
import torch.nn as nn


class ContextAggregator(nn.Module):
    """
    Context Aggregator with 5 future query tokens
    
    This component:
    1. Defines 5 learnable "future" tokens (T+1, T+2, ..., T+5)
    2. Uses cross-attention: queries attend to 180-day history
    3. Produces 5 context vectors per asset
    4. These are flattened to 80-dim (5 × 16 = 80)
    
    The output is the "Situation Report" - a compressed representation
    of the market state for each asset.
    """
    
    def __init__(self, embed_dim=32, n_future=5, n_heads=1, dropout=0.1):
        """
        Args:
            embed_dim: Dimension of input (Identity 16 + Signal 16 = 32)
            n_future: Number of future prediction days (default 5)
            n_heads: Number of attention heads (default 1)
            dropout: Dropout probability
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.n_future = n_future
        self.n_heads = n_heads
        
        # Learnable future query tokens
        self.future_queries = nn.Parameter(torch.randn(n_future, embed_dim))
        nn.init.normal_(self.future_queries, mean=0.0, std=0.02)
        
        # Custom cross-attention
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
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
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        """
        Args:
            x: (B, T, N, D) - encoded history (32-dim)

        Returns:
            (B, N, 5, D) - future context tokens
        """
        B, T, N, D = x.shape

        # Fold assets into the batch dim so cross-attention runs in one shot.
        # (B, T, N, D) -> (B, N, T, D) -> (B*N, T, D)
        x_flat = x.permute(0, 2, 1, 3).reshape(B * N, T, D)

        # Expand learnable future queries to the merged batch dimension
        # (n_future, D) -> (B*N, n_future, D)
        queries = self.future_queries.unsqueeze(0).expand(B * N, -1, -1)

        Q = self.q_proj(queries)                                         # (B*N, 5, D)
        K = self.k_proj(x_flat)                                          # (B*N, T, D)
        V = self.v_proj(x_flat)                                          # (B*N, T, D)

        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / (D ** 0.5) # (B*N, 5, T)
        attn_weights = self.dropout(torch.softmax(attn_scores, dim=-1))

        attn_out = self.out_proj(torch.matmul(attn_weights, V))          # (B*N, 5, D)
        queries = self.norm(queries + attn_out)
        queries = self.norm2(queries + self.ffn(queries))                # (B*N, 5, D)

        # Unfold: (B*N, 5, D) -> (B, N, 5, D)
        return queries.reshape(B, N, self.n_future, D)
    
    def flatten_context(self, context):
        """
        Flatten 5 future tokens to 160-dim context vector
        
        Args:
            context: (B, N, 5, 32) - future context tokens
            
        Returns:
            (B, N, 160) - flattened context (5 × 32 = 160)
        """
        B, N, F, D = context.shape
        
        # Preserve all dimensions: (B, N, 5, 32) -> (B, N, 160)
        flattened = context.reshape(B, N, F * D)
        
        return flattened
