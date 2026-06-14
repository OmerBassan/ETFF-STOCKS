"""
Spatial Attention Block
Cross-asset attention within each timeframe
"""

import torch
import torch.nn as nn


import math

class SpatialAttention(nn.Module):
    """
    Dual-Channel "Absolute" Spatial Attention
    
    Splits spatial routing into two specialized logic paths:
    1. Channel A (Directional): Standard Softmax(QK^T) for parallel assets.
    2. Channel B (Magnitude/Inverse): Softmax(|QK^T|) to capture inverse correlations.
    
    Vectorized to process all timeframes simultaneously for maximum GPU efficiency.
    """
    
    def __init__(self, embed_dim=32, n_heads=1, dropout=0.1):
        """
        Args:
            embed_dim: Dimension of input (Identity 16 + Signal 16 = 32)
            n_heads: Number of attention heads per channel
            dropout: Dropout probability
        """
        super().__init__()
        assert embed_dim % 2 == 0, "embed_dim must be even for dual-channel split"
        
        self.embed_dim = embed_dim
        self.channel_dim = embed_dim // 2
        
        assert self.channel_dim % n_heads == 0, "channel_dim must divide n_heads"
        self.n_heads = n_heads
        self.head_dim = self.channel_dim // n_heads
        
        # Channel A (Directional)
        self.q_a = nn.Linear(embed_dim, self.channel_dim)
        self.k_a = nn.Linear(embed_dim, self.channel_dim)
        self.v_a = nn.Linear(embed_dim, self.channel_dim)
        
        # Channel B (Absolute / Magnitude)
        self.q_b = nn.Linear(embed_dim, self.channel_dim)
        self.k_b = nn.Linear(embed_dim, self.channel_dim)
        self.v_b = nn.Linear(embed_dim, self.channel_dim)
        
        # Fusion projection
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        self.dropout = nn.Dropout(dropout)
        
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
    
    def forward(self, x, mask=None, rmt_bias=None, active_mask=None):
        """
        Args:
            x:           (B, T, N, D) - embedded features
            mask:        (B, T, N) - temporal attention mask (1=valid, 0=missing)
            rmt_bias:    (B, N, N) - RMT-cleaned correlation prior (optional)
            active_mask: (B, N) bool - True for real assets, False for N_max padding.
                         Padding nodes are masked out of attention so they neither
                         receive nor contribute information (no gradient leak).

        Returns:
            (B, T, N, D) - spatially attended features
        """
        B, T, N, D = x.shape
        device = x.device
        
        # Reshape to process all timeframes simultaneously (Vectorized)
        x_flat = x.reshape(B * T, N, D)  # (B*T, N, D)
        
        # --- Multi-Head Reshape Helper ---
        def reshape_to_heads(tensor):
            # (B*T, N, channel_dim) -> (B*T, N, H, head_dim) -> (B*T, H, N, head_dim)
            return tensor.view(B * T, N, self.n_heads, self.head_dim).transpose(1, 2)
            
        # ==========================================
        # Channel A (Directional)
        # ==========================================
        Q_a = reshape_to_heads(self.q_a(x_flat))
        K_a = reshape_to_heads(self.k_a(x_flat))
        V_a = reshape_to_heads(self.v_a(x_flat))
        
        # Standard Softmax(QK^T)
        # (B*T, H, N, head_dim) @ (B*T, H, head_dim, N) -> (B*T, H, N, N)
        scores_a = torch.matmul(Q_a, K_a.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        # ==========================================
        # Channel B (Absolute/Magnitude)
        # ==========================================
        Q_b = reshape_to_heads(self.q_b(x_flat))
        K_b = reshape_to_heads(self.k_b(x_flat))
        V_b = reshape_to_heads(self.v_b(x_flat))
        
        # Softmax(|QK^T|)
        raw_scores_b = torch.matmul(Q_b, K_b.transpose(-2, -1))
        scores_b = torch.abs(raw_scores_b) / math.sqrt(self.head_dim)
        
        # ==========================================
        # RMT Structural Prior Bias
        # ==========================================
        if rmt_bias is not None:
            # rmt_bias: (B, N, N) → (B*T, 1, N, N) to broadcast over heads
            rmt_flat = (
                rmt_bias.unsqueeze(1)                    # (B, 1, N, N)
                .expand(B, T, N, N)                      # (B, T, N, N)
                .reshape(B * T, 1, N, N)                 # (B*T, 1, N, N)
            )
            scores_a = scores_a + rmt_flat
            scores_b = scores_b + rmt_flat

        # ==========================================
        # Apply Masking
        # ==========================================
        if mask is not None:
            # mask: (B, T, N) -> (B*T, N)
            mask_flat = mask.view(B * T, N)

            # Pairwise mask: (B*T, N, 1) * (B*T, 1, N) -> (B*T, N, N)
            pairwise_mask = mask_flat.unsqueeze(2) * mask_flat.unsqueeze(1)

            # Prevent fully-masked rows from crashing softmax with -inf (causes NaN gradients)
            row_fully_masked = pairwise_mask.sum(dim=-1, keepdim=True) == 0
            pairwise_mask_safe = torch.where(row_fully_masked, torch.tensor(1.0, device=device), pairwise_mask)

            # Convert to additive mask: (B*T, 1, N, N)
            attn_mask = torch.where(
                pairwise_mask_safe.unsqueeze(1) == 0,
                torch.tensor(float('-inf'), device=device),
                torch.tensor(0.0, device=device)
            )

            scores_a = scores_a + attn_mask
            scores_b = scores_b + attn_mask

        # N_max padding mask — prevent active nodes from attending TO inactive
        # nodes (column mask only). Inactive node ROWS are left unmasked to avoid
        # softmax(all-inf) = NaN; their output is explicitly zeroed below instead.
        if active_mask is not None:
            am = active_mask.float()                          # (B, N)  1=active,0=pad
            # Column-only mask: (B, 1, 1, N) → broadcast to (B*T, 1, N, N)
            col_mask = (am.unsqueeze(1).unsqueeze(2)          # (B, 1, 1, N)
                        .expand(B, T, N, N)
                        .reshape(B * T, 1, N, N))
            col_bias = torch.where(
                col_mask == 0,
                torch.tensor(float('-inf'), device=device),
                torch.tensor(0.0, device=device)
            )
            scores_a = scores_a + col_bias
            scores_b = scores_b + col_bias
            
        # ==========================================
        # Attended Values Calculation
        # ==========================================
        weights_a = self.dropout(torch.softmax(scores_a, dim=-1))
        out_a = torch.matmul(weights_a, V_a)  # (B*T, H, N, head_dim)
        
        weights_b = self.dropout(torch.softmax(scores_b, dim=-1))
        out_b = torch.matmul(weights_b, V_b)  # (B*T, H, N, head_dim)
        
        # Reshape back to (B*T, N, channel_dim)
        out_a = out_a.transpose(1, 2).contiguous().view(B * T, N, self.channel_dim)
        out_b = out_b.transpose(1, 2).contiguous().view(B * T, N, self.channel_dim)
        
        # ==========================================
        # Channel Fusion 
        # ==========================================
        # Concatenate channels: (B*T, N, D)
        fused = torch.cat([out_a, out_b], dim=-1)
        
        # Final projection 
        attn_out = self.out_proj(fused)  # (B*T, N, D)
        
        # Restore time dimension
        attn_out = attn_out.view(B, T, N, D)
        
        # ==========================================
        # Feedforward & Norm
        # ==========================================
        x_norm1 = self.norm(x + attn_out)
        ffn_out = self.ffn(x_norm1)
        x_out = self.norm2(x_norm1 + ffn_out)

        # Zero inactive node outputs (N_max padding). The column mask above
        # prevents active→inactive attention, but inactive nodes themselves
        # may have non-zero outputs (they attend over active columns). Zeroing
        # here makes their embedding rows receive zero gradient.
        if active_mask is not None:
            # active_mask: (B, N) → (B, 1, N, 1) for broadcast over (B, T, N, D)
            x_out = x_out * active_mask.float().unsqueeze(1).unsqueeze(-1)

        return x_out

