"""
ALiBi (Attention with Linear Biases) Mechanism
Implements geometric recency bias for temporal attention
"""

import torch
import torch.nn as nn
import math


def get_alibi_slopes(n_heads):
    """
    Calculate geometric slopes for ALiBi
    
    Formula: For head i, slope = 1 / 2^i
    Example for 8 heads: [1/2, 1/4, 1/8, 1/16, 1/32, 1/64, 1/128, 1/256]
    
    This creates a geometric sequence that ensures model stability
    while enforcing recency bias.
    
    Args:
        n_heads: Number of attention heads
        
    Returns:
        (n_heads,) tensor of slopes
    """
    # Calculate slopes: 2^(-i) for i in [1, 2, ..., n_heads]
    slopes = torch.tensor([2 ** (-i) for i in range(1, n_heads + 1)], dtype=torch.float32)
    return slopes


def apply_alibi_bias(attn_scores, slopes, mask=None):
    """
    Apply ALiBi distance penalty to attention scores
    
    Formula: Score = (q·k) - (m · |i-j|) + Mask[i,j]
    
    Where:
    - (q·k) is the raw attention score
    - m is the slope for this head
    - |i-j| is the distance between positions
    - Mask[i,j] = -inf if data is missing
    
    Args:
        attn_scores: (B, H, T, T) - raw attention scores (q·k)
        slopes: (H,) - geometric slopes per head
        mask: (B, T) - optional attention mask (1=valid, 0=missing)
        
    Returns:
        (B, H, T, T) - scores with ALiBi bias and mask applied
    """
    B, H, T, _ = attn_scores.shape
    device = attn_scores.device
    
    # Create distance matrix |i - j|
    # positions: [0, 1, 2, ..., T-1]
    positions = torch.arange(T, device=device, dtype=torch.float32)
    
    # Distance matrix: |i - j| for all pairs
    # Shape: (T, T)
    distance = torch.abs(positions.unsqueeze(0) - positions.unsqueeze(1))
    
    # Apply slopes: (H, 1, 1) * (T, T) → (H, T, T)
    # Negative because we want to penalize distant positions
    alibi_bias = -slopes.to(device).view(H, 1, 1) * distance.unsqueeze(0)
    
    # Add bias to attention scores: (B, H, T, T) + (1, H, T, T)
    attn_scores = attn_scores + alibi_bias.unsqueeze(0)
    
    # Apply attention mask if provided
    if mask is not None:
        # mask: (B, T) - 1 for valid, 0 for missing
        # Create pairwise mask: can attend if both positions are valid
        # (B, T, 1) * (B, 1, T) → (B, T, T)
        pairwise_mask = mask.unsqueeze(2) * mask.unsqueeze(1)
        
        # Prevent fully-masked rows from crashing softmax with -inf
        row_fully_masked = pairwise_mask.sum(dim=-1, keepdim=True) == 0
        pairwise_mask_safe = torch.where(row_fully_masked, torch.tensor(1.0, device=device), pairwise_mask)
        
        # Convert to attention mask: 0 → -inf, 1 → 0
        # (B, 1, T, T) to broadcast across heads
        attn_mask = torch.where(
            pairwise_mask_safe.unsqueeze(1) == 0,
            torch.tensor(float('-inf'), device=device),
            torch.tensor(0.0, device=device)
        )
        
        attn_scores = attn_scores + attn_mask
    
    return attn_scores


def apply_sparse_alibi_bias(attn_scores, slopes, q_idx, mask=None):
    """
    Apply ALiBi distance penalty to attention scores for SPARSE queries.
    
    In sparse attention, we only compute full attention for K active queries.
    To maintain correct geometric penalties, the distance matrix must use the
    original sequence indices of these K queries.
    
    Args:
        attn_scores: (B, H, K, T) - raw attention scores 
        slopes: (H,) - geometric slopes per head
        q_idx: (B, H, K) - original sequence indices [0, T-1] for each active query
        mask: (B, T) - optional attention mask (1=valid, 0=missing)
        
    Returns:
        (B, H, K, T) - scores with ALiBi bias and mask applied
    """
    B, H, K, T = attn_scores.shape
    device = attn_scores.device
    
    # Key positions: [0, 1, 2, ..., T-1]
    k_positions = torch.arange(T, device=device, dtype=torch.float32)
    
    # Distance matrix: |q_idx - k_pos|
    # q_idx is (B, H, K) -> (B, H, K, 1)
    # k_pos is (T,) -> (1, 1, 1, T)
    # Result: (B, H, K, T)
    distance = torch.abs(q_idx.unsqueeze(3).float() - k_positions.view(1, 1, 1, T))
    
    # Apply slopes: (1, H, 1, 1) * (B, H, K, T) -> (B, H, K, T)
    alibi_bias = -slopes.to(device).view(1, H, 1, 1) * distance
    
    # Add bias to attention scores
    attn_scores = attn_scores + alibi_bias
    
    # Apply attention mask if provided
    if mask is not None:
        # mask is (B, T) - 1 for valid, 0 for missing
        
        # 1. Get mask for the keys: (B, 1, 1, T)
        k_mask = mask.unsqueeze(1).unsqueeze(2)
        
        # 2. Get mask for the active queries: (B, H, K)
        # Expand mask to (B, H, T) and gather at q_idx
        mask_expanded = mask.unsqueeze(1).expand(-1, H, -1) # (B, H, T)
        q_mask = torch.gather(mask_expanded, 2, q_idx) # (B, H, K)
        
        # Pairwise mask: (B, H, K, 1) * (B, 1, 1, T) -> (B, H, K, T)
        pairwise_mask = q_mask.unsqueeze(3) * k_mask
        
        # Prevent fully-masked rows from crashing softmax with -inf
        row_fully_masked = pairwise_mask.sum(dim=-1, keepdim=True) == 0
        pairwise_mask_safe = torch.where(row_fully_masked, torch.tensor(1.0, device=device), pairwise_mask)
        
        # Convert to attention mask: 0 -> -inf, 1 -> 0
        attn_mask = torch.where(
            pairwise_mask_safe == 0,
            torch.tensor(float('-inf'), device=device),
            torch.tensor(0.0, device=device)
        )
        
        attn_scores = attn_scores + attn_mask
    
    return attn_scores

class ALiBiAttention(nn.Module):
    """
    Multi-head attention with ALiBi bias
    
    This is a wrapper around standard attention that adds:
    1. ALiBi recency bias (geometric distance penalty)
    2. Attention masking for missing data
    """
    
    def __init__(self, embed_dim, n_heads, dropout=0.1):
        """
        Args:
            embed_dim: Dimension of input embeddings
            n_heads: Number of attention heads
            dropout: Dropout probability
        """
        super().__init__()
        assert embed_dim % n_heads == 0, "embed_dim must be divisible by n_heads"
        
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.head_dim = embed_dim // n_heads
        
        # Q, K, V projections
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        self.dropout = nn.Dropout(dropout)
        
        # ALiBi slopes (registered as buffer, not a parameter)
        self.register_buffer('slopes', get_alibi_slopes(n_heads))
    
    def forward(self, x, mask=None):
        """
        Args:
            x: (B, T, D) - input sequence
            mask: (B, T) - attention mask (1=valid, 0=missing)
            
        Returns:
            (B, T, D) - attended output
        """
        B, T, D = x.shape
        
        # Project to Q, K, V
        Q = self.q_proj(x)  # (B, T, D)
        K = self.k_proj(x)
        V = self.v_proj(x)
        
        # Reshape for multi-head: (B, T, D) → (B, H, T, head_dim)
        Q = Q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention scores
        # (B, H, T, head_dim) @ (B, H, head_dim, T) → (B, H, T, T)
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        # Apply ALiBi bias and mask
        attn_scores = apply_alibi_bias(attn_scores, self.slopes, mask)
        
        # Softmax
        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        # (B, H, T, T) @ (B, H, T, head_dim) → (B, H, T, head_dim)
        attn_output = torch.matmul(attn_weights, V)
        
        # Reshape back: (B, H, T, head_dim) → (B, T, D)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, D)
        
        # Output projection
        output = self.out_proj(attn_output)
        
        return output

class SparseALiBiAttention(nn.Module):
    """
    Multi-head attention with Sparse mechanism (Top-K active queries) and ALiBi bias.
    This module uses O(L log L) approximation instead of O(L^2) for efficient long-term memory.
    """
    def __init__(self, embed_dim, n_heads, sparsity_factor=5.0, dropout=0.1):
        super().__init__()
        assert embed_dim % n_heads == 0, "embed_dim must be divisible by n_heads"
        
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.head_dim = embed_dim // n_heads
        self.sparsity_factor = sparsity_factor
        
        # Q, K, V projections
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        self.dropout = nn.Dropout(dropout)
        
        # ALiBi slopes
        self.register_buffer('slopes', get_alibi_slopes(n_heads))
    
    def forward(self, x, mask=None):
        B, T, D = x.shape
        
        # Project to Q, K, V
        Q = self.q_proj(x)  # (B, T, D)
        K = self.k_proj(x)
        V = self.v_proj(x)
        
        # Reshape for multi-head: (B, T, D) -> (B, H, T, head_dim)
        Q = Q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        
        # Determine Top-K based on sparsity_factor * ln(T)
        top_k = int(self.sparsity_factor * math.log(max(T, 1)))
        top_k = max(1, min(top_k, T))
        
        if top_k >= T:
            # Fall back to dense attention if sequence is very short
            attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
            attn_scores = apply_alibi_bias(attn_scores, self.slopes, mask)
            attn_weights = torch.softmax(attn_scores, dim=-1)
            
            attn_weights = self.dropout(attn_weights)
            attn_output = torch.matmul(attn_weights, V)
        else:
            # 1. Sample U keys to estimate query "activeness"
            # In Informer, U = c * ln(L), we just use U = top_k for simplicity
            U = top_k
            device = x.device
            u_idx = torch.randperm(T, device=device)[:U]
            
            # K_sample: (B, H, U, head_dim)
            K_sample = K[:, :, u_idx, :]
            
            # 2. Compute activeness score M_i for all queries
            # sample_scores: (B, H, T, U)
            sample_scores = torch.matmul(Q, K_sample.transpose(-2, -1)) / math.sqrt(self.head_dim)
            
            max_score, _ = torch.max(sample_scores, dim=-1) # (B, H, T)
            mean_score = torch.mean(sample_scores, dim=-1)  # (B, H, T)
            # M_i identifies queries that have strong local correlations
            M = max_score - mean_score # (B, H, T)
            
            # Penalize padded queries so they aren't selected in top_k
            if mask is not None:
                mask_expanded = mask.unsqueeze(1).expand(-1, self.n_heads, -1)
                M = M.masked_fill(mask_expanded == 0, float('-inf'))
            
            # 3. Select Top K active queries
            _, q_idx = torch.topk(M, top_k, dim=-1) # (B, H, top_k)
            
            # Gather active queries: (B, H, top_k, head_dim)
            q_idx_expanded = q_idx.unsqueeze(-1).expand(-1, -1, -1, self.head_dim)
            Q_active = torch.gather(Q, 2, q_idx_expanded)
            
            # 4. Compute full attention ONLY for active queries against all keys
            # (B, H, top_k, head_dim) @ (B, H, head_dim, T) -> (B, H, top_k, T)
            attn_scores_active = torch.matmul(Q_active, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
            
            # Apply Sparse ALiBi bias using original sequence indices
            attn_scores_active = apply_sparse_alibi_bias(attn_scores_active, self.slopes, q_idx, mask)
            
            # Softmax & Dropout
            attn_weights_active = torch.softmax(attn_scores_active, dim=-1)
            
            attn_weights_active = self.dropout(attn_weights_active)
            
            # Multiply by Values
            # (B, H, top_k, T) @ (B, H, T, head_dim) -> (B, H, top_k, head_dim)
            attn_output_active = torch.matmul(attn_weights_active, V)
            
            # 5. Scatter results back. 
            # Lazy queries maintain their local original internal projection (self-attention fallback)
            # as requested by user ("original features" rather than moving average mean of V).
            attn_output = V.clone() # (B, H, T, head_dim)
            attn_output.scatter_(2, q_idx_expanded, attn_output_active)

        # Reshape back: (B, H, T, head_dim) -> (B, T, D)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, D)
        
        # Output projection
        output = self.out_proj(attn_output)
        
        return output

