"""
RMT Correlation Filter — Marchenko-Pastur eigenvalue cleaning.

Computes a noise-filtered correlation matrix from the input return window
and injects it as a structural prior bias into SpatialAttention scores.

Analogy to ALiBi: ALiBi adds recency bias to temporal scores;
RMTCorrelationFilter adds a cleaned structural bias to spatial scores.

Only `log_scale` is trainable — the eigendecomposition is a deterministic
structural operation. The model learns how much weight to give this prior.
"""

import math
import torch
import torch.nn as nn


class RMTCorrelationFilter(nn.Module):
    """
    Marchenko-Pastur RMT filter producing a (B, N, N) spatial attention bias.

    Steps per forward pass:
        1. Standardize the T-length return window per asset.
        2. Compute sample correlation matrix C = (1/T) X^T X.
        3. Eigendecompose C (symmetric → eigh, stable + fast).
        4. Zero out eigenvalues below the MP upper bound λ+.
        5. Reconstruct cleaned correlation C_clean = V diag(Λ_filtered) V^T.
        6. Scale by exp(log_scale) — the only learned parameter.
    """

    def __init__(self, prior_scale_init: float = 0.1):
        """
        Args:
            prior_scale_init: Initial magnitude of the RMT prior bias.
                              Small start ensures the filter is additive
                              and doesn't dominate learned attention early on.
        """
        super().__init__()
        self.log_scale = nn.Parameter(torch.tensor(math.log(prior_scale_init)))

    @staticmethod
    def _mp_threshold(N: int, T: int) -> float:
        """Marchenko-Pastur upper bound λ+ = (1 + sqrt(N/T))^2 (σ²=1)."""
        q = N / T
        return (1.0 + math.sqrt(q)) ** 2

    def forward(self, returns_window: torch.Tensor) -> torch.Tensor:
        """
        Args:
            returns_window: (B, T, N) — one feature channel (e.g. Wavelet_Trend_Norm)

        Returns:
            rmt_bias: (B, N, N) — cleaned correlation matrix scaled by exp(log_scale)
        """
        B, T, N = returns_window.shape

        # 1. Standardize per asset across the time window
        mean = returns_window.mean(dim=1, keepdim=True)          # (B, 1, N)
        std = returns_window.std(dim=1, keepdim=True).clamp(min=1e-6)
        X = (returns_window - mean) / std                         # (B, T, N)

        # 2. Sample correlation matrix: C = (1/T) X^T X  →  (B, N, N)
        corr = torch.bmm(X.transpose(1, 2), X) / T

        # 3. Eigendecompose (symmetric, ascending order)
        #    Detach so hard threshold discontinuity doesn't cause grad issues.
        with torch.no_grad():
            eigenvalues, eigenvectors = torch.linalg.eigh(corr)  # (B, N), (B, N, N)

            # 4. Marchenko-Pastur threshold — zero noise eigenvalues
            lambda_plus = self._mp_threshold(N, T)
            filtered = eigenvalues.clamp(min=0.0) * (eigenvalues > lambda_plus)

            # 5. Reconstruct: V @ diag(Λ_filtered) @ V^T
            #    eigenvectors * filtered unsqueezes broadcast diag across rows
            C_clean = torch.bmm(
                eigenvectors * filtered.unsqueeze(1),   # (B, N, N)
                eigenvectors.transpose(1, 2)            # (B, N, N)
            )

        # 6. Apply learned scale (differentiable — only trained parameter)
        return torch.exp(self.log_scale) * C_clean
