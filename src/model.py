"""
ETF Forecaster — Pure Spatio-Temporal Backbone + MoE Engine (V1.0)

Architecture:
    Raw Input [B, T, N, 5]
    → Signal Projection        [B, T, N, 16]
    → Temporal ALiBi Attention [B, T, N, 16]
    → Spatial Attention        [B, T, N, 16]
    → Context Aggregator       [B, N, 5, 16]
    → Flatten                  [B, N, 80]
    → MoE Gate + Experts       [B, N, 1]
    → Volatility Rescaling     [B, 1, N]
"""

import torch
import torch.nn as nn
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from phase3.asset_embedding import AssetEmbedding
from phase3.spatial_attention import SpatialAttention
from phase3.temporal_attention import TemporalSparseALiBiAttention
from phase3.context_aggregator import ContextAggregator
from phase3.rmt_filter import RMTCorrelationFilter
from phase4.moe_gate import MoEGate
from phase4.experts import ExpertEnsemble, rescale_predictions


class ETFForecaster(nn.Module):
    """
    Pure Spatio-Temporal ETF Forecasting Model.

    Phase 3 (Backbone):
        Signal Projection → Temporal ALiBi → Spatial Attention → Context Aggregator
        Output: context [B, N, 80]

    Phase 4 (MoE Engine):
        Context [B, N, 80] + Sigma [B, N]
        → Gate (sigmoid, 4 experts) → Expert MLPs [256→128→1]
        → Volatility Rescaling → Predictions [B, 1, N]
    """

    def __init__(
        self,
        n_assets=97,          # kept for backward compat with checkpoint loading; unused
        sub_embed_dim=16,
        n_input_features=6,   # [Wavelet_Trend, Wavelet_Medium, Wavelet_Short, Wavelet_HF, Volume, Residual_Normalized]
        spatial_heads=1,
        temporal_heads=1,
        context_n_future=5,   # 5 future tokens
        pred_n_future=1,      # single 5d cumulative residual head
        n_experts=4,          # 3 regimes + 1 free learner; n_experts=1 ⇒ single-MLP head
        expert_hidden=[256, 128],
        gate_hidden=128,
        dropout=0.2,
        single_head=None,     # None ⇒ infer from n_experts (1 → single head)
    ):
        """
        Args:
            n_assets:         Unused; kept for backward-compat checkpoint loading.
            sub_embed_dim:    Signal projection dimension (16).
            spatial_heads:    Heads for spatial attention.
            temporal_heads:   Heads for temporal attention.
            context_n_future: Context token count (5).
            pred_n_future:    Prediction heads (1: single 5d cumulative residual).
            n_experts:        Number of expert networks. 1 ⇒ single-MLP head (Phase B:
                              the MoE experts were proven clones, A2 — no gate, no
                              expert ensemble, no gamma/diversity loss).
            expert_hidden:    Hidden dims per expert (= the single head's dims).
            gate_hidden:      Hidden dim for MoE gate (ignored when single_head).
            dropout:          Dropout probability.
            single_head:      Force single-MLP head. None infers from n_experts==1.
        """
        super().__init__()

        self.n_assets = n_assets
        self.sub_embed_dim = sub_embed_dim
        self.n_input_features = n_input_features
        self.context_n_future = context_n_future
        self.pred_n_future = pred_n_future
        self.single_head = (n_experts == 1) if single_head is None else single_head

        # local_dim = 16 (signal projection only; identity embedding dropped)
        local_dim = sub_embed_dim
        # context_dim = 5 tokens × 16 dims = 80
        context_dim = context_n_future * local_dim

        # ── Phase 3: Backbone ─────────────────────────────────────────────
        self.rmt_filter = RMTCorrelationFilter(prior_scale_init=0.1)

        self.asset_embed = AssetEmbedding(
            embed_dim=sub_embed_dim,
            n_input_channels=n_input_features
        )

        self.temporal_attn = TemporalSparseALiBiAttention(
            embed_dim=local_dim,
            n_heads=temporal_heads,
            sparsity_factor=2.0, # ln(180) ~ 5.2. 2.0 * 5.2 = 10 top-k active queries. Saves computing!
            dropout=dropout
        )

        self.spatial_attn = SpatialAttention(
            embed_dim=local_dim,
            n_heads=spatial_heads,
            dropout=dropout
        )

        self.context_agg = ContextAggregator(
            embed_dim=local_dim,
            n_future=context_n_future,
            n_heads=1,
            dropout=dropout
        )

        # ── Phase 4: prediction head ──────────────────────────────────────
        if self.single_head:
            # Phase B: one MLP, same size as a single former expert. No gate, no
            # ensemble, no gamma. forward() still returns the 4-tuple shape with
            # gate_probs/all_expert_preds = None so every call site stays unchanged.
            from phase4.experts import Expert
            self.gate = None
            self.experts = None
            self.head = Expert(
                input_dim=context_dim,
                hidden_dims=expert_hidden,
                output_dim=pred_n_future,
                dropout=dropout,
            )
        else:
            self.gate = MoEGate(
                context_dim=context_dim,
                n_experts=n_experts,
                hidden_dim=gate_hidden
            )

            self.experts = ExpertEnsemble(
                n_experts=n_experts,
                input_dim=context_dim,
                hidden_dims=expert_hidden,
                output_dim=pred_n_future,
                dropout=dropout
            )
            self.head = None

    def forward(self, features, mask, sigma, gamma=None, hurst=None, training=True,
                sigma_gate=None, active_mask=None):
        """
        Forward pass.

        Args:
            features:    (B, T, N, 5) — [Wavelet_Trend, Wavelet_Medium, Wavelet_Short, Volume, Residual_Normalized]
            mask:        (B, T, N) — temporal attention mask (1=valid, 0=missing)
            sigma:       (B, N)    — TARGET-space volatility (Residual_Sigma) for rescaling.
            gamma:       (B, N, 3) — HMM regime posteriors [P(Bull), P(Bear), P(Crisis)]
            hurst:       (B, N)    — Hurst exponent per asset (None → neutral 0.5)
            training:    bool      — enables gate expert-dropout
            sigma_gate:  (B, N)   — RAW return volatility for the MoE gate. Defaults to sigma.
            active_mask: (B, N) bool — True for real assets, False for N_max padding slots.
                         Inactive nodes are masked out of SpatialAttention and should
                         receive no capital in Phase 6 (sigma=0 handles that).

        Returns:
            predictions:      (B, 1, N) — 5d cumulative residual forecast (rescaled)
            gate_probs:       (B, N, n_experts) — sigmoid gate values
            context:          (B, N, 80) — context vectors
            all_expert_preds: (B, N, n_experts, 1) — raw predictions from each expert
        """
        B, T, N, _ = features.shape

        # Gate keys off raw return volatility (regime signal); prediction rescale
        # uses the target-space sigma. They coincide unless sigma_gate is given.
        if sigma_gate is None:
            sigma_gate = sigma

        # Handle missing gamma (fallback to uniform/zeros if not provided)
        if gamma is None:
            gamma = torch.zeros(B, N, 3, device=features.device)

        # 0. RMT structural prior — cleaned correlation from trend channel (B, N, N)
        rmt_bias = self.rmt_filter(features[:, :, :, 0])

        # 1. Project raw signal: (B, T, N, 16)
        x = self.asset_embed(features)

        # 2. Temporal ALiBi Attention (32-dim)
        x = self.temporal_attn(x, mask)

        # 3. Spatial Attention with RMT prior (32-dim) + N_max active_mask
        x = self.spatial_attn(x, mask, rmt_bias=rmt_bias, active_mask=active_mask)

        # 4. Context aggregation (5 future query tokens)
        future_context = self.context_agg(x)     # (B, N, 5, 32)

        # 5. Flatten to 80-dim context (5 tokens × 16 dims)
        context = self.context_agg.flatten_context(future_context)  # (B, N, 80)

        if self.single_head:
            # Phase B single-MLP head: no gate, no ensemble, no regime gamma.
            normalized_preds = self.head(context)            # (B, N, 1)
            gate_probs = None
            all_expert_preds = None
        else:
            # 6. Gate routing (with Hurst soft switch) — raw-vol regime signal
            gate_probs = self.gate(
                context, sigma_gate, gamma, hurst=hurst, training=training
            )
            # 7. Expert predictions (weighted sum + individual predictions)
            normalized_preds, all_expert_preds = self.experts(
                context, gate_probs
            )

        # 8. Rescale by local volatility
        predictions = rescale_predictions(normalized_preds, sigma)

        # Transpose to (B, 2, N) for consistency with target format
        predictions = predictions.transpose(1, 2)

        return predictions, gate_probs, context, all_expert_preds

    def predict(self, features, mask, sigma, hurst=None, sigma_gate=None,
               active_mask=None, gamma=None):
        """
        Inference mode (no training noise, no expert dropout).

        Args:
            features:    (B, T, N, 5)
            mask:        (B, T, N)
            sigma:       (B, N) — Residual_Sigma for rescaling
            hurst:       (B, N) — optional
            sigma_gate:  (B, N) — raw return sigma for the gate
            active_mask: (B, N) bool — N_max padding mask (optional)
            gamma:       (B, N, 3) — regime posteriors for the gate. Pass the same
                         γ proxy used in training (phase4.regime_proxy) so the gate's
                         regime input matches train; None → zeros (train/serve skew).

        Returns:
            predictions: (B, 1, N)
            gate_weights: (B, N, n_experts)
        """
        self.eval()
        with torch.no_grad():
            predictions, gate_probs, _, _ = self.forward(
                features, mask, sigma, gamma=gamma, hurst=hurst, training=False,
                sigma_gate=sigma_gate, active_mask=active_mask
            )
        return predictions, gate_probs

    def get_num_parameters(self):
        """Count total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
