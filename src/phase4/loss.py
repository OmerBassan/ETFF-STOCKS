"""
Anomaly Hybrid Loss Function
Magnitude anomaly-detection loss for the single 5-day cumulative-residual head.

Restructured 2026-06-14 (Direction-B anomaly objective). The directional-trading
legacy (CCC, cosine-trend, cross-section var, Pearson-IC, MoE regime/diversity, and
the diffuse tau=1.0 soft-rank Rank-IC) has been PURGED. The model now learns the
MAGNITUDE / exceedance of idiosyncratic deviation, selected and judged on ROC-AUC
lift over the trailing-vol baseline. See RESEARCH_NOTES.md for the literature basis.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VectorTrendLoss(nn.Module):
    """
    Anomaly Hybrid Loss — three complementary terms, all in Z-score space (the trainer
    passes Z-score targets + sigma so pred is normalised internally, O(1)).

    Active components:
    1. L_bce   (λ=1.0): Exceedance classification. The standardized realized magnitude
                  is binarised at `bce_threshold` (anomaly = |z| > 1.5σ) and the head
                  output is treated as the logit. BCEWithLogitsLoss with `pos_weight`
                  (default 10) heavily penalises MISSED anomalies, countering the class
                  imbalance that would otherwise collapse the head to "predict 0".
                  Directly optimises the exceedance objective we are judged on (val_auc).
    2. L_rank  (λ=1.0): Focused pairwise MarginRankingLoss. Applied ONLY to the top
                  `rank_top_frac` (default 50%) of assets by realized magnitude — the
                  model spends no gradient ranking the noise floor. Replaces the
                  saturating tau=1.0 soft-rank Spearman.
    3. L_hard  (λ=0.5): Hard mining on the top-K LARGEST-magnitude movers (100% of the
                  budget, no quiet-asset mining). Anchors the continuous intensity of
                  the anomaly so the ordering has a calibrated scale.

    Component interaction (no conflicts — all pull "predict large for anomalous assets"):
      L_bce  : is it an anomaly?        (classification / detection)
      L_rank : which anomalies rank higher? (ordering, focused on the real movers)
      L_hard : how intense is it?        (continuous magnitude anchor on the extremes)
    """

    def __init__(
        self,
        lambda_bce=1.0,
        lambda_rank=1.0,
        lambda_hard=0.5,
        pos_weight=10.0,
        bce_threshold=1.5,
        rank_top_frac=0.5,
        rank_margin=0.5,
        huber_delta=1.0,
        abs_target=True,
        **legacy,
    ):
        """
        Args:
            lambda_bce/rank/hard: term weights (anomaly spec: 1.0 / 1.0 / 0.5).
            pos_weight:    BCEWithLogitsLoss positive-class weight (missed-anomaly penalty).
            bce_threshold: standardized-magnitude cutoff that defines an anomaly (|z| > 1.5).
            rank_top_frac: fraction of assets (by realized magnitude) the ranking term acts on.
            rank_margin:   MarginRankingLoss margin (z-units).
            huber_delta:   Huber delta for the hard-mining magnitude anchor.
            abs_target:    must mirror the dataset abs_target flag (anomaly mode = True).
            **legacy:      absorbs retired directional weights (lambda_dist/ccc/trend/var/
                           regime/diversity/ic/rank_ic, rank_ic_day, rank_ic_tau, omega_*)
                           so existing call sites keep constructing without error. Inert.
        """
        super().__init__()
        self.lambda_bce    = lambda_bce
        self.lambda_rank   = lambda_rank
        self.lambda_hard   = lambda_hard
        self.pos_weight    = pos_weight
        self.bce_threshold = bce_threshold
        self.rank_top_frac = rank_top_frac
        self.rank_margin   = rank_margin
        self.huber_delta   = huber_delta
        self.abs_target    = abs_target
        # Retired directional-legacy kwargs are stored (inert) so notebook / main_train
        # call sites that still pass them don't raise. They no longer affect the loss.
        self._legacy = legacy
        for k, v in legacy.items():
            setattr(self, k, v)

    # ── L_rank: focused pairwise margin ranking ────────────────────────────────
    def _focused_margin_rank(self, p0, t0, valid):
        """
        MarginRankingLoss over pairs drawn ONLY from the top `rank_top_frac` of assets
        by realized magnitude (per day). For a pair with t_i > t_j we require
        p_i > p_j by `rank_margin`. Ties (t_i == t_j) are dropped.

        Args:
            p0:    (B, N) standardized predictions
            t0:    (B, N) standardized realized magnitudes (>= 0 in anomaly mode)
            valid: (B, N) bool mask of real (non-padded) assets
        """
        B = p0.shape[0]
        device = p0.device
        losses = []
        for b in range(B):
            vb = valid[b]
            nv = int(vb.sum())
            if nv < 4:
                continue
            pv = p0[b][vb]
            tv = t0[b][vb]
            # Restrict to the top fraction by realized magnitude (skip the noise floor).
            kk = max(2, int(round(nv * self.rank_top_frac)))
            top_idx = torch.topk(tv, k=kk).indices
            ps, ts = pv[top_idx], tv[top_idx]
            # All unordered pairs i<j within the focused subset.
            ii, jj = torch.triu_indices(kk, kk, offset=1, device=device)
            sign = torch.sign(ts[ii] - ts[jj])      # +1 if t_i>t_j, -1 if <, 0 tie
            nz = sign != 0
            if int(nz.sum()) == 0:
                continue
            losses.append(F.margin_ranking_loss(
                ps[ii][nz], ps[jj][nz], sign[nz],
                margin=self.rank_margin, reduction='mean'))
        if not losses:
            return torch.tensor(0.0, device=device)
        return torch.stack(losses).mean()

    # ── L_hard: top-K extreme-magnitude mining (continuous intensity anchor) ────
    def _hard_mining(self, z_pred, target, valid):
        """
        100% of the mining budget on the TOP-2k largest-magnitude movers (the actual
        anomalies); no bottom-k quiet-asset mining. Padded (invalid) assets are
        nan-sentinel'd so topk can never select them.

        Args:
            z_pred: (B, N, 1) standardized predictions
            target: (B, N, 1) standardized realized magnitudes
            valid:  (B, N) bool mask
        """
        B, N, _ = z_pred.shape
        t0 = target[..., 0]
        rises = t0.clone().masked_fill(~valid, float('nan'))
        k = min(5, N // 2)
        if k < 1:
            return torch.tensor(0.0, device=z_pred.device)

        losses = []
        for b in range(B):
            r = rises[b]
            nv = int(torch.isfinite(r).sum())
            kb2 = min(k * 2, nv - 1)
            if kb2 < 1:
                continue
            idx = torch.topk(r.nan_to_num(nan=0.0), k=kb2).indices
            ep = z_pred[b].index_select(0, idx)
            et = target[b].index_select(0, idx)
            losses.append(F.huber_loss(ep, et, delta=self.huber_delta))
        if not losses:
            return torch.tensor(0.0, device=z_pred.device)
        return torch.stack(losses).mean()

    def forward(self, pred, target, gate_probs=None, gate_weights=None,
                all_expert_preds=None, gamma=None, sigma=None):
        """
        Args:
            pred:    (B, N, 1) — sigma-scaled 5d prediction
            target:  (B, N, 1) — Z-score 5d cumulative magnitude target (>= 0, abs mode)
            sigma:   (B, N)    — local volatility (un-scales pred to Z-score)
            gate_probs / gate_weights / all_expert_preds / gamma:
                     accepted for call-site compatibility; ignored (no MoE in anomaly mode).

        Returns:
            total_loss: scalar
            loss_dict:  per-component breakdown
        """
        B, N, _H = pred.shape

        # Normalise sigma-scaled pred to Z-score so all terms are O(1) (sigma cancels
        # with the engine's target_z = target/sigma).
        if sigma is not None:
            z_pred = pred / sigma.unsqueeze(-1).clamp(min=1e-8)
            valid  = sigma > 1e-8           # (B, N) bool
        else:
            z_pred = pred
            valid  = torch.ones(B, N, device=pred.device, dtype=torch.bool)
        valid_f = valid.float()
        n_valid = valid_f.sum().clamp(min=1.0)

        p0 = z_pred[..., 0]    # (B, N) standardized magnitude prediction = BCE logit
        t0 = target[..., 0]    # (B, N) standardized realized magnitude target

        # 1. L_bce: exceedance classification with imbalance-corrected positive weight.
        target_bin = (t0 > self.bce_threshold).float()
        pos_w = torch.as_tensor(self.pos_weight, device=pred.device, dtype=p0.dtype)
        bce = F.binary_cross_entropy_with_logits(
            p0, target_bin, pos_weight=pos_w, reduction='none')
        l_bce = (bce * valid_f).sum() / n_valid

        # 2. L_rank: focused pairwise margin ranking on the top-magnitude assets only.
        l_rank = self._focused_margin_rank(p0, t0, valid)

        # 3. L_hard: continuous-intensity anchor on the top-K extreme movers.
        l_hard = self._hard_mining(z_pred, target, valid)

        total_loss = (
            self.lambda_bce  * l_bce
            + self.lambda_rank * l_rank
            + self.lambda_hard * l_hard
        )

        loss_dict = {
            'l_bce':   l_bce.item(),
            'l_rank':  l_rank.item() if torch.is_tensor(l_rank) else float(l_rank),
            'l_hard':  l_hard.item() if torch.is_tensor(l_hard) else float(l_hard),
            'total':   total_loss.item(),
        }
        return total_loss, loss_dict
