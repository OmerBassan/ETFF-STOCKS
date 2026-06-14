"""
Phase-A diagnostic A2: are the 4 MoE experts clones of each other?

Loads checkpoints/best_model.pt, runs it over the backtest sector/window
(semiconductors, 2025), and measures:
  1. Pairwise Pearson correlation between expert outputs (pooled over all
     window x asset points) — the cloning test.
  2. Per-window cross-sectional Spearman between expert pairs — do the experts
     ever RANK assets differently? (This is what matters for the L/S signal.)
  3. Normalized gate weights (what the blend actually uses, post-renormalize).
  4. Per-expert RankIC vs the blended head's RankIC — would any single expert
     beat the blend?

Usage:  python scripts/diag_expert_clones.py [sector] [start] [end]
        defaults: semiconductors 2025-01-01 2025-12-31
"""

import sys

import numpy as np
import torch

from _diag_common import (SECTOR_PARQUETS, load_checkpoint,
                          run_model_over_window)

sys.path.insert(0, "src")
from phase5.metrics import calculate_rank_ic  # noqa: E402


def cross_sectional_spearman(a, b, valid):
    """Mean per-row Spearman between a and b over valid columns. a,b: (B, N)."""
    out = []
    for i in range(a.shape[0]):
        v = valid[i]
        if v.sum() < 3:
            continue
        x = a[i][v].argsort().argsort().astype(np.float64)
        y = b[i][v].argsort().argsort().astype(np.float64)
        x -= x.mean()
        y -= y.mean()
        denom = np.linalg.norm(x) * np.linalg.norm(y) + 1e-12
        out.append(float((x * y).sum() / denom))
    return float(np.mean(out)) if out else float("nan")


def main():
    sector = sys.argv[1] if len(sys.argv) > 1 else "semiconductors"
    start = sys.argv[2] if len(sys.argv) > 2 else "2025-01-01"
    end = sys.argv[3] if len(sys.argv) > 3 else "2025-12-31"

    print(f"[A2] expert-clone diagnostic | sector={sector} | {start} -> {end}")
    model = load_checkpoint()
    res = run_model_over_window(model, SECTOR_PARQUETS[sector], start, end)

    n_real = res["n_real"]
    experts = res["expert_preds"][:, :n_real, :].numpy()   # (B, n_real, E)
    gates = res["gate_probs"][:, :n_real, :].numpy()       # (B, n_real, E)
    targets = res["targets"][:, 0, :n_real].numpy()        # (B, n_real)
    blended = res["preds"][:, 0, :n_real].numpy()          # (B, n_real)
    B, N, E = experts.shape
    print(f"  {B} windows x {N} real assets, {E} experts\n")

    # 1. Pooled Pearson correlation between experts
    flat = experts.reshape(-1, E)                          # (B*N, E)
    corr = np.corrcoef(flat.T)
    print("  [1] Pairwise Pearson corr of expert outputs (pooled):")
    for i in range(E):
        print("      " + "  ".join(f"{corr[i, j]:+.3f}" for j in range(E)))
    off_diag = corr[~np.eye(E, dtype=bool)]
    print(f"      mean off-diagonal: {off_diag.mean():+.3f}   "
          f"min: {off_diag.min():+.3f}\n")

    # 2. Per-window cross-sectional Spearman between expert pairs
    valid = targets != 0
    print("  [2] Mean cross-sectional Spearman between expert pairs (per window):")
    spear = np.eye(E)
    for i in range(E):
        for j in range(i + 1, E):
            s = cross_sectional_spearman(experts[:, :, i], experts[:, :, j], valid)
            spear[i, j] = spear[j, i] = s
    for i in range(E):
        print("      " + "  ".join(f"{spear[i, j]:+.3f}" for j in range(E)))
    off_s = spear[~np.eye(E, dtype=bool)]
    print(f"      mean off-diagonal: {off_s.mean():+.3f}\n")

    # 3. Normalized gate weights (what the blend actually uses)
    w = gates / (gates.sum(axis=-1, keepdims=True) + 1e-8)  # (B, N, E)
    wm = w.reshape(-1, E)
    print("  [3] Normalized gate weights (post-renormalize, the real blend):")
    print("      mean/expert: " + "  ".join(f"{m:.3f}" for m in wm.mean(0)))
    print("      std /expert: " + "  ".join(f"{s:.3f}" for s in wm.std(0)))
    print(f"      => uniform would be {1 / E:.3f} each; "
          f"low std = gate barely discriminates\n")

    # 4. Per-expert RankIC vs blended RankIC
    tgt_t = torch.from_numpy(targets).unsqueeze(1)          # (B, 1, N)
    print("  [4] RankIC(H5) per expert vs blend:")
    for e in range(E):
        ric = calculate_rank_ic(
            torch.from_numpy(experts[:, :, e]).unsqueeze(1), tgt_t)
        print(f"      expert {e}: {ric:+.4f}")
    ric_blend = calculate_rank_ic(torch.from_numpy(blended).unsqueeze(1), tgt_t)
    print(f"      blend   : {ric_blend:+.4f}\n")

    # Verdict
    if off_diag.mean() > 0.90:
        verdict = ("CLONED: experts are statistically interchangeable "
                   "(pooled corr > 0.90). The MoE is a single MLP at 4x cost.")
    elif off_diag.mean() > 0.70:
        verdict = ("MOSTLY REDUNDANT: high overlap, weak differentiation. "
                   "Specialization did not happen.")
    else:
        verdict = ("DIFFERENTIATED: experts disagree materially — redundancy "
                   "is in the gate, not the experts.")
    print(f"  VERDICT: {verdict}")


if __name__ == "__main__":
    main()
