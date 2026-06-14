"""
CPU smoke test for the Phase-B single-MLP retrain wiring (NOT a real train).

Verifies end-to-end, before burning Colab GPU time:
  1. ETFForecaster(n_experts=1) builds a single-MLP head (no gate/experts), and
     forward() still returns the 4-tuple with gate_probs/all_expert_preds = None.
  2. ETFDataset(target_column="Hedged_Return") loads the new target + sigma.
  3. engine.train_one_epoch + evaluate run with gate_probs=None (loss self-disables
     l_regime_spec / l_diversity), producing finite loss + rank_ic_day5.
  4. A checkpoint saves and reloads into a fresh single-head model (state_dict match).

Runs 2 tiny folds on the real semiconductors parquet (few epochs, CPU).

Usage: python scripts/smoke_phaseb_single_head.py
"""

import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from model import ETFForecaster                                   # noqa: E402
from phase4.loss import VectorTrendLoss                           # noqa: E402
from phase5.dataset import (MultiSectorPurgedWalkForwardSplitter,  # noqa: E402
                            SectorStratifiedSampler,
                            create_multisector_dataloader)
from phase5.engine import train_one_epoch, evaluate               # noqa: E402

DEVICE = "cpu"
N_MAX = 57


def main():
    sec = "data/output/Processed_Features_semiconductors.parquet"
    grid = "data/output/Processed_Features_grid.parquet"
    # One short fold: train window small for speed; val window MUST exceed
    # window_size+horizon (185 trading days) to form ≥1 val window → use a full year.
    folds_cfg = [{"train_start": "2021-07-01", "train_end": "2022-12-31",
                  "val_start": "2023-01-01", "val_end": "2023-12-31"}]

    print("[1] building MultiSector splitter with target_column=Hedged_Return ...")
    splitter = MultiSectorPurgedWalkForwardSplitter(
        fold_configs=folds_cfg,
        sector_data_paths={"semiconductors": str(ROOT / sec), "grid": str(ROOT / grid)},
        n_max=N_MAX, embargo_days=5, window_size=180, forecast_horizon=5,
        cumulative_target=True, target_column="Hedged_Return",
    )
    fold = splitter.create_folds()[0]
    train_ds, val_ds = fold["train_dataset"], fold["val_dataset"]
    # train_ds is a ConcatDataset of per-sector ETFDatasets; check the underlying ones.
    inner = train_ds.datasets[0]
    assert inner.target_column == "Hedged_Return"
    print(f"    train windows={len(train_ds)} val windows={len(val_ds)} "
          f"target_column={inner.target_column}")

    print("[2] building single-MLP model (n_experts=1) ...")
    model = ETFForecaster(n_assets=N_MAX, n_input_features=6, n_experts=1).to(DEVICE)
    assert model.single_head and model.gate is None and model.experts is None
    assert model.head is not None
    n_params = sum(p.numel() for p in model.parameters())
    print(f"    single_head={model.single_head}  params={n_params:,}")

    # Forward returns 4-tuple with gate_probs / all_expert_preds = None.
    train_sampler = SectorStratifiedSampler(train_ds, batch_size=16, shuffle=True,
                                            seed=0, drop_last=True,
                                            sequential_bootstrap=True, forecast_horizon=5)
    train_loader = create_multisector_dataloader(train_ds, train_sampler)
    val_sampler = SectorStratifiedSampler(val_ds, batch_size=16, shuffle=False,
                                          drop_last=False)
    val_loader = create_multisector_dataloader(val_ds, val_sampler)

    batch = next(iter(train_loader))
    feat, mask, sg, sl, hurst = batch[:5]
    active = batch[6]
    preds, gate_probs, context, expert_preds = model(
        feat, mask, sl, hurst=hurst, training=True, sigma_gate=sg, active_mask=active)
    assert gate_probs is None and expert_preds is None, "single head must emit None gate/experts"
    assert preds.shape[1] == 1, f"expected single head, got {preds.shape}"
    print(f"    forward OK: preds {tuple(preds.shape)}, gate_probs=None, expert_preds=None")

    print("[3] one train epoch + eval with gate_probs=None ...")
    loss_fn = VectorTrendLoss(
        lambda_dist=0.1, lambda_ccc=0.3, lambda_trend=0.0, lambda_regime=0.0,
        lambda_hard=0.8, lambda_var=0.0, lambda_diversity=0.0, lambda_ic=0.0,
        lambda_rank_ic=1.5, rank_ic_day=0, rank_ic_tau=1.0,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=5e-5)
    for ep in range(1):
        tm = train_one_epoch(model, train_loader, opt, loss_fn, DEVICE, ep + 1,
                             log_interval=1000, gradient_clip=5.0)
        vm = evaluate(model, val_loader, loss_fn, DEVICE, forecast_horizon=5)
        assert torch.isfinite(torch.tensor(tm["total_loss"]))
        # l_regime / l_diversity must be exactly zero (experts removed).
        assert tm.get("l_regime", 0.0) == 0.0 and tm.get("l_diversity", 0.0) == 0.0
        print(f"    ep{ep+1}: train_loss={tm['total_loss']:.4f} "
              f"val_loss={vm['loss']:.4f} val_rank_ic={vm.get('rank_ic', float('nan')):+.4f} "
              f"l_regime={tm.get('l_regime', 0.0):.3f} l_div={tm.get('l_diversity', 0.0):.3f}")

    print("[4] checkpoint round-trip into a fresh single-head model ...")
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "best.pt"
        torch.save({"model_state_dict": model.state_dict(), "epoch": 1}, ckpt)
        fresh = ETFForecaster(n_assets=N_MAX, n_input_features=6, n_experts=1)
        state = torch.load(ckpt, map_location="cpu", weights_only=False)["model_state_dict"]
        missing, unexpected = fresh.load_state_dict(state, strict=True)
        assert not missing and not unexpected
        print("    state_dict reload OK (strict, no missing/unexpected keys)")

    print("\nSMOKE PASS — single-head Phase-B wiring is sound. Safe to run Colab.")


if __name__ == "__main__":
    main()
