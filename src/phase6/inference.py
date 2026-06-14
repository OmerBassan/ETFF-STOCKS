"""
Phase 6: Model Inference → Predictions

Loads a trained ETFForecaster checkpoint and runs it over a date range to
produce a per-date forecast table. Reuses the Phase 5 ETFDataset for window
construction so geometry matches training exactly (no look-ahead).

Output (long format), indexed by (Date, Ticker):
    pred_day1  : H-day cumulative residual (alias for backtest)
    pred_day5  : H-day cumulative residual (canonical name; H=5 in current model)
    pred_day40 : H-day cumulative residual (alias for backward compat)

`Date` is the DECISION date (the last day of the input window); the forecast
applies to the days that follow it.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# Make src/ importable (model.py and phaseX are siblings of phase6).
sys.path.insert(0, str(Path(__file__).parent.parent))

from model import ETFForecaster
from phase4.regime_proxy import compute_gamma_proxy
from phase5.dataset import ETFDataset, create_dataloader


def load_model(checkpoint_path: Path, n_assets: int = None,
               device: str = "cpu") -> ETFForecaster:
    """Instantiate ETFForecaster and load weights, tolerant of checkpoint format.

    When n_assets is None it is inferred from the embedding weight shape in the
    checkpoint, so the caller never needs to hard-code the universe size.
    """
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if isinstance(ckpt, dict):
        state = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt
    else:
        state = ckpt

    if n_assets is None:
        # AssetEmbedding no longer uses nn.Embedding; n_assets is unused in the model.
        # Fall back to default (any value works — the model ignores it).
        embed_w = state.get("asset_embed.embeddings.weight")
        n_assets = int(embed_w.shape[0]) if embed_w is not None else 97

    # Infer the head architecture from the checkpoint so the constructed module
    # matches the saved state_dict. Phase B single-MLP-head checkpoints (n_experts=1)
    # carry no gate/experts tensors; legacy MoE checkpoints do. The constructor's
    # default (n_experts=4) would inject MoE tensors a single-head checkpoint lacks,
    # failing the load with "Missing key(s) … gate./experts.".
    expert_ids = [int(k.split(".")[2]) for k in state if k.startswith("experts.experts.")]
    n_experts = (max(expert_ids) + 1) if expert_ids else 1
    model = ETFForecaster(n_assets=n_assets, n_experts=n_experts)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def generate_predictions(model: ETFForecaster,
                         data: pd.DataFrame,
                         window_size: int,
                         forecast_horizon: int,
                         device: str,
                         batch_size: int = 16,
                         n_max: int = None,
                         cumulative_target: bool = True,
                         target_column: str = "Residual") -> pd.DataFrame:
    """
    Run the model over every valid window in `data` and return a long-format
    predictions DataFrame indexed by (Date, Ticker).

    n_max: pad the asset axis to this width (the model's embedding size). Required
    when the data universe is smaller than the model's n_assets (e.g. a 22-name
    sector against a 57-wide multi-sector model) — the padded slots are masked via
    active_mask and dropped from the output.

    cumulative_target: MUST match training (TrainingConfig.cumulative_target=True).
    When True the dataset scales the rescale-sigma by √H, so prediction magnitudes
    match training geometry. Defaulting False here was the train/serve skew (audit A3):
    predictions came out ~√40≈6.3× too small in absolute units.

    target_column: MUST match the checkpoint's training target — the model's
    normalized output is rescaled by "<target_column>_Sigma", so serving the wrong
    sigma distorts the per-asset magnitudes and the cross-sectional ranking. Phase B
    models train on "Hedged_Return"; legacy residual models use "Residual".
    """
    dataset = ETFDataset(data, window_size=window_size,
                         forecast_horizon=forecast_horizon, n_max=n_max,
                         cumulative_target=cumulative_target,
                         target_column=target_column)
    if len(dataset) == 0:
        raise ValueError(
            f"No windows: need > {window_size + forecast_horizon} dates, got {dataset.n_days}."
        )

    loader = create_dataloader(dataset, batch_size=batch_size, shuffle=False)

    # Decision date for window idx is the last day of that window.
    decision_dates = [dataset.dates[i + window_size - 1] for i in range(len(dataset))]
    tickers = list(dataset.tickers)
    n_real = dataset.n_assets   # real assets; predictions beyond this are padding

    preds_d1, preds_d5 = [], []
    # MoE observability: accumulate gate usage + binary entropy over REAL assets so
    # expert collapse-to-redundancy is visible (audit: no such monitoring existed).
    gate_usage_sum = None
    gate_entropy_sum = 0.0
    gate_n = 0
    with torch.no_grad():
        for batch in loader:
            # ETFDataset returns a 7-tuple (…, targets, active_mask); older callers
            # expected 6. Unpack tolerantly so both shapes work and active_mask (the
            # N_max padding guard) is forwarded to the model when present.
            features, mask, sigma_gate, sigma_loss, hurst = batch[:5]
            active_mask = batch[6].to(device) if len(batch) >= 7 else None
            features = features.to(device)
            mask = mask.to(device)
            sigma_gate = sigma_gate.to(device)
            sigma_loss = sigma_loss.to(device)
            hurst = hurst.to(device)
            # Regime proxy — SAME signal the checkpoint was trained with (train/serve
            # parity, audit A3-sibling). Crisis class keys off raw gate vol.
            gamma = compute_gamma_proxy(features, sigma_gate)
            # Residual sigma rescales output → predictions are forecast residuals;
            # raw sigma drives the gate regime signal.
            predictions, gate_probs = model.predict(
                features, mask, sigma_loss, hurst=hurst, sigma_gate=sigma_gate,
                active_mask=active_mask, gamma=gamma,
            )  # (B, 1, N) — single 5d cumulative residual head
            predictions = predictions.cpu().numpy()
            # Single-head model: head 0 is the 5d cumulative residual.
            # Both pred_day1 and pred_day5 alias to the same head so downstream
            # code that reads either column gets the real signal.
            head0 = predictions[:, 0, :n_real]  # (B, n_real)
            preds_d1.append(head0)
            preds_d5.append(head0)

            # Gate stats over real assets only — skipped for the single-MLP head
            # (Phase B), which has no gate (gate_probs is None).
            if gate_probs is not None:
                gp = gate_probs[:, :n_real, :].cpu().numpy()   # (B, n_real, E)
                usage = gp.sum(axis=(0, 1))                    # (E,)
                gate_usage_sum = usage if gate_usage_sum is None else gate_usage_sum + usage
                _eps = 1e-8
                ent = -(gp * np.log(gp + _eps) + (1 - gp) * np.log(1 - gp + _eps))
                gate_entropy_sum += float(ent.sum())
                gate_n += gp.shape[0] * gp.shape[1]

    if gate_usage_sum is not None and gate_n > 0:
        mean_usage = gate_usage_sum / gate_n               # (E,) avg sigmoid per expert
        n_experts = mean_usage.shape[0]
        mean_entropy = gate_entropy_sum / (gate_n * n_experts)
        print(f"[MoE] mean gate usage/expert: {np.round(mean_usage, 3).tolist()}  "
              f"(spread {float(mean_usage.std()):.3f})")
        print(f"[MoE] mean per-expert binary entropy: {mean_entropy:.3f}  "
              f"(->0 saturated, ->0.693 max-uncertain; low spread + high entropy => experts redundant)")

    preds_d1 = np.concatenate(preds_d1, axis=0)   # (n_windows, N)
    preds_d5 = np.concatenate(preds_d5, axis=0)

    idx = pd.MultiIndex.from_product([decision_dates, tickers], names=["Date", "Ticker"])
    flat = preds_d1.reshape(-1)
    out = pd.DataFrame(
        {"pred_day1": flat, "pred_day5": flat, "pred_day40": flat},
        index=idx,
    )
    return out


def run_inference(cfg) -> pd.DataFrame:
    """
    End-to-end: load data + checkpoint, predict over [test_start, test_end]
    (with the required look-back buffer), and persist to predictions_path.
    """
    # Audit A1: never run inference on a non-causal (look-ahead) residual target.
    from phase6.causal_guard import assert_causal
    assert_causal(cfg.data_full_path, allow_unconfirmed=getattr(cfg, "allow_noncausal", False))

    data = pd.read_parquet(cfg.data_full_path)
    dates = data.index.get_level_values("Date")

    # Include `window_size` business days before test_start for the first window.
    buffer_start = pd.Timestamp(cfg.test_start) - pd.tseries.offsets.BDay(cfg.window_size + cfg.forecast_horizon)
    sliced = data[(dates >= buffer_start) & (dates <= pd.Timestamp(cfg.test_end))]

    model = load_model(cfg.checkpoint_full_path, n_assets=cfg.n_assets, device=cfg.device)

    # Warn loudly when the checkpoint has very few training epochs — results from an
    # under-trained model look like noise or inverted signal and waste analysis time.
    try:
        _ckpt_meta = torch.load(cfg.checkpoint_full_path, map_location="cpu", weights_only=False)
        if isinstance(_ckpt_meta, dict):
            _epoch = _ckpt_meta.get("epoch", None)
            if _epoch is not None and _epoch < 9:
                print(
                    f"\n  !! WARNING: checkpoint is from epoch {_epoch + 1} of training "
                    f"(patience={getattr(cfg, 'patience', '?')}, target up to 100). "
                    f"OOS results at epoch {_epoch + 1} are unreliable — "
                    f"download best_model.pt from Colab once training completes.\n"
                )
    except Exception:
        pass

    # n_max: pad inputs to n_max_multi (the training batch width) so the model's
    # spatial attention sees the same tensor shape it was trained with.
    # TrainingConfig.n_max_multi = 57 for the multi-sector model.  When not set on
    # BacktestConfig, falls back to cfg.n_assets (None = actual asset count, no pad).
    n_max = getattr(cfg, "n_max_multi", None) or cfg.n_assets
    preds = generate_predictions(
        model, sliced, cfg.window_size, cfg.forecast_horizon, cfg.device, cfg.batch_size,
        n_max=n_max,
        # Match training geometry (TrainingConfig.cumulative_target=True). Overridable
        # via cfg for parity with an older non-cumulative checkpoint, if ever needed.
        cumulative_target=getattr(cfg, "cumulative_target", True),
        # Match the checkpoint's training target so the output is rescaled by the SAME
        # sigma (Phase B: Hedged_Return_Sigma). Mismatch = per-asset magnitude skew.
        target_column=getattr(cfg, "target_column", "Residual"),
    )

    # Keep only decision dates inside the evaluation window.
    pdates = preds.index.get_level_values("Date")
    preds = preds[(pdates >= pd.Timestamp(cfg.test_start)) & (pdates <= pd.Timestamp(cfg.test_end))]

    preds.to_parquet(cfg.predictions_full_path)
    return preds
