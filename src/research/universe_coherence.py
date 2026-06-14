"""
Universe-coherence diagnostic — answer the "is our asset list the problem?" question
with data instead of opinion.

Cross-sectional residual stat-arb (Avellaneda-Lee) assumes the assets share common
factors, so that (a) the factor model explains a meaningful share of each asset's
variance and (b) the leftover residual mean-reverts fast enough to trade. A universe
mixing equities, treasuries, commodities, FX and crypto can violate both: a SPY+eigen
model cannot neutralize a yen ETF, so its "residual" is just idiosyncratic noise that
neither explains variance nor mean-reverts.

This module measures, per asset and per asset_class:
  - factor_R2  = 1 - Var(Residual)/Var(Return)   (share of variance the factor model
                 removes; low => the factor model barely touches this asset)
  - kappa      = annualized OU mean-reversion speed of the cumulative-residual process
                 (Avellaneda-Lee). Tradeable rule of thumb: kappa > 252/30 ~= 8.4
                 (reverts within ~1.5 months).
  - resid_ac1  = lag-1 autocorrelation of the daily residual (negative => 1-day reversion)

…and compares the rank-IC t-stat on a homogeneous EQUITY-ONLY subset vs the full
universe. If equity-only is materially stronger, that is the evidence to homogenize.

Reuses: phase5 residuals live in Processed_Features.parquet; ic_stats for the subset IC.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from . import ic_stats


KAPPA_TRADEABLE = 252.0 / 30.0   # ~8.4 — Avellaneda-Lee tradeability threshold


def _ou_kappa(residual: np.ndarray) -> float:
    """
    Annualized OU mean-reversion speed of the cumulative-residual (auxiliary) process.

    X_k = cumsum(residual); fit AR(1)  X_t = a + b X_{t-1};  kappa = -log(b) * 252.
    Returns NaN if b is not a valid mean-reverting coefficient (0 < b < 1).
    """
    r = residual[~np.isnan(residual)]
    if r.size < 60:
        return float("nan")
    x = np.cumsum(r)
    x0, x1 = x[:-1], x[1:]
    x0c = x0 - x0.mean()
    denom = (x0c ** 2).sum()
    if denom == 0:
        return float("nan")
    b = float(((x0c) * (x1 - x1.mean())).sum() / denom)
    if not (0.0 < b < 1.0):
        return float("nan")      # no mean reversion (random walk or explosive)
    return float(-np.log(b) * 252.0)


def _lag1_autocorr(residual: np.ndarray) -> float:
    r = residual[~np.isnan(residual)]
    if r.size < 30 or r.std() == 0:
        return float("nan")
    return float(np.corrcoef(r[:-1], r[1:])[0, 1])


@dataclass
class AssetCoherence:
    ticker: str
    asset_class: str
    factor_r2: float
    kappa: float
    resid_ac1: float
    tradeable: bool


def per_asset_coherence(features_path: str | Path,
                        assets_csv_path: str | Path) -> pd.DataFrame:
    """Per-asset factor_R2, OU kappa, lag-1 residual autocorr, tradeability flag."""
    feats = pd.read_parquet(features_path)
    meta = pd.read_csv(assets_csv_path).set_index("ticker")
    ret = feats["Return"].unstack("Ticker")
    resid = feats["Residual"].unstack("Ticker")

    rows = []
    for tk in resid.columns:
        r = resid[tk].to_numpy(dtype=float)
        rr = ret[tk].to_numpy(dtype=float)
        both = ~(np.isnan(r) | np.isnan(rr))
        if both.sum() < 60:
            continue
        var_ret = rr[both].var()
        r2 = 1.0 - (r[both].var() / var_ret) if var_ret > 0 else float("nan")
        kap = _ou_kappa(r)
        rows.append(AssetCoherence(
            ticker=tk,
            asset_class=str(meta["asset_class"].get(tk, "Unknown")),
            factor_r2=float(r2),
            kappa=kap,
            resid_ac1=_lag1_autocorr(r),
            tradeable=bool(np.isfinite(kap) and kap > KAPPA_TRADEABLE),
        ))
    return pd.DataFrame([r.__dict__ for r in rows]).set_index("ticker")


def class_summary(per_asset: pd.DataFrame) -> pd.DataFrame:
    """Aggregate coherence by asset_class."""
    g = per_asset.groupby("asset_class")
    out = pd.DataFrame({
        "n": g.size(),
        "mean_factor_r2": g["factor_r2"].mean(),
        "median_kappa": g["kappa"].median(),
        "mean_resid_ac1": g["resid_ac1"].mean(),
        "pct_tradeable": g["tradeable"].mean(),
    })
    return out.sort_values("mean_factor_r2", ascending=False)


def subset_ic_comparison(features_path: str | Path,
                         predictions_path: str | Path,
                         assets_csv_path: str | Path,
                         horizon_name: str = "day1",
                         horizon: int = 1) -> dict[str, ic_stats.ICSummary]:
    """
    Rank-IC t-stat on the EQUITY-ONLY subset vs the FULL universe, on the model's
    predictions. If equity-only is materially stronger, the mixed universe is diluting
    the signal.
    """
    feats = pd.read_parquet(features_path)
    preds = pd.read_parquet(predictions_path)
    meta = pd.read_csv(assets_csv_path).set_index("ticker")
    equity = [t for t in meta.index if str(meta["asset_class"].get(t)) == "Equity"]

    residual_wide = feats["Residual"].unstack("Ticker")
    mask_wide = feats["Mask"].unstack("Ticker").astype(bool)
    residual_wide = residual_wide.where(mask_wide)
    if "SPY" in residual_wide.columns:
        residual_wide["SPY"] = np.nan

    pred_wide = preds[f"pred_{horizon_name}"].unstack("Ticker")

    results: dict[str, ic_stats.ICSummary] = {}
    for label, cols in (("full", list(pred_wide.columns)),
                        ("equity_only", [c for c in equity if c in pred_wide.columns])):
        pa, ra = ic_stats.align_forward(pred_wide[cols], residual_wide, horizon=horizon)
        ic = ic_stats.per_day_ic(pa, ra, method="spearman")
        results[label] = ic_stats.summarize_ic(ic, method=f"{label}/{horizon_name}/spearman")
    return results


def report(features_path: str | Path,
           predictions_path: str | Path,
           assets_csv_path: str | Path) -> dict:
    """Print the full coherence report and return its pieces."""
    per_asset = per_asset_coherence(features_path, assets_csv_path)
    by_class = class_summary(per_asset)

    print("=" * 78)
    print("UNIVERSE COHERENCE — factor R^2, OU mean-reversion speed (kappa) by class")
    print("=" * 78)
    with pd.option_context("display.float_format", lambda v: f"{v:8.3f}"):
        print(by_class.to_string())
    print(f"\n  kappa tradeability threshold ~= {KAPPA_TRADEABLE:.1f} "
          f"(annualized; reverts within ~1.5 months)")

    print("\n  Least factor-explained assets (lowest factor_R2 — weakest residual basis):")
    worst = per_asset.nsmallest(8, "factor_r2")[["asset_class", "factor_r2", "kappa", "tradeable"]]
    with pd.option_context("display.float_format", lambda v: f"{v:8.3f}"):
        print(worst.to_string())

    subset = subset_ic_comparison(features_path, predictions_path, assets_csv_path)
    print("\n" + "-" * 78)
    print("  EQUITY-ONLY vs FULL universe — model rank-IC (day1):")
    for k, v in subset.items():
        print("   " + str(v))
    print("=" * 78)
    return {"per_asset": per_asset, "by_class": by_class, "subset_ic": subset}


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    report(
        root / "data/output/Processed_Features.parquet",
        root / "data/output/Predictions.parquet",
        root / "data/input/assets.csv",
    )
