"""
Pairs-reversion probe — does the universe support stat-arb as PAIRS where it fails
as single-asset residuals?

universe_coherence showed single-asset eigen-residuals don't mean-revert fast enough
to trade (median kappa ~1.3 vs the 8.4 Avellaneda-Lee bar; 0/97 tradeable). Classic
stat-arb is pairs-based precisely because a *cointegrated spread* can mean-revert even
when neither leg does. This module tests that escape hatch directly.

Method (Engle-Granger, in-sample screen):
  - log price p_i = cumsum(log returns)  (level, up to a constant);
  - for each equity pair (i, j) with enough overlap and return corr ≥ corr_floor,
    OLS hedge:  p_i = α + β p_j  →  spread = p_i − α − β p_j;
  - fit AR(1) on the spread level:  s_t = a + b s_{t-1};
    kappa = −ln(b)·252  (annualized OU speed),  half-life = ln2 / (−ln b)  [days].
  - tradeable if kappa > 252/30 ≈ 8.4  (reverts within ~1.5 months), same bar
    universe_coherence used for single assets — so the comparison is apples-to-apples.

CAVEAT: this is an in-sample screen (hedge ratio + kappa fit on the same window), so it
OVER-states tradeability — a fraction tradeable here is a *ceiling*, not a guarantee. The
question it answers is comparative: do pairs revert materially faster than the 0% of
single assets? If yes → the pairs reformulation is worth building (with OOS validation
+ ADF). If even the in-sample pairs ceiling is ~0%, the universe has no stat-arb to give.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


KAPPA_TRADEABLE = 252.0 / 30.0   # ~8.4 — same bar as universe_coherence


def _kappa_halflife(level: np.ndarray) -> tuple[float, float]:
    """OU kappa (annualized) and half-life (days) from an AR(1) fit on a level series."""
    s = level[~np.isnan(level)]
    if s.size < 60:
        return float("nan"), float("nan")
    s0, s1 = s[:-1], s[1:]
    s0c = s0 - s0.mean()
    denom = (s0c ** 2).sum()
    if denom == 0:
        return float("nan"), float("nan")
    b = float((s0c * (s1 - s1.mean())).sum() / denom)
    if not (0.0 < b < 1.0):
        return float("nan"), float("nan")     # random-walk / explosive → no reversion
    neg_ln_b = -np.log(b)
    return float(neg_ln_b * 252.0), float(np.log(2.0) / neg_ln_b)


def equity_pairs_reversion(features_path: str | Path,
                           assets_csv_path: str | Path,
                           min_overlap: int = 500,
                           corr_floor: float = 0.5) -> pd.DataFrame:
    """
    Per equity pair: return correlation, spread OU kappa, half-life, tradeable flag.

    Restricts to equity names (the homogeneous subset) with ≥ min_overlap common days
    and |return corr| ≥ corr_floor (cointegration candidates are typically correlated;
    this also cuts spurious pairs and compute).
    """
    feats = pd.read_parquet(features_path)
    meta = pd.read_csv(assets_csv_path).set_index("ticker")
    ret = feats["Return"].unstack("Ticker")

    equity = [t for t in meta.index
              if str(meta["asset_class"].get(t)) == "Equity" and t in ret.columns]
    ret = ret[equity]
    valid = ret.notna()
    logp = ret.fillna(0.0).cumsum()          # log price level (up to a constant)
    corr = ret.corr()

    rows = []
    for i in range(len(equity)):
        for j in range(i + 1, len(equity)):
            ta, tb = equity[i], equity[j]
            m = (valid[ta] & valid[tb]).to_numpy()
            if m.sum() < min_overlap:
                continue
            c = corr.loc[ta, tb]
            if not np.isfinite(c) or abs(c) < corr_floor:
                continue

            x = logp[tb].to_numpy()[m]
            y = logp[ta].to_numpy()[m]
            A = np.column_stack([np.ones(x.size), x])
            coef, *_ = np.linalg.lstsq(A, y, rcond=None)
            spread = y - A @ coef
            kappa, hl = _kappa_halflife(spread)
            rows.append({
                "a": ta, "b": tb, "ret_corr": float(c),
                "kappa": kappa, "halflife_days": hl,
                "tradeable": bool(np.isfinite(kappa) and kappa > KAPPA_TRADEABLE),
            })

    return pd.DataFrame(rows)


def report(features_path: str | Path, assets_csv_path: str | Path,
           min_overlap: int = 500, corr_floor: float = 0.5) -> pd.DataFrame:
    """Print the pairs-reversion summary vs the single-asset (0% tradeable) baseline."""
    df = equity_pairs_reversion(features_path, assets_csv_path, min_overlap, corr_floor)

    print("=" * 78)
    print("PAIRS REVERSION - equity cointegration-spread OU speed (in-sample ceiling)")
    print("=" * 78)
    n = len(df)
    finite = df[np.isfinite(df["kappa"])]
    n_revert = len(finite)
    n_tradeable = int(df["tradeable"].sum())
    print(f"  pairs tested (corr>={corr_floor}, overlap>={min_overlap}): {n}")
    print(f"  mean-reverting spreads (0<b<1):   {n_revert}  ({n_revert / max(n,1):.1%})")
    print(f"  TRADEABLE (kappa > {KAPPA_TRADEABLE:.1f}):          "
          f"{n_tradeable}  ({n_tradeable / max(n,1):.1%})")
    if n_revert:
        print(f"  median kappa (reverting pairs):   {finite['kappa'].median():.2f}   "
              f"(single-asset baseline was ~1.3, 0% tradeable)")
        print(f"  median half-life (days):          {finite['halflife_days'].median():.1f}")

    if n_tradeable:
        print("\n  Top tradeable pairs by kappa (fastest reversion):")
        top = df[df["tradeable"]].nlargest(10, "kappa")
        with pd.option_context("display.float_format", lambda v: f"{v:8.2f}"):
            print(top[["a", "b", "ret_corr", "kappa", "halflife_days"]].to_string(index=False))
    print("=" * 78)
    print("  CAVEAT: in-sample screen -> tradeable% is a CEILING. Validate OOS + ADF before"
          "\n  building. Comparison question: do pairs beat the 0% single-asset floor?")
    print("=" * 78)
    return df


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    report(
        root / "data/output/Processed_Features.parquet",
        root / "data/input/assets.csv",
    )
