"""
Residual-dynamics diagnostic — does the residual structure REVERT or CONTINUE?

The whole Phase-6 strategy hard-codes mean-reversion (fade >2sigma residual shocks).
The backtest hit rate (35-39%, inverted) suggests the post-shock regime may instead
*continue*. This module tests that empirically, model-free, from the residual panel:

  1. Autocorrelation of the daily residual at lags [1,2,3,5,10,20].
     ac(k) < 0  => reversion at horizon k ;  ac(k) > 0 => continuation/momentum.

  2. Post-shock event study (the decisive test for the event-gated book):
     for every (date, ticker) with |Residual_Normalized| >= threshold, measure the
     SIGNED forward cumulative residual  s = sign(shock) * sum(resid[t+1 .. t+h]).
       s > 0  => the move CONTINUES in the shock's direction (momentum)
       s < 0  => the move REVERTS (the current "fade the shock" premise)
     We pool over all events and report the mean signed forward residual and the
     continuation rate (fraction of events with s > 0) per horizon.

  3. (optional) Idiosyncratic-directional read: if a predictions parquet is given,
     cross-sectional sign agreement of pred_day1 vs realized t+1 residual, split
     all-days vs post-shock-days — does the model's directional edge survive where
     the book actually trades?

Reuses the residual columns produced by phase2 (Residual, Residual_Normalized, Mask)
and ic_stats.align_forward for the optional model read.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


SHOCK_THRESHOLD = 2.0          # |Residual_Normalized| >= this == a residual shock
LAGS = (1, 2, 3, 5, 10, 20)
HORIZONS = (1, 2, 3, 5)


def _load_residual_panels(features_path: str | Path):
    """Return (resid_wide, z_wide) masked to valid cells, SPY excluded."""
    feats = pd.read_parquet(features_path)
    resid = feats["Residual"].unstack("Ticker").sort_index()
    z = feats["Residual_Normalized"].unstack("Ticker").sort_index()
    if "Mask" in feats.columns:
        mask = feats["Mask"].unstack("Ticker").astype(bool).reindex_like(resid)
        resid = resid.where(mask)
        z = z.where(mask)
    for col in ("SPY",):
        if col in resid.columns:
            resid[col] = np.nan
            z[col] = np.nan
    return resid, z


def residual_autocorr(resid: pd.DataFrame, lags=LAGS) -> pd.DataFrame:
    """Per-lag cross-asset mean/median autocorrelation of the daily residual."""
    rows = []
    for k in lags:
        acs = []
        for tk in resid.columns:
            r = resid[tk].to_numpy(dtype=float)
            m = ~np.isnan(r)
            r = r[m]
            if r.size < 60 or r.std() == 0:
                continue
            a, b = r[:-k], r[k:]
            if a.std() == 0 or b.std() == 0:
                continue
            acs.append(float(np.corrcoef(a, b)[0, 1]))
        acs = np.array(acs, dtype=float)
        rows.append({
            "lag": k,
            "mean_ac": float(np.nanmean(acs)) if acs.size else float("nan"),
            "median_ac": float(np.nanmedian(acs)) if acs.size else float("nan"),
            "pct_negative": float(np.mean(acs < 0)) if acs.size else float("nan"),
            "n_assets": int(acs.size),
        })
    return pd.DataFrame(rows).set_index("lag")


def post_shock_event_study(resid: pd.DataFrame, z: pd.DataFrame,
                           threshold: float = SHOCK_THRESHOLD,
                           horizons=HORIZONS) -> pd.DataFrame:
    """Pooled signed forward residual after a >=threshold shock, per horizon.

    signed_fwd_h = sign(z_t) * sum(resid[t+1 .. t+h]).  Mean > 0 == continuation.
    """
    rows = []
    # Precompute forward cumulative residual panels once per horizon.
    for h in horizons:
        # cum forward residual over t+1..t+h, aligned to decision date t
        fwd = resid.shift(-1).rolling(window=h, min_periods=h).sum().shift(-(h - 1))
        signed_vals = []
        for tk in resid.columns:
            zt = z[tk].to_numpy(dtype=float)
            ft = fwd[tk].to_numpy(dtype=float)
            shock = np.abs(zt) >= threshold
            ok = shock & ~np.isnan(ft) & ~np.isnan(zt)
            if ok.sum() == 0:
                continue
            signed_vals.append(np.sign(zt[ok]) * ft[ok])
        if not signed_vals:
            continue
        s = np.concatenate(signed_vals)
        rows.append({
            "horizon": h,
            "n_events": int(s.size),
            "mean_signed_fwd": float(np.mean(s)),
            "median_signed_fwd": float(np.median(s)),
            "continuation_rate": float(np.mean(s > 0)),  # >0.5 => momentum
        })
    return pd.DataFrame(rows).set_index("horizon")


@dataclass
class DynamicsVerdict:
    sector: str
    ac1_mean: float
    shock_mean_signed_fwd1: float
    shock_continuation_rate1: float
    verdict: str


def _verdict(ac: pd.DataFrame, ev: pd.DataFrame, sector: str) -> DynamicsVerdict:
    ac1 = float(ac.loc[1, "mean_ac"]) if 1 in ac.index else float("nan")
    if 1 in ev.index:
        m1 = float(ev.loc[1, "mean_signed_fwd"])
        c1 = float(ev.loc[1, "continuation_rate"])
    else:
        m1, c1 = float("nan"), float("nan")
    # Simple rule on the next-day post-shock behavior (what the gated book trades).
    if np.isnan(m1):
        v = "indeterminate"
    elif m1 > 0 and c1 > 0.5:
        v = "CONTINUATION (post-shock momentum)"
    elif m1 < 0 and c1 < 0.5:
        v = "REVERSION (post-shock fade)"
    else:
        v = "mixed/weak"
    return DynamicsVerdict(sector, ac1, m1, c1, v)


def report(features_path: str | Path, sector: str = "",
           threshold: float = SHOCK_THRESHOLD) -> DynamicsVerdict:
    resid, z = _load_residual_panels(features_path)
    ac = residual_autocorr(resid)
    ev = post_shock_event_study(resid, z, threshold=threshold)

    print("=" * 74)
    print(f"RESIDUAL DYNAMICS — {sector or features_path}")
    print("=" * 74)
    print("Autocorrelation by lag (ac<0 reversion, ac>0 continuation):")
    with pd.option_context("display.float_format", lambda v: f"{v:9.4f}"):
        print(ac.to_string())
    print(f"\nPost-shock event study (|z|>={threshold}); "
          f"signed_fwd>0 => CONTINUATION, <0 => REVERSION:")
    with pd.option_context("display.float_format", lambda v: f"{v:9.4f}"):
        print(ev.to_string())
    verdict = _verdict(ac, ev, sector)
    print(f"\n  VERDICT [{sector}]: {verdict.verdict}")
    print(f"    lag-1 ac={verdict.ac1_mean:+.4f} | next-day post-shock "
          f"mean signed fwd={verdict.shock_mean_signed_fwd1:+.5f} "
          f"(continuation rate {verdict.shock_continuation_rate1:.1%})")
    print("=" * 74)
    return verdict


def report_all(data_dir: str | Path, sectors: tuple[str, ...]) -> pd.DataFrame:
    data_dir = Path(data_dir)
    verdicts = []
    for s in sectors:
        path = data_dir / f"Processed_Features_{s}.parquet"
        if not path.exists():
            print(f"[skip] missing {path}")
            continue
        verdicts.append(report(path, sector=s).__dict__)
        print()
    summary = pd.DataFrame(verdicts).set_index("sector") if verdicts else pd.DataFrame()
    if not summary.empty:
        print("#" * 74)
        print("SUMMARY — residual dynamics by sector")
        print("#" * 74)
        with pd.option_context("display.float_format", lambda v: f"{v:9.4f}"):
            print(summary.to_string())
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    report_all(
        root / "data/output",
        sectors=("semiconductors", "grid", "regional_banks", "defense"),
    )
