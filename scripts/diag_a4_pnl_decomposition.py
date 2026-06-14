"""
Phase-A diagnostic A4: portfolio-level PnL-leg decomposition.

For each sector the multisector run saved daily PnL of the IDENTICAL book
(same predictions, same top-k weights, same active days) under three
accounting spaces. By construction:

    alpha_leg  = residual daily PnL      (idealized factor-neutral accrual)
    hedge_leg  = hedged daily PnL - alpha_leg
                 (the cost of replicating the factor removal CAUSALLY:
                  beta-estimation lag, frozen-beta drift, leave-one-out gap)
    factor_leg = return daily PnL - alpha_leg
                 (the fully UNHEDGED factor exposure, for reference)

Decision rule (agreed with Omer 2026-06-12):
  corr(alpha, hedge) < -0.70           -> STRUCTURAL WIPEOUT:
      the hedge systematically mirrors the alpha; the residual target is a
      deployment dead end -> Phase B retrains on the causally-hedged return.
  corr ~ 0 but std(hedge) >> std(alpha) -> EXECUTION LAG:
      alpha survives structurally; fix causal beta replication in Phase C
      (Kalman peer-factor betas / higher re-hedge frequency), target stays.

Usage: python scripts/diag_a4_pnl_decomposition.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

MS = Path(__file__).parent.parent / "data" / "output" / "backtest" / "multisector"
SECTORS = ["semiconductors", "grid", "regional_banks", "utilities", "defense"]
ANN = 252


def load(sector, space):
    s = pd.read_csv(MS / f"{sector}_{space}_daily.csv",
                    index_col=0, parse_dates=True).iloc[:, 0]
    return s


def annvol(x):
    return float(x.std(ddof=1) * np.sqrt(ANN))


def main():
    print("[A4] PnL-leg decomposition: alpha_leg (residual) vs "
          "hedge_leg (hedged - residual)\n")
    hdr = (f"  {'sector':<16} {'corr(a,h)':>9} {'std(a)%':>8} {'std(h)%':>8} "
           f"{'std h/a':>7} {'mean(a)%/y':>10} {'mean(h)%/y':>10} {'net%/y':>8}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    rows = {}
    for sector in SECTORS:
        res = load(sector, "residual")
        hed = load(sector, "hedged")
        # identical book/days: align defensively anyway
        idx = res.index.intersection(hed.index)
        alpha = res.loc[idx]
        hedge = (hed.loc[idx] - alpha)
        # restrict to days where the book was active in either accounting
        active = (alpha != 0) | (hed.loc[idx] != 0)
        alpha, hedge = alpha[active], hedge[active]
        rows[sector] = (alpha, hedge)

        c = float(np.corrcoef(alpha, hedge)[0, 1])
        sa, sh = annvol(alpha), annvol(hedge)
        ma, mh = float(alpha.mean() * ANN), float(hedge.mean() * ANN)
        print(f"  {sector:<16} {c:>+9.3f} {sa:>8.2%} {sh:>8.2%} "
              f"{sh / sa:>7.2f} {ma:>+10.1%} {mh:>+10.1%} {ma + mh:>+8.1%}")

    # Portfolio level (equal-weight sleeves, union of dates, 0-fill)
    a_port = pd.concat([rows[s][0].rename(s) for s in SECTORS], axis=1) \
        .fillna(0.0).mean(axis=1)
    h_port = pd.concat([rows[s][1].rename(s) for s in SECTORS], axis=1) \
        .fillna(0.0).mean(axis=1)
    c = float(np.corrcoef(a_port, h_port)[0, 1])
    print("  " + "-" * (len(hdr) - 2))
    print(f"  {'PORTFOLIO (1/5)':<16} {c:>+9.3f} {annvol(a_port):>8.2%} "
          f"{annvol(h_port):>8.2%} {annvol(h_port) / annvol(a_port):>7.2f} "
          f"{a_port.mean() * ANN:>+10.1%} {h_port.mean() * ANN:>+10.1%} "
          f"{(a_port + h_port).mean() * ANN:>+8.1%}")

    # Reference: fully-unhedged factor leg (return - residual)
    print("\n  Reference - factor_leg = return_pnl - alpha_leg (unhedged):")
    for sector in SECTORS:
        res = load(sector, "residual")
        ret = load(sector, "return")
        idx = res.index.intersection(ret.index)
        alpha = res.loc[idx]
        fac = ret.loc[idx] - alpha
        active = (alpha != 0) | (ret.loc[idx] != 0)
        alpha, fac = alpha[active], fac[active]
        c = float(np.corrcoef(alpha, fac)[0, 1])
        print(f"    {sector:<16} corr(a,f) {c:>+6.3f}   std(f) {annvol(fac):>7.2%}"
              f"   mean(f) {fac.mean() * ANN:>+7.1%}/y")

    # Verdict
    print("\n  DECISION RULE:")
    print("    corr < -0.70                 -> STRUCTURAL: retrain on hedged-return target")
    print("    corr ~ 0 & std(h) >> std(a)  -> EXECUTION LAG: fix causal beta replication")


if __name__ == "__main__":
    main()
