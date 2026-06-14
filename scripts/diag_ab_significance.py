"""
Phase-A diagnostic A1b: is the A/B grid result statistically valid?

Tests, on the saved daily-return series from data/output/backtest/ab_grid/:
  1. Autocorrelation of daily PnL (overlapping 5d tranches -> AC inflates the
     naive Sharpe SE and the PSR/DSR, which assume independence).
  2. Stationary block bootstrap CI on the annualized Sharpe (residual+topk).
  3. PAIRED block bootstrap on the daily DIFFERENCE series:
       residual_topk - hedged_topk   ("the hedge eats the alpha")
       residual_topk - residual_kelly ("kelly destroys value")
     Paired design on identical days/predictions -> much tighter than
     comparing two independent Sharpes.
  4. Subperiod sign check: 2025 (fold-4 val, early-stopping-contaminated)
     vs 2026 YTD (the only fully untouched window).
  5. DSR sensitivity to the honest trial count (12 configured, but this grid
     added 6 more configurations).

Usage: python scripts/diag_ab_significance.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

AB = Path(__file__).parent.parent / "data" / "output" / "backtest" / "ab_grid"
ANN = 252
RNG = np.random.default_rng(42)
N_BOOT = 10_000
MEAN_BLOCK = 10  # expected block length >= hold horizon (5d) for the tranche AC


def load(name):
    s = pd.read_csv(AB / f"{name}_daily.csv", index_col=0, parse_dates=True).iloc[:, 0]
    return s[s != 0.0]  # active days only


def sharpe(x):
    sd = x.std(ddof=1)
    return float(x.mean() / sd * np.sqrt(ANN)) if sd > 0 else float("nan")


def stationary_bootstrap_idx(n, mean_block, rng):
    """Politis-Romano stationary bootstrap index sample of length n."""
    p = 1.0 / mean_block
    idx = np.empty(n, dtype=int)
    idx[0] = rng.integers(n)
    for t in range(1, n):
        idx[t] = rng.integers(n) if rng.random() < p else (idx[t - 1] + 1) % n
    return idx


def boot_sharpe_ci(x, n_boot=N_BOOT):
    x = np.asarray(x)
    n = len(x)
    out = np.empty(n_boot)
    for b in range(n_boot):
        out[b] = sharpe(pd.Series(x[stationary_bootstrap_idx(n, MEAN_BLOCK, RNG)]))
    return np.percentile(out, [2.5, 50, 97.5]), float((out <= 0).mean())


def boot_mean_diff(d, n_boot=N_BOOT):
    """Block-bootstrap P[mean(diff) <= 0] for a paired daily difference series."""
    d = np.asarray(d)
    n = len(d)
    out = np.empty(n_boot)
    for b in range(n_boot):
        out[b] = d[stationary_bootstrap_idx(n, MEAN_BLOCK, RNG)].mean()
    return float((out <= 0).mean()), np.percentile(out, [2.5, 97.5]) * ANN


def newey_west_sharpe_se(x, lags=10):
    """Lo (2002)-style SE of the Sharpe accounting for autocorrelation."""
    x = np.asarray(x)
    n = len(x)
    sr_daily = x.mean() / x.std(ddof=1)
    rho = [1.0] + [np.corrcoef(x[:-k], x[k:])[0, 1] for k in range(1, lags + 1)]
    # variance inflation factor for the mean under AC
    vif = 1 + 2 * sum((1 - k / (lags + 1)) * rho[k] for k in range(1, lags + 1))
    se_daily = np.sqrt((1 + 0.5 * sr_daily**2) / n) * np.sqrt(max(vif, 1e-9))
    return sr_daily * np.sqrt(ANN), se_daily * np.sqrt(ANN), vif


def dsr(sr_ann, n, skew, kurt, n_trials):
    """Deflated Sharpe (Bailey & Lopez de Prado)."""
    sr = sr_ann / np.sqrt(ANN)
    e_max = (1 - np.euler_gamma) * sps.norm.ppf(1 - 1 / n_trials) \
        + np.euler_gamma * sps.norm.ppf(1 - 1 / (n_trials * np.e))
    sr0 = e_max * np.sqrt(1 / (n - 1))   # expected max SR under null, n_trials tries
    num = (sr - sr0) * np.sqrt(n - 1)
    den = np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr**2)
    return float(sps.norm.cdf(num / den))


def main():
    rt = load("residual_topk")
    rk = load("residual_kelly")
    ht = load("hedged_topk")

    print(f"[A1b] statistical validity of the A/B grid  "
          f"(n active days: {len(rt)})\n")

    # 1. Autocorrelation
    ac = [np.corrcoef(rt[:-k], rt[k:])[0, 1] for k in range(1, 11)]
    print("  [1] residual_topk daily-PnL autocorrelation, lags 1-10:")
    print("      " + "  ".join(f"{a:+.2f}" for a in ac))
    sr_ann, se_ann, vif = newey_west_sharpe_se(rt)
    print(f"      Lo/NW-adjusted: Sharpe {sr_ann:+.2f} +/- {1.96 * se_ann:.2f} "
          f"(95% CI), AC variance-inflation x{vif:.2f}\n")

    # 2. Block-bootstrap CI on the headline Sharpe
    ci, p_neg = boot_sharpe_ci(rt)
    print(f"  [2] residual_topk Sharpe, stationary block bootstrap "
          f"({N_BOOT} draws, mean block {MEAN_BLOCK}d):")
    print(f"      95% CI [{ci[0]:+.2f}, {ci[2]:+.2f}]   median {ci[1]:+.2f}   "
          f"P[Sharpe<=0] = {p_neg:.4f}\n")

    # 3. Paired differences
    for label, a, b in [("residual_topk - hedged_topk  (hedge eats alpha?)", rt, ht),
                        ("residual_topk - residual_kelly (kelly harmful?)", rt, rk)]:
        d = (a - b).dropna()
        p, ci_d = boot_mean_diff(d.values)
        print(f"  [3] {label}")
        print(f"      mean diff {d.mean() * ANN:+.1%}/yr   95% CI "
              f"[{ci_d[0]:+.1%}, {ci_d[1]:+.1%}]   P[diff<=0] = {p:.4f}")
    print()

    # 4. Subperiod split
    print("  [4] residual_topk by subperiod:")
    for label, seg in [("2025 (fold-4 val year)", rt[rt.index < "2026-01-01"]),
                       ("2026 YTD (untouched)", rt[rt.index >= "2026-01-01"])]:
        print(f"      {label:<24} n={len(seg):>4}  Sharpe {sharpe(seg):+.2f}  "
              f"ann.ret {seg.mean() * ANN:+.1%}")
    print()

    # 5. DSR vs trial count
    sk, ku = float(sps.skew(rt)), float(sps.kurtosis(rt, fisher=False))
    print(f"  [5] DSR sensitivity (skew {sk:+.2f}, kurt {ku:.1f}, "
          f"n={len(rt)}):")
    for t in [12, 18, 30, 50]:
        print(f"      n_trials={t:>3}: DSR = {dsr(sharpe(rt), len(rt), sk, ku, t):.3f}"
              + ("   <- configured" if t == 12 else ""))


if __name__ == "__main__":
    main()
