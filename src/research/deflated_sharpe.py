"""
Probabilistic & Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).

Why this exists
---------------
A raw Sharpe ratio is almost useless for judging a backtest, because:
  1. it ignores the *non-normality* (skew / fat tails) of strategy returns, and
  2. it ignores *selection bias* — when you try N strategy variants and keep the
     best, the winner's Sharpe is inflated even if none has real edge.

We have tried many configs against the same 2025 window (AF1, R1, R2, Run C, ...),
so our reported Sharpe is exactly the quantity Bailey/LdP warn about. The Deflated
Sharpe Ratio (DSR) is the probability that the *true* Sharpe is positive after
correcting for both effects. DSR > 0.95 is the usual "this is probably real" bar.

All maths use the standard normal via `statistics.NormalDist` (no scipy dependency).
Sharpe ratios here are **per-period** (e.g. per-day) unless you pass an annualized
SR together with the matching annualized benchmark — keep the units consistent.

References:
  - Bailey & Lopez de Prado (2014), "The Deflated Sharpe Ratio: Correcting for
    Selection Bias, Backtest Overfitting and Non-Normality", J. Portfolio Mgmt.
  - Bailey & Lopez de Prado (2012), "The Sharpe Ratio Efficient Frontier" (PSR).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Optional, Sequence

import numpy as np

_N = NormalDist()                 # standard normal
_EULER = 0.5772156649015329       # Euler-Mascheroni constant


# ── moment helpers ────────────────────────────────────────────────────────────

def sharpe_ratio(returns: Sequence[float], benchmark: float = 0.0) -> float:
    """Per-period Sharpe of a return series (population std, ddof=0)."""
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    sd = r.std(ddof=0)
    if sd == 0 or r.size == 0:
        return 0.0
    return float((r.mean() - benchmark) / sd)


def _standardized_moments(returns: Sequence[float]) -> tuple[float, float]:
    """Return (skew gamma3, NON-excess kurtosis gamma4); normal => (0, 3)."""
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    sd = r.std(ddof=0)
    if sd == 0 or r.size == 0:
        return 0.0, 3.0
    z = (r - r.mean()) / sd
    return float((z ** 3).mean()), float((z ** 4).mean())


# ── Probabilistic Sharpe Ratio ────────────────────────────────────────────────

def probabilistic_sharpe_ratio(sr: float, sr_benchmark: float, n: int,
                               skew: float = 0.0, kurtosis: float = 3.0) -> float:
    """
    PSR(sr_benchmark): P(true SR > sr_benchmark) given the estimate `sr`.

    Args:
        sr:           observed (per-period) Sharpe estimate.
        sr_benchmark: threshold to beat (0 = "is the strategy better than nothing").
        n:            number of return observations used to estimate `sr`.
        skew:         gamma3 of returns (0 for normal).
        kurtosis:     gamma4, NON-excess (3 for normal).

    Returns:
        Probability in [0, 1]. >0.95 is the usual significance bar.
    """
    if n < 2:
        return float("nan")
    denom = math.sqrt(max(1.0 - skew * sr + ((kurtosis - 1.0) / 4.0) * sr * sr, 1e-12))
    z = (sr - sr_benchmark) * math.sqrt(n - 1) / denom
    return float(_N.cdf(z))


# ── expected maximum Sharpe under N trials (the "deflation") ───────────────────

def expected_max_sharpe(n_trials: int, var_trial_sr: float) -> float:
    """
    Expected maximum of N i.i.d. trial Sharpe ratios drawn under the null (true
    SR = 0), via the Gumbel/extreme-value approximation used in the DSR paper.

    SR0 = sqrt(var_trial_sr) * [ (1-e_m)·Phi^-1(1 - 1/N) + e_m·Phi^-1(1 - 1/(N·e)) ]

    Args:
        n_trials:     number of independent strategy configurations tried (>= 1).
        var_trial_sr: variance of the Sharpe estimates ACROSS those trials.

    Returns:
        The benchmark Sharpe SR0 to deflate against. 0.0 for a single trial.
    """
    if n_trials <= 1 or var_trial_sr <= 0:
        return 0.0
    inv = _N.inv_cdf(1.0 - 1.0 / n_trials)
    inv_e = _N.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    return float(math.sqrt(var_trial_sr) * ((1.0 - _EULER) * inv + _EULER * inv_e))


# ── Deflated Sharpe Ratio ──────────────────────────────────────────────────────

@dataclass
class DSRResult:
    sharpe: float            # observed per-period SR
    sr_benchmark: float      # deflation threshold SR0
    psr: float               # PSR(0): significance ignoring selection bias
    dsr: float               # PSR(SR0): significance after deflation
    n_obs: int
    n_trials: int
    skew: float
    kurtosis: float

    def __str__(self) -> str:
        return (f"DSR={self.dsr:.3f}  PSR0={self.psr:.3f}  "
                f"SR={self.sharpe:+.4f}/period  SR0(benchmark)={self.sr_benchmark:.4f}  "
                f"[n={self.n_obs}, trials={self.n_trials}, skew={self.skew:+.2f}, "
                f"kurt={self.kurtosis:.2f}]")


def deflated_sharpe_ratio(returns: Sequence[float],
                          n_trials: int,
                          var_trial_sr: Optional[float] = None,
                          benchmark: float = 0.0) -> DSRResult:
    """
    Full DSR for a strategy return series.

    Args:
        returns:      per-period strategy returns (daily PnL).
        n_trials:     number of configurations tried on the same data (selection
                      bias). Pass the honest count — for us that includes every
                      AF/R/Run variant evaluated on the 2025 window.
        var_trial_sr: variance of trial Sharpes across those configs. If known
                      (we have several measured Sharpes), pass it. If None, we fall
                      back to the analytical variance of a single SR estimate under
                      the null, Var(SR_hat) ~ (1 + skew^2 ... )/(n-1); a conservative
                      proxy that still deflates with N.
        benchmark:    per-period SR the strategy must additionally beat (default 0).

    Returns:
        DSRResult (str-friendly).
    """
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    n = r.size
    sr = sharpe_ratio(r, benchmark=benchmark)
    skew, kurt = _standardized_moments(r)

    if var_trial_sr is None:
        # Analytical variance of the SR estimator (per-period units), used as a
        # stand-in for cross-trial dispersion when the latter is unknown.
        var_trial_sr = max((1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr * sr) / max(n - 1, 1), 1e-12)

    sr0 = expected_max_sharpe(n_trials, var_trial_sr)
    psr0 = probabilistic_sharpe_ratio(sr, 0.0, n, skew, kurt)
    dsr = probabilistic_sharpe_ratio(sr, sr0, n, skew, kurt)
    return DSRResult(sharpe=sr, sr_benchmark=sr0, psr=psr0, dsr=dsr,
                     n_obs=n, n_trials=n_trials, skew=skew, kurtosis=kurt)


def variance_of_trial_sharpes(trial_sharpes: Sequence[float]) -> float:
    """Variance (ddof=1) of the per-period Sharpes measured across tried configs."""
    s = np.asarray(trial_sharpes, dtype=float)
    s = s[~np.isnan(s)]
    if s.size < 2:
        return 0.0
    return float(s.var(ddof=1))
