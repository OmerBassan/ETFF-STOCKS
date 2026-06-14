"""
Kalman-filtered factor beta for the hedge (IMPROVEMENT_PLAN Step 3).

Research authority: 02_beta_drift.md. A trailing 60-day OLS beta (compute_rolling_beta)
is a *backward* average: under asymmetric compounding it lags regime breaks by up to half
its window, so the hedge it drives is stale exactly when it matters (2022-style crises).
A Kalman filter tracks beta as a latent random walk, updating it every day from the new
observation, so it adapts to regime shifts without the lag of a fixed lookback.

State-space model (per asset i):
    State:        beta_t = beta_{t-1} + w_t,            w_t ~ N(0, Q)
    Observation:  r_i,t = alpha_i + beta_t * r_f,t + eps_t,   eps_t ~ N(0, R_i,t)

The intercept alpha_i is carried as a second state with zero process noise (a constant
estimated from data), so only beta_t random-walks — matching the plan's scalar-beta
formulation while still fitting the per-asset intercept the observation equation needs.

CALIBRATION (2026-06-12, supersedes the 02_beta_drift.md point values)
----------------------------------------------------------------------
The report's mandated constants (Q=1e-4, R=1e-2) are mis-scaled for daily equity
returns: R=1e-2 asserts a 10% DAILY idiosyncratic vol (~100x too high), which makes
the filter distrust every observation and track a beta break SLOWER than the 60d OLS
it is meant to replace. Synthetic regime-break probe (beta 1.0->2.0, sigma_mkt=1%,
sigma_idio=0.2%; estimate 20 trading days after the break, truth 2.0):

    60d rolling OLS              -> 1.48
    Q=1e-4, R=1e-2 (report)      -> 1.13   (loses to OLS — defeats Step 3)
    Q=1e-3, R=2.5e-5 (true idio) -> 1.74   (beats OLS, pre-break std 0.04)

Fixed-R values only work when they match the asset's actual idio variance, which
varies per name and per regime — so the default is now r_obs="auto": a causal,
innovation-based EWMA estimate of R per asset (standard adaptive-Kalman practice).
q_beta default moves to 1e-3 so the filter clearly out-tracks OLS after breaks while
staying stable in calm regimes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class KalmanBeta:
    """
    Per-asset time-varying factor beta via a 2-state Kalman filter [alpha, beta].

    Q (process variance on beta) sets adaptivity: larger Q → beta tracks faster but
    noisier. R (observation variance) is the idiosyncratic return variance; with the
    default r_obs="auto" it is estimated per asset, per day from the EWMA of squared
    innovations (minus the predicted-state contribution), so the filter self-scales
    to each name's true noise level — see the module docstring for why the fixed
    report constants were retired.
    """

    def __init__(self, q_beta: float = 1e-3, r_obs="auto",
                 q_alpha: float = 0.0, beta0: float = 1.0, alpha0: float = 0.0,
                 p0: float = 1.0, r_init: float = 1e-4, r_span: int = 60,
                 r_floor: float = 1e-6):
        """
        Args:
            q_beta:  process variance of the beta random walk (adaptivity).
            r_obs:   "auto" (default) → adaptive per-asset observation variance via
                     EWMA of squared innovations; or a fixed float (legacy behaviour).
            q_alpha: process variance of the intercept (0 = constant alpha).
            beta0/alpha0/p0: prior state and prior covariance scale.
            r_init:  initial R per asset in auto mode (1e-4 ≈ 1% daily idio vol).
            r_span:  EWMA span (days) for the adaptive R estimate.
            r_floor: lower bound for the adaptive R (numerical safety).
        """
        self.q_beta = float(q_beta)
        self.r_obs = r_obs if isinstance(r_obs, str) else float(r_obs)
        self.q_alpha = float(q_alpha)
        self.beta0 = float(beta0)
        self.alpha0 = float(alpha0)
        self.p0 = float(p0)
        self.r_init = float(r_init)
        self.r_span = int(r_span)
        self.r_floor = float(r_floor)

    def fit(self, market_returns: pd.Series, asset_returns: pd.DataFrame) -> pd.DataFrame:
        """
        Filter a beta path for every asset against the market return series.

        Args:
            market_returns: (Date,) market (e.g. SPY) returns.
            asset_returns:  (Date x Ticker) asset returns. Pass the FULL history (not just
                            the test slice) so betas are warmed up before the test window —
                            same convention as compute_rolling_beta.

        Returns:
            beta_filtered: (Date x Ticker) filtered market beta, one value per date/asset.
                           Dates before an asset's first valid observation hold the beta0
                           prior (analogous to OLS warm-up NaNs, but never NaN).
        """
        mkt = market_returns.reindex(asset_returns.index).astype(float)
        R_mat = asset_returns.astype(float).values            # (T, N)
        m = mkt.values                                        # (T,)
        T, N = R_mat.shape

        # Per-asset state: x = [alpha, beta]; covariance P (2x2).
        x = np.tile(np.array([self.alpha0, self.beta0]), (N, 1)).astype(float)  # (N, 2)
        P = np.tile(np.eye(2) * self.p0, (N, 1, 1)).astype(float)               # (N, 2, 2)
        Q = np.diag([self.q_alpha, self.q_beta])                               # (2, 2)

        # Observation variance: adaptive per asset (EWMA of squared innovations,
        # causal — uses only innovations up to t), or the legacy fixed scalar.
        adaptive_r = isinstance(self.r_obs, str)
        r_vec = np.full(N, self.r_init if adaptive_r else self.r_obs, dtype=float)
        ew_alpha = 2.0 / (self.r_span + 1.0)                  # pandas-style EWMA weight

        betas = np.full((T, N), self.beta0, dtype=float)

        for t in range(T):
            # Predict (random walk): x unchanged, P grows by Q.
            P = P + Q

            mt = m[t]
            r_t = R_mat[t]                                    # (N,)
            valid = np.isfinite(r_t) & np.isfinite(mt)        # assets we can update today

            if np.isfinite(mt) and valid.any():
                H = np.array([1.0, mt])                       # observation row (2,)
                # Predicted observation and innovation per asset.
                y_hat = x[:, 0] + x[:, 1] * mt                # (N,)
                innov = r_t - y_hat                           # (N,)
                # S = H P H^T + R   (scalar per asset).
                PH = np.einsum('nij,j->ni', P, H)             # (N, 2) = P H^T
                HPH = np.einsum('i,ni->n', H, PH)             # (N,)
                S = HPH + r_vec                               # (N,)
                K = PH / S[:, None]                           # (N, 2) Kalman gain
                # Only update assets with a valid observation today.
                upd = valid
                x[upd] = x[upd] + K[upd] * innov[upd, None]
                # P = (I - K H) P
                KH = K[:, :, None] * H[None, None, :]          # (N, 2, 2)
                I_KH = np.eye(2)[None] - KH                    # (N, 2, 2)
                P[upd] = np.einsum('nij,njk->nik', I_KH[upd], P[upd])

                if adaptive_r:
                    # Innovation-based R estimate: E[innov^2] = HPH' + R, so the
                    # observation-noise sample is innov^2 - HPH' (floored). EWMA over
                    # r_span days; uses only data through t → fully causal.
                    r_sample = np.maximum(innov[upd] ** 2 - HPH[upd], self.r_floor)
                    r_vec[upd] = (1.0 - ew_alpha) * r_vec[upd] + ew_alpha * r_sample

            betas[t] = x[:, 1]

        return pd.DataFrame(betas, index=asset_returns.index, columns=asset_returns.columns)

    def neutralize(self, weights: pd.DataFrame, beta_filtered: pd.DataFrame,
                   gross_exposure: float = 1.0) -> pd.DataFrame:
        """
        Strip factor beta from a book using the Kalman-filtered beta.

        Identical residual-projection logic to portfolio.beta_neutralize — it feeds
        the Kalman beta as the SINGLE design column. `beta_filtered` can be a market
        or a sector beta path; whichever proxy `fit()` was given. (A beta_sector
        parameter used to exist here, but passing it made beta_neutralize drop the
        filtered beta from the design — audit C3 — so it was removed.) Local import
        avoids a circular dependency between this module and portfolio.py.
        """
        from phase6.portfolio import beta_neutralize
        return beta_neutralize(
            weights, beta_filtered,
            gross_exposure=gross_exposure,
        )
