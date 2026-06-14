"""
Phase 6: Performance & Risk Metrics

All functions operate on a daily strategy-return Series (simple returns, not
log) indexed by Date. These directly map to HW1's business success criteria.
"""

import numpy as np
import pandas as pd


# Below this many ACTIVE (non-zero) days, an annualised Sharpe is statistically
# meaningless: SE(Sharpe) ≈ √(1/n)·√252 is enormous, so a 62-day "Sharpe 7" is
# indistinguishable from noise. Reporting must flag (not silently print) such values.
MIN_SHARPE_SAMPLE = 250


def sharpe_reliable(daily_returns: pd.Series, min_sample: int = MIN_SHARPE_SAMPLE) -> bool:
    """True iff there are enough active (non-zero) days to trust an annualised Sharpe."""
    active = daily_returns[daily_returns != 0].dropna()
    return len(active) >= min_sample


def annualized_return(daily_returns: pd.Series, periods: int = 252) -> float:
    """Geometric annualised return."""
    daily_returns = daily_returns.dropna()
    if len(daily_returns) == 0:
        return 0.0
    growth = (1.0 + daily_returns).prod()
    years = len(daily_returns) / periods
    if years <= 0 or growth <= 0:
        return 0.0
    return growth ** (1.0 / years) - 1.0


def annualized_volatility(daily_returns: pd.Series, periods: int = 252) -> float:
    return float(daily_returns.std(ddof=1) * np.sqrt(periods))


def sharpe_ratio(daily_returns: pd.Series, periods: int = 252, rf: float = 0.0) -> float:
    """Annualised Sharpe ratio (risk-free assumed 0 unless supplied as daily rf)."""
    excess = daily_returns.dropna() - rf
    sd = excess.std(ddof=1)
    if sd == 0 or np.isnan(sd):
        return 0.0
    return float(excess.mean() / sd * np.sqrt(periods))


def sortino_ratio(daily_returns: pd.Series, periods: int = 252, rf: float = 0.0) -> float:
    excess = daily_returns.dropna() - rf
    downside = excess[excess < 0]
    dd = downside.std(ddof=1)
    if dd == 0 or np.isnan(dd):
        return 0.0
    return float(excess.mean() / dd * np.sqrt(periods))


def max_drawdown(daily_returns: pd.Series) -> float:
    """Maximum peak-to-trough drawdown of the cumulative equity curve (≤ 0)."""
    equity = (1.0 + daily_returns.fillna(0.0)).cumprod()
    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    return float(drawdown.min())


def calmar_ratio(daily_returns: pd.Series, periods: int = 252) -> float:
    mdd = abs(max_drawdown(daily_returns))
    if mdd == 0:
        return 0.0
    return annualized_return(daily_returns, periods) / mdd


def beta_alpha(daily_returns: pd.Series, market_returns: pd.Series, periods: int = 252):
    """
    OLS Beta and (annualised) alpha of the strategy vs the market proxy.
    Beta ≈ 0 is the market-neutrality target (HW1 §1.1 criterion 3).
    """
    df = pd.concat([daily_returns, market_returns], axis=1, join="inner").dropna()
    df.columns = ["strat", "mkt"]
    if len(df) < 2:
        return 0.0, 0.0
    var = df["mkt"].var(ddof=1)
    if var < 1e-8 or np.isnan(var):
        return 0.0, 0.0
    beta = float(df["strat"].cov(df["mkt"]) / var)
    daily_alpha = float(df["strat"].mean() - beta * df["mkt"].mean())
    return beta, daily_alpha * periods


def hit_rate(daily_returns: pd.Series) -> float:
    """Fraction of active days with positive PnL."""
    active = daily_returns[daily_returns != 0].dropna()
    if len(active) == 0:
        return 0.0
    return float((active > 0).mean())


def summarize(daily_returns: pd.Series,
              market_returns: pd.Series = None,
              turnover: pd.Series = None,
              periods: int = 252) -> dict:
    """Full metric bundle for a strategy return series."""
    out = {
        "total_return": float((1.0 + daily_returns.fillna(0.0)).prod() - 1.0),
        "annual_return": annualized_return(daily_returns, periods),
        "annual_vol": annualized_volatility(daily_returns, periods),
        "sharpe": sharpe_ratio(daily_returns, periods),
        "sortino": sortino_ratio(daily_returns, periods),
        "max_drawdown": max_drawdown(daily_returns),
        "calmar": calmar_ratio(daily_returns, periods),
        "hit_rate": hit_rate(daily_returns),
        "n_days": int(daily_returns.notna().sum()),
        "n_active_days": int((daily_returns != 0).sum()),
        "sharpe_reliable": sharpe_reliable(daily_returns),
    }
    if market_returns is not None:
        beta, alpha = beta_alpha(daily_returns, market_returns, periods)
        out["beta"] = beta
        out["annual_alpha"] = alpha
    if turnover is not None:
        out["avg_turnover"] = float(turnover.mean())
    return out
