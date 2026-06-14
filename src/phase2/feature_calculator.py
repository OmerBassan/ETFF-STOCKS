"""
Feature calculator module for Phase 2
Calculates logarithmic returns from price data
"""

import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


def calculate_log_returns(prices_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate logarithmic returns from Adj_Close prices
    """
    logger.info("Calculating logarithmic returns...")
    prices_wide = prices_df['Adj_Close'].unstack()
    log_prices = np.log(prices_wide)
    log_returns = log_prices - log_prices.shift(1)
    returns_df = log_returns.stack().to_frame('Return')
    return returns_df


def calculate_log_volume_change(prices_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate logarithmic change in Volume
    
    Formula: v(t,i) = ln(V(t,i)) - ln(V(t-1,i))
    
    Handling OTC/Forex:
    - If Volume is 0 or NaN, we treat it as missing.
    - Missing volume results in 0.0 (neutral) signal.
    
    Args:
        prices_df: Multi-index DataFrame with 'Volume' column
        
    Returns:
        DataFrame with 'Volume_Change' column
    """
    logger.info("Calculating logarithmic volume changes...")
    
    if 'Volume' not in prices_df.columns:
        logger.error("✗ 'Volume' column not found in prices_df")
        return pd.DataFrame(index=prices_df.index, columns=['Volume_Change'])

    # Unstack volume
    vol_wide = prices_df['Volume'].unstack()
    
    # Pre-handle 0/NaN: convert 0 to NaN so log(0) doesn't error, 
    # and we can handle them together later.
    vol_wide = vol_wide.replace(0, np.nan)
    
    # Calculate log changes
    log_vol = np.log(vol_wide)
    log_vol_change = log_vol - log_vol.shift(1)
    
    # OTC/Missing Handling: Fill with 0.0 (neutral)
    # The user specifically requested zero-padding for OTC volume.
    log_vol_change = log_vol_change.fillna(0.0)
    
    # Stack back
    volume_change_df = log_vol_change.stack().to_frame('Volume_Change')
    
    logger.info("✓ Log volume change calculation complete")
    return volume_change_df


def assemble_residual_features(
    residual_wide: pd.DataFrame,
    residual_std_wide: pd.DataFrame,
    clip: float,
    shock_threshold: float,
) -> pd.DataFrame:
    """
    Build the residual target columns from the residual matrix and its σ.

    The residual is ~zero-mean by construction (it's an OLS residual), so we
    z-score by scale only — no rolling-mean subtraction (PLAN.md §4):

        Residual_Normalized = clip(Residual / Residual_Sigma, ±clip)
        Shock_Resid         = 1 if |Residual_Normalized| ≥ shock_threshold

    Args:
        residual_wide:     (Date × Ticker) residuals e(t,i), NaN where undefined.
        residual_std_wide: (Date × Ticker) rolling std of residuals (ε-floored).
        clip:              ±clip on the normalized residual.
        shock_threshold:   |normalized| ≥ this ⇒ shock flag.

    Returns:
        Long (Date, Ticker) DataFrame with columns:
        Residual, Residual_Sigma, Residual_Normalized, Shock_Resid.
    """
    logger.info("Assembling residual target features...")

    normalized = (residual_wide / residual_std_wide).clip(-clip, clip)
    # NaN → 0 for tensor compatibility (matches return normalization).
    normalized_filled = normalized.fillna(0.0)
    shock = (normalized_filled.abs() >= shock_threshold).astype(int)

    out = pd.DataFrame({
        "Residual": residual_wide.stack(dropna=False),
        "Residual_Sigma": residual_std_wide.stack(dropna=False),
        "Residual_Normalized": normalized_filled.stack(dropna=False),
        "Shock_Resid": shock.stack(dropna=False),
    })

    n_shocks = int(out["Shock_Resid"].sum())
    n_valid = int(residual_wide.stack(dropna=True).shape[0])
    logger.info(f"  Residuals defined at {n_valid} points; "
                f"{n_shocks} flagged as >{shock_threshold}σ residual shocks "
                f"({100 * n_shocks / max(n_valid, 1):.2f}% of valid).")
    logger.info("✓ Residual feature assembly complete")
    return out


def validate_returns(returns_df: pd.DataFrame) -> bool:
    """
    Validate calculated returns for sanity
    
    Args:
        returns_df: DataFrame with 'Return' column
        
    Returns:
        True if validation passes, False otherwise
    """
    logger.info("Validating returns...")
    
    valid_returns = returns_df['Return'].dropna()
    
    if len(valid_returns) == 0:
        logger.error("✗ No valid returns found!")
        return False
    
    # Check for infinite values
    if np.isinf(valid_returns).any():
        logger.error("✗ Found infinite values in returns!")
        return False
    
    # Check mean is close to 0 (markets drift slightly positive, but should be small)
    mean_return = valid_returns.mean()
    if abs(mean_return) > 0.01:  # More than 1% average daily return is suspicious
        logger.warning(f"⚠ Mean return seems high: {mean_return:.4f} (1% daily = 250% annual)")
    
    # Check std is reasonable (1-3% daily is typical)
    std_return = valid_returns.std()
    if std_return < 0.001 or std_return > 0.1:
        logger.warning(f"⚠ Standard deviation seems unusual: {std_return:.4f}")
    
    logger.info(f"  Mean return: {mean_return:.6f}")
    logger.info(f"  Std return: {std_return:.6f}")
    logger.info("✓ Returns validation passed")
    
    return True
