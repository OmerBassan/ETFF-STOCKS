"""
Normalizer module for Phase 2
Implements rolling window Z-score normalization with masking
"""

import pandas as pd
import numpy as np
import logging
from typing import Tuple

from .config import config

logger = logging.getLogger(__name__)


class RollingNormalizer:
    """
    Implements masked rolling window Z-score normalization
    
    Separates Shape (normalized patterns) from Scale (volatility)
    """
    
    def __init__(
        self, 
        window: int = None,
        min_periods: int = None,
        clip_threshold: float = None
    ):
        """
        Initialize normalizer
        
        Args:
            window: Rolling window size (default from config)
            min_periods: Minimum valid periods for statistics (default from config)
            clip_threshold: Clipping threshold in std devs (default from config)
        """
        self.window = window or config.rolling_window
        self.min_periods = min_periods or config.min_periods
        self.clip_threshold = clip_threshold or config.clip_threshold
        
        logger.info(f"RollingNormalizer initialized:")
        logger.info(f"  Window: {self.window} days")
        logger.info(f"  Min periods: {self.min_periods} days")
        logger.info(f"  Clip threshold: ±{self.clip_threshold}σ")
    
    def calculate_rolling_stats(
        self, 
        df: pd.DataFrame,
        column_name: str = 'Return'
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Calculate rolling mean and std for each asset using last N *valid* trading days
        
        Args:
            df: Multi-index DataFrame with the target feature column
            column_name: Column to process (default 'Return')
            
        Returns:
            Tuple of (rolling_mean, rolling_std) DataFrames
        """
        logger.info(f"Calculating rolling statistics for {column_name}...")
        
        # Unstack to (Date × Ticker) matrix
        wide_df = df[column_name].unstack()
        
        # Calculate rolling statistics using only valid (non-NaN) values
        # For each position, take last N valid values and calculate stats
        def rolling_mean_valid(series, window):
            """Rolling mean using last N valid values"""
            return series.rolling(window=window, min_periods=1).apply(
                lambda x: x.dropna().tail(window).mean() if len(x.dropna()) > 0 else np.nan,
                raw=False
            )
        
        def rolling_std_valid(series, window, min_periods):
            """Rolling std using last N valid values with minimum period requirement"""
            return series.rolling(window=window, min_periods=min_periods).apply(
                lambda x: x.dropna().tail(window).std() if len(x.dropna()) >= min_periods else np.nan,
                raw=False
            )
        
        logger.info(f"  Calculating rolling mean (window={self.window} valid days)...")
        rolling_mean = wide_df.apply(lambda col: rolling_mean_valid(col, self.window))
        
        logger.info(f"  Calculating rolling std (window={self.window} valid days, min_periods={self.min_periods})...")
        rolling_std = wide_df.apply(lambda col: rolling_std_valid(col, self.window, self.min_periods))
        
        # Replace NaN and zero std with reasonable epsilon
        SIGMA_EPSILON = 1e-6  # 0.0001% daily volatility
        n_nan = rolling_std.isna().sum().sum()
        n_zero = (rolling_std == 0).sum().sum()
        
        rolling_std = rolling_std.fillna(SIGMA_EPSILON).replace(0, SIGMA_EPSILON)
        
        if n_nan > 0:
            logger.warning(f"  Replaced {n_nan} NaN std values with epsilon ({SIGMA_EPSILON})")
        if n_zero > 0:
            logger.warning(f"  Replaced {n_zero} zero std values with epsilon ({SIGMA_EPSILON})")
        
        # Count how many values we actually have
        valid_mean_count = rolling_mean.notna().sum().sum()
        valid_std_count = rolling_std.notna().sum().sum()
        total_count = rolling_mean.size
        
        logger.info(f"  Valid rolling mean: {valid_mean_count}/{total_count} ({100*valid_mean_count/total_count:.1f}%)")
        logger.info(f"  Valid rolling std: {valid_std_count}/{total_count} ({100*valid_std_count/total_count:.1f}%)")
        
        if valid_std_count > 0:
            logger.info(f"  Rolling mean range: [{rolling_mean.min().min():.6f}, {rolling_mean.max().max():.6f}]")
            logger.info(f"  Rolling std range: [{rolling_std.min().min():.6f}, {rolling_std.max().max():.6f}]")
        
        logger.info("✓ Rolling statistics calculated")
        
        return rolling_mean, rolling_std
    
    def normalize_features(
        self,
        df: pd.DataFrame,
        rolling_mean: pd.DataFrame,
        rolling_std: pd.DataFrame,
        column_name: str,
        output_name: str
    ) -> pd.DataFrame:
        """
        Apply Z-score normalization to a specific feature column
        
        Formula: z = (x - μ) / σ
        
        Args:
            df: Multi-index DataFrame with the raw feature
            rolling_mean: Rolling mean for the feature
            rolling_std: Rolling std for the feature
            column_name: Name of the input column (e.g., 'Return' or 'Volume_Change')
            output_name: Name of the output column
            
        Returns:
            DataFrame with normalized column
        """
        logger.info(f"Normalizing {column_name} -> {output_name}...")
        
        # Unstack feature
        wide_feat = df[column_name].unstack()
        
        # Z-score transformation
        normalized = (wide_feat - rolling_mean) / rolling_std
        
        # Clip extreme values
        normalized_clipped = normalized.clip(-self.clip_threshold, self.clip_threshold)
        
        # Replace NaN with 0 for tensor compatibility
        normalized_filled = normalized_clipped.fillna(0)
        
        # Stack back to multi-index
        result_df = normalized_filled.stack().to_frame(output_name)
        
        logger.info(f"✓ {column_name} normalization complete")
        return result_df
    
    def create_attention_mask(self, returns_df: pd.DataFrame) -> pd.DataFrame:
        """
        Create binary attention mask
        
        Mask = 1 where data exists, 0 where NaN
        
        Args:
            returns_df: Multi-index DataFrame with 'Return' column
            
        Returns:
            DataFrame with 'Mask' column (binary 0/1)
        """
        logger.info("Creating attention mask...")
        
        # Binary mask: 1 where not NaN, 0 where NaN
        mask = (~returns_df['Return'].isna()).astype(int).to_frame('Mask')
        
        # Statistics
        n_total = len(mask)
        n_valid = mask['Mask'].sum()
        n_missing = n_total - n_valid
        
        logger.info(f"  Total positions: {n_total}")
        logger.info(f"  Valid (mask=1): {n_valid} ({100*n_valid/n_total:.1f}%)")
        logger.info(f"  Missing (mask=0): {n_missing} ({100*n_missing/n_total:.1f}%)")
        logger.info("✓ Attention mask created")
        
        return mask
    
    def extract_sigma(
        self,
        rolling_std: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Extract Sigma (local volatility) vector
        
        This is the rolling std that will be used by the MoE Gate
        
        Args:
            rolling_std: Rolling std (Date × Ticker)
            
        Returns:
            DataFrame with 'Sigma' column (multi-index)
        """
        logger.info("Extracting Sigma (local volatility)...")
        
        # Stack to multi-index
        sigma_df = rolling_std.stack().to_frame('Sigma')
        
        # Validation: Sigma should be positive and reasonable
        valid_sigma = sigma_df['Sigma'].dropna()
        
        if len(valid_sigma) > 0:
            logger.info(f"  Sigma range: [{valid_sigma.min():.6f}, {valid_sigma.max():.6f}]")
            logger.info(f"  Sigma mean: {valid_sigma.mean():.6f}")
            
            # Typical daily volatility is 0.5% - 5%
            if valid_sigma.min() < 0.001:
                logger.warning("⚠ Some Sigma values are very low (<0.1%)")
            if valid_sigma.max() > 0.1:
                logger.warning("⚠ Some Sigma values are very high (>10%)")
        
        logger.info("✓ Sigma extraction complete")
        return sigma_df
