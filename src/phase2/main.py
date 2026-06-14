"""
Main orchestrator for Phase 2: Feature Engineering & Masking Pipeline
"""

import argparse
import pandas as pd
import logging
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from phase2.config import config, setup_logging
from phase2.feature_calculator import (
    calculate_log_returns,
    calculate_log_volume_change,
    validate_returns,
    assemble_residual_features,
)
from phase2.factor_model import compute_residuals, load_asset_class, load_sector_grouping
from phase2.normalizer import RollingNormalizer
from phase2.wavelet_calculator import calculate_wavelet_features
from phase2.hurst_calculator import calculate_hurst_features


def load_raw_data() -> pd.DataFrame:
    """
    Load raw market data from Phase 1
    
    Returns:
        DataFrame with multi-index (Date, Ticker) and Adj_Close column
    """
    logger = logging.getLogger(__name__)
    logger.info("Loading raw market data...")
    
    try:
        df = pd.read_parquet(config.input_path, engine='pyarrow')
        logger.info(f"✓ Loaded data from {config.input_path}")
        logger.info(f"  Shape: {df.shape}")
        logger.info(f"  Columns: {df.columns.tolist()}")
        logger.info(f"  Index names: {df.index.names}")
        
        # Validate structure
        if df.index.names != ['Date', 'Ticker']:
            logger.error(f"✗ Expected index names ['Date', 'Ticker'], got {df.index.names}")
            return None
        
        if 'Adj_Close' not in df.columns:
            logger.error(f"✗ 'Adj_Close' column not found")
            return None
        
        return df
        
    except FileNotFoundError:
        logger.error(f"✗ Input file not found: {config.input_path}")
        return None
    except Exception as e:
        logger.error(f"✗ Error loading data: {str(e)}")
        return None


def generate_summary_report(
    n_dates: int,
    n_tickers: int,
    n_total_points: int,
    n_valid_returns: int,
    n_valid_normalized: int
) -> str:
    """
    Generate summary report of the pipeline execution
    
    Args:
        n_dates: Number of unique dates
        n_tickers: Number of unique tickers
        n_total_points: Total data points
        n_valid_returns: Number of valid returns
        n_valid_normalized: Number of valid normalized values
        
    Returns:
        Formatted summary report
    """
    lines = [
        "=" * 70,
        "PHASE 2 FEATURE ENGINEERING - SUMMARY REPORT",
        "=" * 70,
        "",
        f"Input: {config.input_path.name}",
        f"Output: {config.output_path.name}",
        "",
        "DATA DIMENSIONS:",
        "-" * 70,
        f"Date range: {n_dates} unique dates",
        f"Assets: {n_tickers} tickers",
        f"Total data points: {n_total_points}",
        "",
        "FEATURE STATISTICS:",
        "-" * 70,
        f"Valid returns: {n_valid_returns} ({100*n_valid_returns/n_total_points:.1f}%)",
        f"Valid normalized: {n_valid_normalized} ({100*n_valid_normalized/n_total_points:.1f}%)",
        f"Missing (NaN): {n_total_points - n_valid_returns} ({100*(n_total_points - n_valid_returns)/n_total_points:.1f}%)",
        "",
        "OUTPUT COLUMNS:",
        "-" * 70,
        "  • Return: Log returns (with NaN preserved)",
        "  • Return_Normalized: Z-score normalized returns (NaN → 0)",
        "  • Volume_Normalized: Z-score normalized volume changes (NaN → 0)",
        "  • Wavelet_Trend_Norm: DWT cA3 reconstruction, Z-scored (macro trend)",
        "  • Wavelet_Medium_Norm: DWT cD3 reconstruction, Z-scored (medium cycles)",
        "  • Wavelet_Short_Norm: DWT cD2 reconstruction, Z-scored (short cycles)",
        "  • Wavelet_HF_Norm: DWT cD1 reconstruction, Z-scored (1-2 day HF shocks)",
        "  • Hurst: Rolling R/S Hurst exponent ∈ [0,1] (0.5=random walk default)",
        "  • Mask: Binary attention mask (0=missing, 1=valid)",
        "  • Sigma: Local volatility (rolling std of returns — gate regime signal)",
        "  • Residual: Factor-model residual e(t,i) = r − α − β·factors (target)",
        "  • Residual_Sigma: Rolling std of residuals (loss z-scoring scale)",
        "  • Residual_Normalized: Residual/Residual_Sigma, clipped ±5 (shock signal)",
        "  • Shock_Resid: 1 if |Residual_Normalized| ≥ 2 (peer-relative dislocation)",
        "",
        "-" * 70,
        f"Output file: {config.output_path}",
        f"File size: {config.output_path.stat().st_size / (1024 * 1024):.2f} MB",
        "=" * 70
    ]
    
    return "\n".join(lines)


def main():
    """Main pipeline orchestrator"""

    # Optional sector override: python -m src.phase2.main --sector semiconductors
    ap = argparse.ArgumentParser(description="Phase 2 feature engineering pipeline")
    ap.add_argument("--sector", default=None,
                    help="Sector name (e.g. 'semiconductors'). Overrides paths and "
                         "forces factor_method='sector'.")
    ap.add_argument("--sub-sector", default=None,
                    help="CSV column name to use as per-stock peer group labels "
                         "(e.g. 'sub_sector'). Only valid with --sector.")
    ap.add_argument("--window", type=int, default=None,
                    help="Override FACTOR_WINDOW (rolling OLS window in days). "
                         "E.g. --window 60 for the shorter-window experiment.")
    ap.add_argument("--causal", action="store_true",
                    help="Fit factor loadings on [t-window, t-1] (no day-t look-ahead) → "
                         "honest, tradeable residual target. See TRAINING_PAINPOINTS 2026-06-07.")
    args, _ = ap.parse_known_args()
    if args.sector:
        config.activate_sector(args.sector, sub_sector_column=args.sub_sector)
    if args.window:
        config.factor_window = args.window
        config.factor_min_periods = max(30, args.window // 2)
    if args.causal:
        config.causal_factor = True

    # Step 1: Setup logging
    logger = setup_logging()
    logger.info("=" * 70)
    logger.info("PHASE 2: FEATURE ENGINEERING & MASKING PIPELINE")
    logger.info("=" * 70)
    logger.info(f"Configuration:")
    logger.info(f"  Rolling window: {config.rolling_window} days")
    logger.info(f"  Min periods: {config.min_periods} days")
    logger.info(f"  Clip threshold: ±{config.clip_threshold}σ")
    logger.info("")
    
    # Step 2: Load raw data
    logger.info("Step 1/6: Loading raw market data...")
    raw_data = load_raw_data()
    
    if raw_data is None:
        logger.error("Pipeline failed: Could not load raw data")
        return False
    
    logger.info("")
    
    # Step 3: Calculate log returns and volume changes
    logger.info("Step 2/6: Calculating log returns and volume changes...")
    returns_df = calculate_log_returns(raw_data)
    volume_df = calculate_log_volume_change(raw_data)
    
    if not validate_returns(returns_df):
        logger.error("Pipeline failed: Returns validation failed")
        return False
    
    logger.info("")
    
    # Step 4: Initialize normalizer
    logger.info("Step 3/6: Initializing normalizer...")
    normalizer = RollingNormalizer()
    logger.info("")
    
    # Step 5: Calculate rolling statistics
    logger.info("Step 4/6: Calculating rolling statistics for both channels...")
    ret_mean, ret_std = normalizer.calculate_rolling_stats(returns_df, column_name='Return')
    vol_mean, vol_std = normalizer.calculate_rolling_stats(volume_df, column_name='Volume_Change')
    logger.info("")
    
    # Step 6: Normalize features
    logger.info("Step 5/6: Normalizing features and creating masks...")
    norm_ret_df = normalizer.normalize_features(returns_df, ret_mean, ret_std, 'Return', 'Return_Normalized')
    norm_vol_df = normalizer.normalize_features(volume_df, vol_mean, vol_std, 'Volume_Change', 'Volume_Normalized')

    mask_df = normalizer.create_attention_mask(returns_df)
    sigma_df = normalizer.extract_sigma(ret_std)
    logger.info("")

    # Step 6b: Wavelet features
    logger.info("Step 5b/6: Computing wavelet decomposition features...")
    wavelet_df = calculate_wavelet_features(returns_df)
    logger.info("")

    # Step 6c: Hurst exponent
    logger.info("Step 5c/6: Computing rolling Hurst exponent...")
    hurst_df = calculate_hurst_features(returns_df)
    logger.info("")

    # Step 6d: Residual targets (Avellaneda–Lee factor model — PLAN.md §3 Opt 1)
    logger.info("Step 5d/6: Computing spread-residual targets (factor model)...")
    returns_wide = returns_df['Return'].unstack()
    if config.sector_name:
        # Sector mode: stocks share a peer-group factor (uniform or sub-sector).
        asset_class = load_sector_grouping(
            config.assets_path, config.sector_name, config.market_ticker,
            sub_sector_column=config.sub_sector_column,
        )
        n_tradeable = (asset_class != "market_only").sum()
        if config.sub_sector_column:
            groups = asset_class[asset_class != "market_only"].value_counts().to_dict()
            logger.info(f"  Sector mode: sub-sector grouping from '{config.sub_sector_column}' "
                        f"— {n_tradeable} tickers across {len(groups)} groups: {groups}")
        else:
            logger.info(f"  Sector mode: grouping = {config.sector_name} "
                        f"({n_tradeable} tradeable tickers)")
    else:
        asset_class = load_asset_class(config.assets_path)
    residual_wide, hedged_wide = compute_residuals(
        returns_wide,
        asset_class,
        window=config.factor_window,
        min_periods=config.factor_min_periods,
        factor_method=config.factor_method,
        use_group_factor=config.use_group_factor,
        market_ticker=config.market_ticker,
        k_max=config.max_factors,
        ridge=config.factor_ridge,
        min_pca_assets=config.min_pca_assets,
        causal=getattr(config, "causal_factor", False),
        return_hedged=True,
    )
    # Rolling σ of residuals (ε-floored, used as the loss z-scoring scale).
    resid_normalizer = RollingNormalizer(
        window=config.factor_window,
        min_periods=config.factor_min_periods,
        clip_threshold=config.residual_clip,
    )
    residual_long = residual_wide.stack(dropna=False).to_frame('Residual')
    _, residual_std_wide = resid_normalizer.calculate_rolling_stats(residual_long, 'Residual')
    residual_df = assemble_residual_features(
        residual_wide,
        residual_std_wide,
        clip=config.residual_clip,
        shock_threshold=config.residual_shock_threshold,
    )

    # Phase-B target: drift-INCLUSIVE hedged return r − β·f (keeps the asset's own
    # drift; only factor exposure removed). The A4/A7 autopsy showed the residual's
    # subtracted drift is a structurally-short, unhedgeable position — this column is
    # the tradeable target the single-MLP retrain predicts. Raw value + its rolling σ
    # (same factor-window scale as Residual_Sigma) are all the loss path needs; we do
    # NOT subtract the rolling mean (the drift must stay IN the target).
    hedged_long = hedged_wide.stack(dropna=False).to_frame('Hedged_Return')
    _, hedged_std_wide = resid_normalizer.calculate_rolling_stats(hedged_long, 'Hedged_Return')
    hedged_df = pd.DataFrame({
        "Hedged_Return": hedged_wide.stack(dropna=False),
        "Hedged_Return_Sigma": hedged_std_wide.stack(dropna=False),
    })
    n_hed = int(hedged_wide.stack(dropna=True).shape[0])
    logger.info(f"  Hedged_Return (drift-inclusive target) defined at {n_hed} points.")
    logger.info("")

    # Step 7: Combine all features
    logger.info("Step 6/6: Combining features and saving...")

    # Merge all features into single DataFrame
    features_df = returns_df.join(
        [norm_ret_df, norm_vol_df, wavelet_df, hurst_df, mask_df, sigma_df,
         residual_df, hedged_df]
    )
    
    logger.info(f"  Combined features shape: {features_df.shape}")
    logger.info(f"  Columns: {features_df.columns.tolist()}")
    
    # Save to Parquet
    features_df.to_parquet(
        config.output_path,
        engine='pyarrow',
        compression='snappy',
        index=True
    )
    
    file_size_mb = config.output_path.stat().st_size / (1024 * 1024)
    logger.info(f"✓ Features saved to {config.output_path}")
    logger.info(f"  File size: {file_size_mb:.2f} MB")
    logger.info("")
    
    # Step 8: Generate summary report
    n_dates = features_df.index.get_level_values('Date').nunique()
    n_tickers = features_df.index.get_level_values('Ticker').nunique()
    n_total = len(features_df)
    n_valid_returns = features_df['Return'].notna().sum()
    n_valid_normalized = (features_df['Return_Normalized'] != 0).sum()
    
    summary = generate_summary_report(
        n_dates=n_dates,
        n_tickers=n_tickers,
        n_total_points=n_total,
        n_valid_returns=n_valid_returns,
        n_valid_normalized=n_valid_normalized
    )
    
    # Console may be a legacy codepage (e.g. cp1255 on Windows) that can't encode
    # the report's unicode glyphs (→, •, σ). Degrade gracefully instead of crashing;
    # the log file (UTF-8) keeps the full text.
    enc = sys.stdout.encoding or "utf-8"
    print("\n" + ("\n" + summary).encode(enc, errors="replace").decode(enc, errors="replace"))
    logger.info(summary)
    
    # Final status
    logger.info("=" * 70)
    logger.info("✓ PIPELINE COMPLETED SUCCESSFULLY")
    logger.info("=" * 70)
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
