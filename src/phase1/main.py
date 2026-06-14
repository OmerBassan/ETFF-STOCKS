"""
Main orchestrator for Phase 1 Data Ingestion Pipeline
"""

import pandas as pd
import logging
import sys
from pathlib import Path
from datetime import datetime

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from phase1.config import config
from phase1.data_fetcher import DataFetcher
from phase1.sanity_checks import SanityChecker
from phase1.storage import DataStorage


def load_etf_universe(file_path: Path) -> pd.DataFrame:
    """Load sector universe CSV. Only 'ticker' column is required."""
    logger = logging.getLogger(__name__)

    try:
        df = pd.read_csv(file_path)

        if 'ticker' not in df.columns:
            logger.error("Missing required column: 'ticker'")
            return None

        logger.info(f"✓ Loaded {len(df)} tickers from {file_path}")
        return df

    except FileNotFoundError:
        logger.error(f"✗ Universe file not found: {file_path}")
        return None
    except Exception as e:
        logger.error(f"✗ Error loading universe: {str(e)}")
        return None


def generate_summary_report(
    ticker_count: int,
    successful_count: int,
    validation_results: list,
    output_path: Path,
    incremental: bool = False
) -> str:
    """
    Generate summary report of the pipeline execution
    
    Args:
        ticker_count: Total number of tickers
        successful_count: Number of successfully fetched tickers
        validation_results: List of validation check results
        output_path: Path to output Parquet file
        incremental: Whether this was an incremental update
        
    Returns:
        Formatted summary report
    """
    mode = "INCREMENTAL UPDATE" if incremental else "FULL DATA LOAD"
    lines = [
        "=" * 70,
        f"PHASE 1 DATA INGESTION - SUMMARY REPORT ({mode})",
        "=" * 70,
        "",
        f"Date Range: {config.START_DATE} to {config.END_DATE}",
        f"Total Tickers: {ticker_count}",
        f"Successfully Fetched: {successful_count}",
        f"Failed: {ticker_count - successful_count}",
        "",
        "VALIDATION RESULTS:",
        "-" * 70
    ]
    
    for result in validation_results:
        status = "✓ PASSED" if result['passed'] else "✗ FAILED"
        lines.append(f"{result['check']}: {status}")
        lines.append(f"  {result['message']}")
    
    lines.extend([
        "",
        "-" * 70,
        f"Output File: {output_path}",
        f"File Size: {output_path.stat().st_size / (1024 * 1024):.2f} MB",
        "=" * 70
    ])
    
    return "\n".join(lines)


def main():
    """Main pipeline orchestrator with automatic incremental update support"""

    import argparse
    ap = argparse.ArgumentParser(description="Phase 1 data ingestion pipeline")
    ap.add_argument("--sector", required=True,
                    help="Sector CSV stem (e.g. 'defense'). Reads "
                         "sector_stocks/<name>.csv and writes Raw_Market_Data_<name>.parquet.")
    args, _ = ap.parse_known_args()
    config.SECTOR_UNIVERSE_FILE = f"sector_stocks/{args.sector}.csv"

    # Step 1: Setup logging
    logger = config.setup_logging()
    logger.info("=" * 70)
    logger.info("PHASE 1: DATA INGESTION PIPELINE")
    logger.info("=" * 70)
    logger.info(f"Configuration:")
    logger.info(f"  Date Range: {config.START_DATE} to {config.END_DATE}")
    logger.info(f"  Batch Size: {config.BATCH_SIZE}")
    logger.info(f"  Batch Delay: {config.BATCH_DELAY_SECONDS}s")
    logger.info("")
    
    # Step 2: Load ETF universe
    logger.info("Step 1/6: Loading ETF universe...")
    etf_universe = load_etf_universe(config.etf_universe_path)
    
    if etf_universe is None:
        logger.error("Pipeline failed: Could not load ETF universe")
        return False
    
    tickers = etf_universe['ticker'].tolist()
    logger.info(f"Loaded {len(tickers)} tickers")
    logger.info("")
    
    # Check for existing data and enable incremental update
    storage = DataStorage(config.output_parquet_path)
    latest_date = storage.get_latest_date()
    incremental_mode = False
    
    if latest_date:
        logger.info(f"📊 Existing data detected!")
        logger.info(f"  Latest date in file: {latest_date}")
        logger.info(f"  Configured start date: {config.START_DATE}")
        
        # Use the later of the two dates for incremental update
        latest_dt = datetime.strptime(latest_date, '%Y-%m-%d')
        config_dt = datetime.strptime(config.START_DATE, '%Y-%m-%d')
        
        if latest_dt >= config_dt:
            # Add one day to latest date to avoid duplicates
            next_day = latest_dt + pd.Timedelta(days=1)
            actual_start_date = next_day.strftime('%Y-%m-%d')
            logger.info(f"  ✓ Incremental update mode activated")
            logger.info(f"  Fetching data from: {actual_start_date} to {config.END_DATE}")
            incremental_mode = True
            
            # Check if there's actually new data to fetch
            if actual_start_date > config.END_DATE:
                logger.info(f"  ℹ No new data to fetch - already up to date!")
                logger.info("=" * 70)
                logger.info("✓ PIPELINE COMPLETED - NO UPDATE NEEDED")
                logger.info("=" * 70)
                return True
        else:
            actual_start_date = config.START_DATE
            logger.info(f"  Using configured start date (earlier than existing data)")
    else:
        logger.info(f"📥 No existing data - performing initial data load")
        actual_start_date = config.START_DATE
    
    logger.info("")
    
    # Step 3: Fetch historical data
    logger.info("Step 2/6: Fetching historical data from Yahoo Finance...")
    fetcher = DataFetcher(start_date=actual_start_date, end_date=config.END_DATE)
    ticker_data = fetcher.fetch_all_tickers(tickers)
    logger.info("")
    
    if not ticker_data:
        logger.error("Pipeline failed: No data fetched")
        return False
    
    # Step 4: Run sanity checks
    logger.info("Step 3/6: Running sanity checks...")
    checker = SanityChecker(expected_ticker_count=len(tickers))
    validation_passed, validation_results = checker.run_all_checks(ticker_data)
    logger.info("")
    
    # Print validation report
    report = checker.generate_report()
    logger.info(report)
    logger.info("")
    
    # Step 5: Combine data
    logger.info("Step 4/6: Combining data into multi-index DataFrame...")
    combined_data = fetcher.combine_to_multiindex(ticker_data)
    logger.info("")
    
    # Step 6: Save data (merge if incremental, replace if full load)
    logger.info("Step 5/6: Saving to Parquet...")
    
    metadata = storage.create_metadata(
        ticker_count=len(ticker_data),
        start_date=actual_start_date,
        end_date=config.END_DATE,
        validation_passed=validation_passed
    )
    
    if incremental_mode:
        logger.info("Using incremental merge mode...")
        save_success = storage.merge_and_save(combined_data, metadata)
    else:
        logger.info("Using full replacement mode...")
        save_success = storage.save_to_parquet(combined_data, metadata)
    
    logger.info("")
    
    if not save_success:
        logger.error("Pipeline failed: Could not save data")
        return False
    
    # Step 7: Generate summary report
    logger.info("Step 6/6: Generating summary report...")
    summary = generate_summary_report(
        ticker_count=len(tickers),
        successful_count=len(ticker_data),
        validation_results=validation_results,
        output_path=config.output_parquet_path,
        incremental=incremental_mode
    )
    
    # Console may be a legacy codepage (e.g. cp1255 on Windows) that can't encode
    # the report's unicode glyphs (✓, ✗, ⚠). Degrade gracefully instead of crashing;
    # the log file (UTF-8) keeps the full text.
    enc = sys.stdout.encoding or "utf-8"
    print("\n" + ("\n" + summary).encode(enc, errors="replace").decode(enc, errors="replace"))
    logger.info(summary)
    
    # Final status
    if validation_passed:
        logger.info("=" * 70)
        logger.info("✓ PIPELINE COMPLETED SUCCESSFULLY")
        logger.info("=" * 70)
        return True
    else:
        logger.warning("=" * 70)
        logger.warning("⚠ PIPELINE COMPLETED WITH WARNINGS")
        logger.warning("=" * 70)
        return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
