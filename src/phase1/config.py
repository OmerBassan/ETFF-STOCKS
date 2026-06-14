"""
Configuration management for Phase 1 Data Ingestion
"""

from dataclasses import dataclass
from pathlib import Path
from datetime import datetime, timedelta
import logging


@dataclass
class Phase1Config:
    """Configuration for Phase 1 data ingestion pipeline"""
    
    # Project root directory
    PROJECT_ROOT: Path = Path(__file__).parent.parent.parent
    
    # Data paths
    INPUT_DIR: Path = PROJECT_ROOT / "data" / "input"
    OUTPUT_DIR: Path = PROJECT_ROOT / "data" / "output"
    LOGS_DIR: Path = PROJECT_ROOT / "data" / "logs"
    
    # Input/Output files
    OUTPUT_PARQUET_FILE: str = "Raw_Market_Data.parquet"

    # Required: sector CSV relative to INPUT_DIR (e.g. "sector_stocks/semiconductors.csv").
    # Pass via --sector on the CLI; the Parquet name is auto-derived as Raw_Market_Data_<stem>.parquet.
    SECTOR_UNIVERSE_FILE: str = None
    
    # Date range configuration
    # Production: Full 10-year historical data.
    # END_DATE defaults to today so incremental runs always catch up to the present.
    START_DATE: str = "2016-01-01"
    END_DATE: str = datetime.today().strftime('%Y-%m-%d')
    
    # Data fetching configuration
    COLUMNS_TO_FETCH: list = None  # Will be set in __post_init__
    
    # Rate limiting configuration
    BATCH_SIZE: int = 10  # Number of tickers to fetch per batch
    BATCH_DELAY_SECONDS: float = 2.0  # Delay between batches to avoid rate limits
    RETRY_ATTEMPTS: int = 3  # Number of retry attempts for failed requests
    RETRY_DELAY_SECONDS: float = 5.0  # Initial delay for retry (exponential backoff)
    
    # Logging configuration
    LOG_LEVEL: int = logging.INFO
    LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    def __post_init__(self):
        """Post-initialization setup"""
        # Set columns to fetch
        self.COLUMNS_TO_FETCH = ["Open", "Close", "Adj Close", "Volume"]
        
        # Ensure directories exist
        self.INPUT_DIR.mkdir(parents=True, exist_ok=True)
        self.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        self.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    
    @property
    def etf_universe_path(self) -> Path:
        """Full path to the sector universe CSV."""
        if not self.SECTOR_UNIVERSE_FILE:
            raise ValueError("SECTOR_UNIVERSE_FILE must be set. Pass --sector <name> on the CLI.")
        return self.INPUT_DIR / self.SECTOR_UNIVERSE_FILE

    @property
    def output_parquet_path(self) -> Path:
        """Full path to output Parquet file, named after the sector."""
        if not self.SECTOR_UNIVERSE_FILE:
            raise ValueError("SECTOR_UNIVERSE_FILE must be set. Pass --sector <name> on the CLI.")
        stem = Path(self.SECTOR_UNIVERSE_FILE).stem
        return self.OUTPUT_DIR / f"Raw_Market_Data_{stem}.parquet"
    
    @property
    def log_file_path(self) -> Path:
        """Full path to log file with timestamp"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return self.LOGS_DIR / f"phase1_{timestamp}.log"
    
    def setup_logging(self):
        """Configure logging for the pipeline"""
        logging.basicConfig(
            level=self.LOG_LEVEL,
            format=self.LOG_FORMAT,
            handlers=[
                logging.FileHandler(self.log_file_path),
                logging.StreamHandler()
            ]
        )
        return logging.getLogger(__name__)


# Global config instance
config = Phase1Config()
