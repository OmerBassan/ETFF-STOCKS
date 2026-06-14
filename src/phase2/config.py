"""
Configuration for Phase 2: Feature Engineering & Masking
"""

from pathlib import Path
from datetime import datetime
import logging


# Project paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
INPUT_PATH = DATA_DIR / "output" / "Raw_Market_Data.parquet"
OUTPUT_PATH = DATA_DIR / "output" / "Processed_Features.parquet"
ASSETS_PATH = DATA_DIR / "input" / "assets.csv"
LOG_DIR = DATA_DIR / "logs"

# Sector mode — set SECTOR_NAME to a non-None value to switch the pipeline to a
# single-sector single-stock run (e.g. "semiconductors").  Paths are derived
# automatically; FACTOR_METHOD is forced to "sector" when this is active.
SECTOR_NAME: str = None          # e.g. "semiconductors"
SECTOR_STOCKS_DIR: Path = DATA_DIR / "input" / "sector_stocks"

# Ensure directories exist
LOG_DIR.mkdir(parents=True, exist_ok=True)

# Normalization parameters
# IMPROVEMENT_PLAN Step 1 (07_architectural_audit.md): compressed 180 → 30 so the
# return/volume Z-scores react to acute volatility regime shifts instead of smoothing
# them out over a half-year lookback.
ROLLING_WINDOW: int = 30  # Days for rolling statistics
# Must be <= ROLLING_WINDOW (pandas constraint). Compressed 90 → 15 alongside the
# 180 → 30 window change (IMPROVEMENT_PLAN Step 1), preserving the half-window warm-up.
MIN_PERIODS: int = 15  # Minimum valid days for statistics calculation
CLIP_THRESHOLD: float = 4.0  # ±4 sigma clipping for outliers

# Factor model / residual targets (Avellaneda–Lee residual StatArb)
FACTOR_WINDOW: int = 180          # Rolling window (trailing, inclusive of t)
FACTOR_MIN_PERIODS: int = 90      # Min valid rows in window to emit a residual
# Residual definition: "eigen" (SPY + RMT eigenportfolios, DEFAULT) |
# "asset_class" (SPY + equal-weight class, legacy) | "market" (SPY only).
FACTOR_METHOD: str = "eigen"   # overridden to "sector" when SECTOR_NAME is set
MAX_FACTORS: int = 8              # k_max eigenportfolios kept (above MP edge)
FACTOR_RIDGE: float = 1e-6        # Tikhonov nudge for the Stage-C solve
MIN_PCA_ASSETS: int = 20          # Min fully-observed assets to run PCA in a window
USE_GROUP_FACTOR: bool = True     # asset_class equal-weight factor (legacy path only)
MARKET_TICKER: str = "SPY"        # Market factor / anchor / Beta proxy
RESIDUAL_CLIP: float = 5.0        # ±σ clip on Residual_Normalized
RESIDUAL_SHOCK_THRESHOLD: float = 2.0  # |Residual_Normalized| ≥ this ⇒ shock

# Expected dimensions
N_ASSETS: int = 97  # Number of ETFs (will be validated)

# Logging configuration
def setup_logging() -> logging.Logger:
    """Setup logging for Phase 2 pipeline"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = LOG_DIR / f"phase2_{timestamp}.log"
    
    # Create logger
    logger = logging.getLogger("phase2")
    logger.setLevel(logging.INFO)
    
    # File handler
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # Formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # Add handlers
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


# Module-level config object
class Config:
    """Configuration object for easy access.

    Call `activate_sector(name)` to switch all paths and the factor method to
    sector mode without modifying module-level constants.
    """

    # Paths
    input_path = INPUT_PATH
    output_path = OUTPUT_PATH
    assets_path = ASSETS_PATH
    log_dir = LOG_DIR

    # Parameters
    rolling_window = ROLLING_WINDOW
    min_periods = MIN_PERIODS
    clip_threshold = CLIP_THRESHOLD
    n_assets = N_ASSETS

    # Factor model / residual targets
    factor_window = FACTOR_WINDOW
    factor_min_periods = FACTOR_MIN_PERIODS
    factor_method = FACTOR_METHOD
    max_factors = MAX_FACTORS
    factor_ridge = FACTOR_RIDGE
    min_pca_assets = MIN_PCA_ASSETS
    use_group_factor = USE_GROUP_FACTOR
    market_ticker = MARKET_TICKER
    residual_clip = RESIDUAL_CLIP
    # When True, factor loadings are fit on [t-window, t-1] (no day-t look-ahead) →
    # the honest, tradeable residual target. Default False preserves legacy behaviour.
    # See TRAINING_PAINPOINTS 2026-06-07 (the t≈5 IC was largely this leak).
    # IMPROVEMENT_PLAN Step 1 (03_rmt_factor_isolation.md): flipped to True — the
    # contemporaneous-beta residual was an untradeable look-ahead leak (inflated Rank-IC).
    causal_factor = True
    residual_shock_threshold = RESIDUAL_SHOCK_THRESHOLD

    # Sector mode (None = ETF universe)
    sector_name = SECTOR_NAME
    # When set, load_sector_grouping reads this column from the sector CSV for
    # per-stock peer group labels instead of a uniform sector label.
    sub_sector_column: str = None

    def activate_sector(self, sector_name: str,
                        sub_sector_column: str | None = None) -> None:
        """Switch the pipeline to single-sector single-stock mode.

        Overrides input/output/assets paths and forces factor_method="sector".
        Safe to call multiple times (idempotent given the same sector_name).

        Args:
            sector_name:       E.g. "semiconductors". Drives path derivation.
            sub_sector_column: When set (e.g. "sub_sector"), each stock's peer
                               group is read from that CSV column rather than
                               every stock sharing one uniform group label.
        """
        self.sector_name = sector_name
        self.sub_sector_column = sub_sector_column
        self.input_path = DATA_DIR / "output" / f"Raw_Market_Data_{sector_name}.parquet"
        self.output_path = DATA_DIR / "output" / f"Processed_Features_{sector_name}.parquet"
        self.assets_path = SECTOR_STOCKS_DIR / f"{sector_name}.csv"
        self.factor_method = "sector"
        # 60-day OLS window is the validated default for sector mode: shorter window
        # stops absorbing high-frequency idiosyncratic shocks into the factor, doubling
        # median κ vs the 180-day ETF default. --window flag overrides this.
        self.factor_window = 60
        self.factor_min_periods = 30
        # Single-stock universe is typically smaller; relax the PCA floor.
        self.min_pca_assets = 5


config = Config()
