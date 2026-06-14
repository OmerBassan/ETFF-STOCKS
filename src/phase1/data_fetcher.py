"""
Data fetcher module for downloading ETF historical data from Yahoo Finance
"""

import pandas as pd
import yfinance as yf
from typing import List, Dict
import logging
from tqdm import tqdm
import time
from datetime import datetime

from .config import config


logger = logging.getLogger(__name__)


class DataFetcher:
    """Fetches historical ETF data from Yahoo Finance with rate limit protection"""
    
    def __init__(self, start_date: str = None, end_date: str = None):
        """
        Initialize the data fetcher
        
        Args:
            start_date: Start date for data fetch (YYYY-MM-DD). Defaults to config.START_DATE
            end_date: End date for data fetch (YYYY-MM-DD). Defaults to config.END_DATE
        """
        self.start_date = start_date or config.START_DATE
        self.end_date = end_date or config.END_DATE
        self.columns_to_fetch = config.COLUMNS_TO_FETCH
        self.batch_size = config.BATCH_SIZE
        self.batch_delay = config.BATCH_DELAY_SECONDS
        self.retry_attempts = config.RETRY_ATTEMPTS
        self.retry_delay = config.RETRY_DELAY_SECONDS
        
        # Get NYSE trading calendar (using business days as approximation)
        self.nyse_calendar = self._get_nyse_calendar()
        
        logger.info(f"DataFetcher initialized: {self.start_date} to {self.end_date}")
        logger.info(f"Trading days in range: {len(self.nyse_calendar)}")
    
    def _get_nyse_calendar(self) -> pd.DatetimeIndex:
        """Get NYSE trading days for the date range using business days"""
        # Use pandas business day frequency as approximation for NYSE calendar
        # This will include most trading days (excludes weekends)
        trading_days = pd.bdate_range(start=self.start_date, end=self.end_date, freq='B')
        return trading_days
    
    def _fetch_single_ticker(self, ticker: str) -> pd.DataFrame:
        """
        Fetch data for a single ticker with retry logic
        
        Args:
            ticker: ETF ticker symbol
            
        Returns:
            DataFrame with Date, Open, Close, Adj Close columns
        """
        for attempt in range(self.retry_attempts):
            try:
                # Download data from Yahoo Finance
                data = yf.download(
                    ticker,
                    start=self.start_date,
                    end=self.end_date,
                    progress=False,
                    auto_adjust=False
                )
                
                if data.empty:
                    logger.warning(f"{ticker}: No data returned from Yahoo Finance")
                    return None
                
                # Select only required columns
                data = data[self.columns_to_fetch].copy()
                
                # Rename columns to remove spaces
                data.columns = ['Open', 'Close', 'Adj_Close', 'Volume']
                
                # Reindex to NYSE calendar (this will introduce NaN for non-trading days)
                data = data.reindex(self.nyse_calendar)
                
                # Validate: no 0 or negative values in Adj_Close
                invalid_values = (data['Adj_Close'] <= 0) & (data['Adj_Close'].notna())
                if invalid_values.any():
                    logger.error(f"{ticker}: Found {invalid_values.sum()} invalid Adj_Close values (<=0)")
                    return None
                
                logger.info(f"{ticker}: Successfully fetched {len(data)} days")
                return data
                
            except Exception as e:
                logger.warning(f"{ticker}: Attempt {attempt + 1}/{self.retry_attempts} failed: {str(e)}")
                if attempt < self.retry_attempts - 1:
                    # Exponential backoff
                    delay = self.retry_delay * (2 ** attempt)
                    time.sleep(delay)
                else:
                    logger.error(f"{ticker}: All retry attempts failed")
                    return None
    
    def fetch_all_tickers(self, tickers: List[str]) -> Dict[str, pd.DataFrame]:
        """
        Fetch data for all tickers with batch processing and rate limiting
        
        Args:
            tickers: List of ETF ticker symbols
            
        Returns:
            Dictionary mapping ticker to DataFrame
        """
        results = {}
        total_tickers = len(tickers)
        
        logger.info(f"Starting to fetch {total_tickers} tickers in batches of {self.batch_size}")
        
        # Process in batches
        for i in range(0, total_tickers, self.batch_size):
            batch = tickers[i:i + self.batch_size]
            batch_num = (i // self.batch_size) + 1
            total_batches = (total_tickers + self.batch_size - 1) // self.batch_size
            
            logger.info(f"Processing batch {batch_num}/{total_batches}")
            
            # Fetch each ticker in the batch
            for ticker in tqdm(batch, desc=f"Batch {batch_num}/{total_batches}"):
                data = self._fetch_single_ticker(ticker)
                if data is not None:
                    results[ticker] = data
            
            # Delay between batches (except for the last batch)
            if i + self.batch_size < total_tickers:
                logger.info(f"Waiting {self.batch_delay}s before next batch...")
                time.sleep(self.batch_delay)
        
        logger.info(f"Fetch complete: {len(results)}/{total_tickers} tickers successful")
        return results
    
    def combine_to_multiindex(self, ticker_data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Combine individual ticker DataFrames into a single multi-index DataFrame
        
        Args:
            ticker_data: Dictionary mapping ticker to DataFrame
            
        Returns:
            Multi-index DataFrame with (Date, Ticker) index
        """
        # Create list of DataFrames with ticker column
        dfs = []
        for ticker, data in ticker_data.items():
            df = data.copy()
            df['Ticker'] = ticker
            df['Date'] = df.index
            dfs.append(df)
        
        # Concatenate all DataFrames
        combined = pd.concat(dfs, ignore_index=True)
        
        # Set multi-index (Date, Ticker)
        combined = combined.set_index(['Date', 'Ticker'])
        
        # Sort index
        combined = combined.sort_index()
        
        logger.info(f"Combined data shape: {combined.shape}")
        return combined
