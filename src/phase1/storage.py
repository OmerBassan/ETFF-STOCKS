"""
Storage module for exporting data to Parquet format
"""

import pandas as pd
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict


logger = logging.getLogger(__name__)


class DataStorage:
    """Handles data persistence to Parquet format"""
    
    def __init__(self, output_path: Path):
        """
        Initialize data storage
        
        Args:
            output_path: Path to output Parquet file
        """
        self.output_path = output_path
    
    def save_to_parquet(
        self, 
        data: pd.DataFrame, 
        metadata: Dict = None
    ) -> bool:
        """
        Save DataFrame to Parquet format with metadata
        
        Args:
            data: Multi-index DataFrame to save
            metadata: Optional metadata dictionary
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Add metadata to DataFrame attributes if provided
            if metadata:
                for key, value in metadata.items():
                    data.attrs[key] = value
            
            # Save to Parquet
            data.to_parquet(
                self.output_path,
                engine='pyarrow',
                compression='snappy',
                index=True
            )
            
            file_size_mb = self.output_path.stat().st_size / (1024 * 1024)
            logger.info(f"✓ Data saved to {self.output_path}")
            logger.info(f"  File size: {file_size_mb:.2f} MB")
            logger.info(f"  Shape: {data.shape}")
            
            return True
            
        except Exception as e:
            logger.error(f"✗ Failed to save data to Parquet: {str(e)}")
            return False
    
    def create_metadata(
        self,
        ticker_count: int,
        start_date: str,
        end_date: str,
        validation_passed: bool
    ) -> Dict:
        """
        Create metadata dictionary for the dataset
        
        Args:
            ticker_count: Number of tickers in dataset
            start_date: Start date of data
            end_date: End date of data
            validation_passed: Whether sanity checks passed
            
        Returns:
            Metadata dictionary
        """
        metadata = {
            'generation_timestamp': datetime.now().isoformat(),
            'ticker_count': ticker_count,
            'start_date': start_date,
            'end_date': end_date,
            'validation_passed': validation_passed,
            'phase': 'Phase 1 - Data Ingestion',
            'version': '1.0.0'
        }
        
        return metadata
    
    def load_from_parquet(self) -> pd.DataFrame:
        """
        Load DataFrame from Parquet file
        
        Returns:
            Loaded DataFrame
        """
        try:
            data = pd.read_parquet(self.output_path, engine='pyarrow')
            logger.info(f"✓ Data loaded from {self.output_path}")
            logger.info(f"  Shape: {data.shape}")
            return data
        except Exception as e:
            logger.error(f"✗ Failed to load data from Parquet: {str(e)}")
            return None
    
    def file_exists(self) -> bool:
        """Check if output Parquet file exists"""
        return self.output_path.exists()
    
    def get_latest_date(self) -> str:
        """
        Get the latest date in the existing Parquet file
        
        Returns:
            Latest date as string (YYYY-MM-DD) or None if file doesn't exist
        """
        if not self.file_exists():
            return None
        
        try:
            data = self.load_from_parquet()
            if data is None or data.empty:
                return None
            
            # Get the latest date from the Date index
            latest_date = data.index.get_level_values('Date').max()
            latest_date_str = latest_date.strftime('%Y-%m-%d')
            logger.info(f"Latest date in existing data: {latest_date_str}")
            return latest_date_str
        except Exception as e:
            logger.error(f"✗ Failed to get latest date: {str(e)}")
            return None
    
    def merge_and_save(
        self,
        new_data: pd.DataFrame,
        metadata: Dict = None
    ) -> bool:
        """
        Merge new data with existing data and save
        
        Args:
            new_data: New DataFrame to merge
            metadata: Optional metadata dictionary
            
        Returns:
            True if successful, False otherwise
        """
        try:
            if self.file_exists():
                logger.info("Existing data found - merging with new data...")
                existing_data = self.load_from_parquet()
                
                if existing_data is not None:
                    # Concatenate and remove duplicates
                    combined = pd.concat([existing_data, new_data])
                    combined = combined[~combined.index.duplicated(keep='last')]
                    combined = combined.sort_index()
                    
                    logger.info(f"Merged data shape: {combined.shape}")
                    logger.info(f"  Existing: {existing_data.shape[0]} rows")
                    logger.info(f"  New: {new_data.shape[0]} rows")
                    logger.info(f"  Combined: {combined.shape[0]} rows")
                    
                    return self.save_to_parquet(combined, metadata)
                else:
                    logger.warning("Could not load existing data - saving new data only")
                    return self.save_to_parquet(new_data, metadata)
            else:
                logger.info("No existing data - saving new data")
                return self.save_to_parquet(new_data, metadata)
        except Exception as e:
            logger.error(f"✗ Failed to merge and save data: {str(e)}")
            return False
