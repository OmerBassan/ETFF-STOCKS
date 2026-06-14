"""
Sanity checks module for validating fetched data quality
"""

import pandas as pd
import logging
from typing import Dict, List, Tuple


logger = logging.getLogger(__name__)


class SanityChecker:
    """Performs data quality checks on fetched ETF data"""
    
    def __init__(self, expected_ticker_count: int):
        """
        Initialize sanity checker
        
        Args:
            expected_ticker_count: Expected number of tickers (e.g., 300)
        """
        self.expected_ticker_count = expected_ticker_count
        self.validation_results = []
    
    def check_completeness(self, ticker_data: Dict[str, pd.DataFrame]) -> bool:
        """
        Check if all expected tickers were successfully fetched
        
        Args:
            ticker_data: Dictionary mapping ticker to DataFrame
            
        Returns:
            True if all tickers present, False otherwise
        """
        actual_count = len(ticker_data)
        passed = actual_count == self.expected_ticker_count
        
        result = {
            'check': 'Completeness',
            'passed': passed,
            'expected': self.expected_ticker_count,
            'actual': actual_count,
            'message': f"Fetched {actual_count}/{self.expected_ticker_count} tickers"
        }
        
        self.validation_results.append(result)
        
        if passed:
            logger.info(f"✓ Completeness check PASSED: {actual_count}/{self.expected_ticker_count} tickers")
        else:
            logger.error(f"✗ Completeness check FAILED: {actual_count}/{self.expected_ticker_count} tickers")
            missing_count = self.expected_ticker_count - actual_count
            logger.error(f"  Missing {missing_count} tickers")
        
        return passed
    
    def check_structure(self, ticker_data: Dict[str, pd.DataFrame]) -> bool:
        """
        Check if all tickers have identical date indices
        
        Args:
            ticker_data: Dictionary mapping ticker to DataFrame
            
        Returns:
            True if all have same date index, False otherwise
        """
        if not ticker_data:
            logger.error("✗ Structure check FAILED: No data to validate")
            return False
        
        # Get reference date index from first ticker
        reference_ticker = list(ticker_data.keys())[0]
        reference_dates = ticker_data[reference_ticker].index
        
        mismatched_tickers = []
        for ticker, data in ticker_data.items():
            if not data.index.equals(reference_dates):
                mismatched_tickers.append(ticker)
        
        passed = len(mismatched_tickers) == 0
        
        result = {
            'check': 'Structure',
            'passed': passed,
            'reference_ticker': reference_ticker,
            'reference_length': len(reference_dates),
            'mismatched_count': len(mismatched_tickers),
            'message': f"All tickers have identical date index" if passed else f"{len(mismatched_tickers)} tickers have mismatched indices"
        }
        
        self.validation_results.append(result)
        
        if passed:
            logger.info(f"✓ Structure check PASSED: All {len(ticker_data)} tickers have identical date index ({len(reference_dates)} days)")
        else:
            logger.error(f"✗ Structure check FAILED: {len(mismatched_tickers)} tickers have mismatched date indices")
            logger.error(f"  Mismatched tickers: {', '.join(mismatched_tickers[:10])}")
        
        return passed
    
    def check_values(self, ticker_data: Dict[str, pd.DataFrame]) -> bool:
        """
        Check that Adj_Close values are valid (not 0 or negative)
        and that NaN values exist only where expected
        
        Args:
            ticker_data: Dictionary mapping ticker to DataFrame
            
        Returns:
            True if all values valid, False otherwise
        """
        invalid_tickers = []
        
        for ticker, data in ticker_data.items():
            # Check for 0 or negative Adj_Close values
            adj_close = data['Adj_Close']
            invalid_mask = (adj_close <= 0) & (adj_close.notna())
            
            if invalid_mask.any():
                invalid_count = invalid_mask.sum()
                invalid_tickers.append((ticker, invalid_count))
                logger.error(f"  {ticker}: {invalid_count} invalid Adj_Close values (<=0)")

            # Check for negative Volume values
            volume = data['Volume']
            neg_vol_mask = (volume < 0) & (volume.notna())
            
            if neg_vol_mask.any():
                neg_vol_count = neg_vol_mask.sum()
                invalid_tickers.append((ticker, neg_vol_count))
                logger.error(f"  {ticker}: {neg_vol_count} negative Volume values")
        
        passed = len(invalid_tickers) == 0
        
        result = {
            'check': 'Value Validation',
            'passed': passed,
            'invalid_ticker_count': len(invalid_tickers),
            'message': "All Adj_Close values are valid (>0 or NaN)" if passed else f"{len(invalid_tickers)} tickers have invalid values"
        }
        
        self.validation_results.append(result)
        
        if passed:
            logger.info(f"✓ Value validation PASSED: All Adj_Close values are valid (>0 or NaN)")
        else:
            logger.error(f"✗ Value validation FAILED: {len(invalid_tickers)} tickers have invalid values")
        
        return passed
    
    def check_coverage(self, ticker_data: Dict[str, pd.DataFrame], min_coverage_pct: float = 80.0) -> bool:
        """
        Check that each ticker has sufficient data coverage
        
        Args:
            ticker_data: Dictionary mapping ticker to DataFrame
            min_coverage_pct: Minimum percentage of non-NaN values required
            
        Returns:
            True if all tickers meet coverage threshold, False otherwise
        """
        low_coverage_tickers = []
        
        for ticker, data in ticker_data.items():
            total_days = len(data)
            non_nan_days = data['Adj_Close'].notna().sum()
            coverage_pct = (non_nan_days / total_days) * 100
            
            if coverage_pct < min_coverage_pct:
                low_coverage_tickers.append((ticker, coverage_pct))
                logger.warning(f"  {ticker}: {coverage_pct:.1f}% coverage (below {min_coverage_pct}%)")
        
        passed = len(low_coverage_tickers) == 0
        
        result = {
            'check': 'Coverage',
            'passed': passed,
            'min_coverage_pct': min_coverage_pct,
            'low_coverage_count': len(low_coverage_tickers),
            'message': f"All tickers meet {min_coverage_pct}% coverage" if passed else f"{len(low_coverage_tickers)} tickers below {min_coverage_pct}% coverage"
        }
        
        self.validation_results.append(result)
        
        if passed:
            logger.info(f"✓ Coverage check PASSED: All tickers meet {min_coverage_pct}% coverage threshold")
        else:
            logger.warning(f"⚠ Coverage check WARNING: {len(low_coverage_tickers)} tickers below {min_coverage_pct}% coverage")
        
        return passed
    
    def run_all_checks(self, ticker_data: Dict[str, pd.DataFrame]) -> Tuple[bool, List[Dict]]:
        """
        Run all sanity checks
        
        Args:
            ticker_data: Dictionary mapping ticker to DataFrame
            
        Returns:
            Tuple of (all_passed, validation_results)
        """
        logger.info("=" * 60)
        logger.info("Running sanity checks...")
        logger.info("=" * 60)
        
        self.validation_results = []
        
        # Run all checks
        completeness_passed = self.check_completeness(ticker_data)
        structure_passed = self.check_structure(ticker_data)
        values_passed = self.check_values(ticker_data)
        coverage_passed = self.check_coverage(ticker_data)
        
        # Overall result
        all_passed = completeness_passed and structure_passed and values_passed
        
        logger.info("=" * 60)
        if all_passed:
            logger.info("✓ ALL SANITY CHECKS PASSED")
        else:
            logger.error("✗ SOME SANITY CHECKS FAILED")
        logger.info("=" * 60)
        
        return all_passed, self.validation_results
    
    def generate_report(self) -> str:
        """
        Generate a human-readable validation report
        
        Returns:
            Formatted report string
        """
        report_lines = [
            "=" * 60,
            "SANITY CHECK REPORT",
            "=" * 60,
            ""
        ]
        
        for result in self.validation_results:
            status = "✓ PASSED" if result['passed'] else "✗ FAILED"
            report_lines.append(f"{result['check']}: {status}")
            report_lines.append(f"  {result['message']}")
            report_lines.append("")
        
        report_lines.append("=" * 60)
        
        return "\n".join(report_lines)
