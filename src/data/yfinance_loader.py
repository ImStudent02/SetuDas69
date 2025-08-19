"""YFinance data loader implementation."""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime
from typing import Optional, Dict, Any
from src.data.loaders import BaseStockDataLoader
from src.utils.exceptions import DataLoadingError
from src.utils.logging import get_logger

logger = get_logger(__name__)


class YFinanceLoader(BaseStockDataLoader):
    """Load stock data using yfinance library."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize YFinance loader.
        
        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
    
    def load_data(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        """Load stock data using yfinance.
        
        Args:
            symbol: Stock symbol (e.g., 'AAPL')
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
            
        Returns:
            DataFrame with stock data
            
        Raises:
            DataLoadingError: If data loading fails
        """
        try:
            logger.info(f"Fetching data for {symbol} using yfinance")
            
            # Create ticker object
            ticker = yf.Ticker(symbol)
            
            # Download data
            data = ticker.history(start=start_date, end=end_date)
            
            # Check if data is valid
            if data.empty:
                raise DataLoadingError(f"No data returned for {symbol}")
            
            # Process the data
            data = self._process_yfinance_data(data)
            
            # Clean and standardize
            data = self._clean_data(data)
            data = self._standardize_columns(data)
            
            logger.info(f"Successfully loaded {len(data)} records for {symbol}")
            return data
            
        except Exception as e:
            if isinstance(e, DataLoadingError):
                raise
            raise DataLoadingError(f"Failed to load data for {symbol}: {e}")
    
    def _process_yfinance_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Process raw yfinance data.
        
        Args:
            data: Raw data from yfinance
            
        Returns:
            Processed DataFrame
        """
        # yfinance returns data with proper column names already
        # Just need to rename to our standard format
        column_mapping = {
            'Open': 'open',
            'High': 'high',
            'Low': 'low',
            'Close': 'close',
            'Volume': 'volume'
        }
        
        data = data.rename(columns=column_mapping)
        
        # Add adjusted_close (yfinance Close is already adjusted)
        data['adjusted_close'] = data['close']
        
        # Remove any null entries
        data = data.dropna()
        
        # Ensure numeric types
        numeric_columns = ['open', 'high', 'low', 'close', 'volume', 'adjusted_close']
        for col in numeric_columns:
            if col in data.columns:
                data[col] = pd.to_numeric(data[col], errors='coerce')
        
        return data