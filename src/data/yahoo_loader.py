"""Yahoo Finance data loader implementation."""

import pandas as pd
import numpy as np
import requests
import time
from datetime import datetime, timedelta
from typing import Optional, Dict, Any
from src.data.loaders import BaseStockDataLoader
from src.utils.exceptions import DataLoadingError
from src.utils.logging import get_logger

logger = get_logger(__name__)


class YahooFinanceLoader(BaseStockDataLoader):
    """Load stock data from Yahoo Finance API."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize Yahoo Finance loader.
        
        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        self.base_url = "https://query1.finance.yahoo.com/v7/finance/download"
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
    
    def load_data(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        """Load stock data from Yahoo Finance.
        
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
            # Convert dates to timestamps
            start_timestamp = int(datetime.strptime(start_date, '%Y-%m-%d').timestamp())
            end_timestamp = int(datetime.strptime(end_date, '%Y-%m-%d').timestamp())
            
            # Build URL
            url = f"{self.base_url}/{symbol}"
            params = {
                'period1': start_timestamp,
                'period2': end_timestamp,
                'interval': '1d',
                'events': 'history',
                'includeAdjustedClose': 'true'
            }
            
            logger.info(f"Fetching data for {symbol} from Yahoo Finance")
            
            # Make request with retry logic
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    response = self.session.get(url, params=params, timeout=30)
                    response.raise_for_status()
                    break
                except requests.exceptions.RequestException as e:
                    if attempt == max_retries - 1:
                        raise DataLoadingError(f"Failed to fetch data after {max_retries} attempts: {e}")
                    logger.warning(f"Attempt {attempt + 1} failed, retrying in 2 seconds...")
                    time.sleep(2)
            
            # Parse CSV data
            from io import StringIO
            csv_data = StringIO(response.text)
            data = pd.read_csv(csv_data)
            
            # Check if data is valid
            if data.empty or 'Date' not in data.columns:
                raise DataLoadingError(f"No valid data returned for {symbol}")
            
            # Process the data
            data = self._process_yahoo_data(data)
            
            # Clean and standardize
            data = self._clean_data(data)
            data = self._standardize_columns(data)
            
            logger.info(f"Successfully loaded {len(data)} records for {symbol}")
            return data
            
        except Exception as e:
            if isinstance(e, DataLoadingError):
                raise
            raise DataLoadingError(f"Failed to load data for {symbol}: {e}")
    
    def _process_yahoo_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Process raw Yahoo Finance data.
        
        Args:
            data: Raw data from Yahoo Finance
            
        Returns:
            Processed DataFrame
        """
        # Set date as index
        data['Date'] = pd.to_datetime(data['Date'])
        data.set_index('Date', inplace=True)
        
        # Rename columns to match our standard
        column_mapping = {
            'Open': 'open',
            'High': 'high',
            'Low': 'low',
            'Close': 'close',
            'Volume': 'volume',
            'Adj Close': 'adjusted_close'
        }
        
        data = data.rename(columns=column_mapping)
        
        # Remove any null entries that Yahoo sometimes includes
        data = data.replace('null', np.nan)
        data = data.dropna()
        
        # Ensure numeric types
        numeric_columns = ['open', 'high', 'low', 'close', 'volume', 'adjusted_close']
        for col in numeric_columns:
            if col in data.columns:
                data[col] = pd.to_numeric(data[col], errors='coerce')
        
        return data