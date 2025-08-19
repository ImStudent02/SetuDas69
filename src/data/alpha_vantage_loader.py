"""Alpha Vantage API data loader implementation."""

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


class AlphaVantageLoader(BaseStockDataLoader):
    """Load stock data using Alpha Vantage API."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize Alpha Vantage loader.
        
        Args:
            config: Configuration dictionary containing API key and settings
        """
        super().__init__(config)
        
        # API configuration
        self.api_key = self.config.get('api_key')
        if not self.api_key:
            raise DataLoadingError("Alpha Vantage API key is required")
        
        self.base_url = "https://www.alphavantage.co/query"
        self.rate_limit = self.config.get('rate_limit', 5)  # requests per minute
        self.timeout = self.config.get('timeout', 30)
        self.retry_attempts = self.config.get('retry_attempts', 3)
        self.retry_delay = self.config.get('retry_delay', 60)  # seconds
        
        # Rate limiting
        self._last_request_time = 0
        self._request_count = 0
        self._request_window_start = time.time()
    
    def load_data(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        """Load stock data using Alpha Vantage API.
        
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
            logger.info(f"Fetching data for {symbol} using Alpha Vantage API")
            
            # Determine the best function to use based on date range
            start_dt = datetime.strptime(start_date, '%Y-%m-%d')
            end_dt = datetime.strptime(end_date, '%Y-%m-%d')
            days_diff = (end_dt - start_dt).days
            
            if days_diff <= 100:
                # Use intraday data for short periods (more granular)
                data = self._fetch_intraday_data(symbol, start_date, end_date)
            else:
                # Use daily data for longer periods
                data = self._fetch_daily_data(symbol, start_date, end_date)
            
            if data.empty:
                raise DataLoadingError(f"No data returned for {symbol}")
            
            # Filter by date range
            data = self._filter_by_date_range(data, start_date, end_date)
            
            # Process and standardize the data
            data = self._process_alpha_vantage_data(data)
            data = self._clean_data(data)
            data = self._standardize_columns(data)
            
            logger.info(f"Successfully loaded {len(data)} records for {symbol}")
            return data
            
        except Exception as e:
            if isinstance(e, DataLoadingError):
                raise
            raise DataLoadingError(f"Failed to load data for {symbol}: {e}")
    
    def _fetch_daily_data(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        """Fetch daily stock data from Alpha Vantage.
        
        Args:
            symbol: Stock symbol
            start_date: Start date
            end_date: End date
            
        Returns:
            DataFrame with daily stock data
        """
        params = {
            'function': 'TIME_SERIES_DAILY_ADJUSTED',
            'symbol': symbol,
            'apikey': self.api_key,
            'outputsize': 'full',
            'datatype': 'json'
        }
        
        data = self._make_api_request(params)
        
        # Parse the response
        if 'Time Series (Daily)' not in data:
            if 'Error Message' in data:
                raise DataLoadingError(f"Alpha Vantage API error: {data['Error Message']}")
            elif 'Note' in data:
                raise DataLoadingError(f"Alpha Vantage API limit: {data['Note']}")
            else:
                raise DataLoadingError("Unexpected API response format")
        
        time_series = data['Time Series (Daily)']
        
        # Convert to DataFrame
        df_data = []
        for date_str, values in time_series.items():
            row = {
                'date': pd.to_datetime(date_str),
                'open': float(values['1. open']),
                'high': float(values['2. high']),
                'low': float(values['3. low']),
                'close': float(values['4. close']),
                'adjusted_close': float(values['5. adjusted close']),
                'volume': int(values['6. volume'])
            }
            df_data.append(row)
        
        df = pd.DataFrame(df_data)
        df.set_index('date', inplace=True)
        df.sort_index(inplace=True)
        
        return df
    
    def _fetch_intraday_data(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        """Fetch intraday stock data from Alpha Vantage.
        
        Args:
            symbol: Stock symbol
            start_date: Start date
            end_date: End date
            
        Returns:
            DataFrame with intraday stock data aggregated to daily
        """
        params = {
            'function': 'TIME_SERIES_INTRADAY',
            'symbol': symbol,
            'interval': '60min',  # 1-hour intervals
            'apikey': self.api_key,
            'outputsize': 'full',
            'datatype': 'json'
        }
        
        data = self._make_api_request(params)
        
        # Parse the response
        time_series_key = 'Time Series (60min)'
        if time_series_key not in data:
            if 'Error Message' in data:
                raise DataLoadingError(f"Alpha Vantage API error: {data['Error Message']}")
            elif 'Note' in data:
                raise DataLoadingError(f"Alpha Vantage API limit: {data['Note']}")
            else:
                raise DataLoadingError("Unexpected API response format")
        
        time_series = data[time_series_key]
        
        # Convert to DataFrame
        df_data = []
        for datetime_str, values in time_series.items():
            row = {
                'datetime': pd.to_datetime(datetime_str),
                'open': float(values['1. open']),
                'high': float(values['2. high']),
                'low': float(values['3. low']),
                'close': float(values['4. close']),
                'volume': int(values['5. volume'])
            }
            df_data.append(row)
        
        df = pd.DataFrame(df_data)
        df.set_index('datetime', inplace=True)
        df.sort_index(inplace=True)
        
        # Aggregate to daily data
        daily_data = df.groupby(df.index.date).agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        })
        
        # Convert index back to datetime
        daily_data.index = pd.to_datetime(daily_data.index)
        daily_data['adjusted_close'] = daily_data['close']  # No adjustment info in intraday
        
        return daily_data
    
    def _make_api_request(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Make API request with rate limiting and retry logic.
        
        Args:
            params: API request parameters
            
        Returns:
            JSON response data
        """
        for attempt in range(self.retry_attempts):
            try:
                # Apply rate limiting
                self._apply_rate_limit()
                
                # Make the request
                logger.debug(f"Making Alpha Vantage API request (attempt {attempt + 1})")
                response = requests.get(
                    self.base_url,
                    params=params,
                    timeout=self.timeout
                )
                
                response.raise_for_status()
                data = response.json()
                
                # Check for API limit messages
                if 'Note' in data and 'call frequency' in data['Note']:
                    if attempt < self.retry_attempts - 1:
                        logger.warning(f"API rate limit hit, waiting {self.retry_delay}s before retry")
                        time.sleep(self.retry_delay)
                        continue
                    else:
                        raise DataLoadingError(f"API rate limit exceeded: {data['Note']}")
                
                return data
                
            except requests.exceptions.RequestException as e:
                if attempt < self.retry_attempts - 1:
                    logger.warning(f"Request failed (attempt {attempt + 1}): {e}")
                    time.sleep(self.retry_delay)
                    continue
                else:
                    raise DataLoadingError(f"API request failed after {self.retry_attempts} attempts: {e}")
            
            except Exception as e:
                if attempt < self.retry_attempts - 1:
                    logger.warning(f"Unexpected error (attempt {attempt + 1}): {e}")
                    time.sleep(self.retry_delay)
                    continue
                else:
                    raise DataLoadingError(f"Unexpected error after {self.retry_attempts} attempts: {e}")
        
        raise DataLoadingError("Failed to make API request")
    
    def _apply_rate_limit(self) -> None:
        """Apply rate limiting to API requests."""
        current_time = time.time()
        
        # Reset request count if window has passed
        if current_time - self._request_window_start >= 60:  # 1 minute window
            self._request_count = 0
            self._request_window_start = current_time
        
        # Check if we've hit the rate limit
        if self._request_count >= self.rate_limit:
            sleep_time = 60 - (current_time - self._request_window_start)
            if sleep_time > 0:
                logger.info(f"Rate limit reached, sleeping for {sleep_time:.1f} seconds")
                time.sleep(sleep_time)
                self._request_count = 0
                self._request_window_start = time.time()
        
        # Increment request count
        self._request_count += 1
        self._last_request_time = current_time
    
    def _filter_by_date_range(self, data: pd.DataFrame, start_date: str, end_date: str) -> pd.DataFrame:
        """Filter data by date range.
        
        Args:
            data: DataFrame with date index
            start_date: Start date string
            end_date: End date string
            
        Returns:
            Filtered DataFrame
        """
        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)
        
        # Filter by date range
        mask = (data.index >= start_dt) & (data.index <= end_dt)
        filtered_data = data[mask]
        
        return filtered_data
    
    def _process_alpha_vantage_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Process raw Alpha Vantage data.
        
        Args:
            data: Raw data from Alpha Vantage
            
        Returns:
            Processed DataFrame
        """
        # Ensure all numeric columns are properly typed
        numeric_columns = ['open', 'high', 'low', 'close', 'volume', 'adjusted_close']
        for col in numeric_columns:
            if col in data.columns:
                data[col] = pd.to_numeric(data[col], errors='coerce')
        
        # Remove any rows with NaN values
        data = data.dropna()
        
        # Validate OHLC data
        invalid_ohlc = (
            (data['high'] < data['low']) |
            (data['high'] < data['open']) |
            (data['high'] < data['close']) |
            (data['low'] > data['open']) |
            (data['low'] > data['close'])
        )
        
        if invalid_ohlc.any():
            logger.warning(f"Found {invalid_ohlc.sum()} rows with invalid OHLC data, removing them")
            data = data[~invalid_ohlc]
        
        # Validate volume data
        if 'volume' in data.columns:
            invalid_volume = data['volume'] < 0
            if invalid_volume.any():
                logger.warning(f"Found {invalid_volume.sum()} rows with negative volume, setting to 0")
                data.loc[invalid_volume, 'volume'] = 0
        
        return data
    
    def get_available_symbols(self) -> pd.DataFrame:
        """Get list of available symbols from Alpha Vantage.
        
        Returns:
            DataFrame with symbol information
            
        Note:
            This is a premium feature in Alpha Vantage API.
            For free tier, you need to know the symbols you want to query.
        """
        try:
            params = {
                'function': 'LISTING_STATUS',
                'apikey': self.api_key
            }
            
            response = requests.get(self.base_url, params=params, timeout=self.timeout)
            response.raise_for_status()
            
            # The response is CSV format for this endpoint
            from io import StringIO
            csv_data = StringIO(response.text)
            symbols_df = pd.read_csv(csv_data)
            
            logger.info(f"Retrieved {len(symbols_df)} available symbols")
            return symbols_df
            
        except Exception as e:
            logger.error(f"Failed to get available symbols: {e}")
            raise DataLoadingError(f"Failed to get available symbols: {e}")
    
    def get_company_overview(self, symbol: str) -> Dict[str, Any]:
        """Get company overview information.
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Dictionary with company information
        """
        try:
            params = {
                'function': 'OVERVIEW',
                'symbol': symbol,
                'apikey': self.api_key
            }
            
            data = self._make_api_request(params)
            
            if 'Symbol' not in data:
                raise DataLoadingError(f"No company overview data for {symbol}")
            
            return data
            
        except Exception as e:
            logger.error(f"Failed to get company overview for {symbol}: {e}")
            raise DataLoadingError(f"Failed to get company overview for {symbol}: {e}")
    
    def validate_api_key(self) -> bool:
        """Validate the Alpha Vantage API key.
        
        Returns:
            True if API key is valid
        """
        try:
            # Make a simple API call to test the key
            params = {
                'function': 'TIME_SERIES_INTRADAY',
                'symbol': 'AAPL',
                'interval': '1min',
                'apikey': self.api_key,
                'outputsize': 'compact'
            }
            
            response = requests.get(self.base_url, params=params, timeout=10)
            data = response.json()
            
            # Check for error messages that indicate invalid API key
            if 'Error Message' in data and 'Invalid API call' in data['Error Message']:
                return False
            elif 'Note' in data and 'Thank you for using Alpha Vantage' in data['Note']:
                return False  # This usually indicates invalid/demo key
            elif 'Time Series (1min)' in data or 'Note' in data:
                return True  # Valid key (even if rate limited)
            else:
                return False
                
        except Exception as e:
            logger.error(f"API key validation failed: {e}")
            return False