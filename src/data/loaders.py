"""Data loading interfaces and implementations."""

from abc import ABC, abstractmethod
from typing import Optional, Dict, Any
import pandas as pd
from datetime import datetime
from src.data.models import validate_stock_dataframe
from src.utils.exceptions import DataLoadingError, ValidationError
from src.utils.logging import get_logger

logger = get_logger(__name__)


class DataLoader(ABC):
    """Abstract base class for data source connectors."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize data loader with configuration.
        
        Args:
            config: Configuration dictionary for the data loader
        """
        self.config = config or {}
        self._cache = {}
    
    @abstractmethod
    def load_data(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        """Load stock data for a given symbol and date range.
        
        Args:
            symbol: Stock symbol (e.g., 'AAPL')
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
            
        Returns:
            DataFrame with stock data
            
        Raises:
            DataLoadingError: If data loading fails
        """
        pass
    
    @abstractmethod
    def validate_data(self, data: pd.DataFrame) -> bool:
        """Validate loaded data integrity.
        
        Args:
            data: DataFrame to validate
            
        Returns:
            True if data is valid
            
        Raises:
            ValidationError: If data validation fails
        """
        pass
    
    def _validate_date_range(self, start_date: str, end_date: str) -> None:
        """Validate date range parameters.
        
        Args:
            start_date: Start date string
            end_date: End date string
            
        Raises:
            DataLoadingError: If date range is invalid
        """
        try:
            start = datetime.strptime(start_date, '%Y-%m-%d')
            end = datetime.strptime(end_date, '%Y-%m-%d')
            
            if start >= end:
                raise DataLoadingError("Start date must be before end date")
                
            if start > datetime.now():
                raise DataLoadingError("Start date cannot be in the future")
                
        except ValueError as e:
            raise DataLoadingError(f"Invalid date format: {e}")
    
    def _validate_symbol(self, symbol: str) -> None:
        """Validate stock symbol format.
        
        Args:
            symbol: Stock symbol to validate
            
        Raises:
            DataLoadingError: If symbol is invalid
        """
        if not symbol or not isinstance(symbol, str):
            raise DataLoadingError("Symbol must be a non-empty string")
        
        if not symbol.isalpha() or len(symbol) > 10:
            raise DataLoadingError("Symbol must contain only letters and be <= 10 characters")
    
    def _cache_key(self, symbol: str, start_date: str, end_date: str) -> str:
        """Generate cache key for data.
        
        Args:
            symbol: Stock symbol
            start_date: Start date
            end_date: End date
            
        Returns:
            Cache key string
        """
        return f"{symbol}_{start_date}_{end_date}"
    
    def _get_cached_data(self, symbol: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        """Get cached data if available.
        
        Args:
            symbol: Stock symbol
            start_date: Start date
            end_date: End date
            
        Returns:
            Cached DataFrame or None
        """
        cache_key = self._cache_key(symbol, start_date, end_date)
        return self._cache.get(cache_key)
    
    def _cache_data(self, symbol: str, start_date: str, end_date: str, data: pd.DataFrame) -> None:
        """Cache loaded data.
        
        Args:
            symbol: Stock symbol
            start_date: Start date
            end_date: End date
            data: DataFrame to cache
        """
        cache_key = self._cache_key(symbol, start_date, end_date)
        self._cache[cache_key] = data.copy()
    
    def load_data_with_validation(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        """Load and validate stock data.
        
        Args:
            symbol: Stock symbol
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
            
        Returns:
            Validated DataFrame with stock data
            
        Raises:
            DataLoadingError: If loading fails
            ValidationError: If validation fails
        """
        logger.info(f"Loading data for {symbol} from {start_date} to {end_date}")
        
        # Validate inputs
        self._validate_symbol(symbol)
        self._validate_date_range(start_date, end_date)
        
        # Check cache first
        cached_data = self._get_cached_data(symbol, start_date, end_date)
        if cached_data is not None:
            logger.info(f"Using cached data for {symbol}")
            return cached_data
        
        # Load data
        try:
            data = self.load_data(symbol, start_date, end_date)
            
            # Validate data
            if self.validate_data(data):
                # Cache valid data
                self._cache_data(symbol, start_date, end_date, data)
                logger.info(f"Successfully loaded {len(data)} records for {symbol}")
                return data
            else:
                raise ValidationError("Data validation failed")
                
        except Exception as e:
            logger.error(f"Failed to load data for {symbol}: {e}")
            raise DataLoadingError(f"Failed to load data for {symbol}: {e}")


class BaseStockDataLoader(DataLoader):
    """Base implementation for stock data loaders with common validation."""
    
    def validate_data(self, data: pd.DataFrame) -> bool:
        """Validate stock data using standard checks.
        
        Args:
            data: DataFrame to validate
            
        Returns:
            True if data is valid
            
        Raises:
            ValidationError: If validation fails
        """
        try:
            # Use the standard stock data validation
            validate_stock_dataframe(data)
            
            # Additional checks for minimum data requirements
            if len(data) < 30:
                raise ValidationError("Insufficient data: minimum 30 records required")
            
            # Check for reasonable date range
            if hasattr(data.index, 'to_pydatetime'):
                dates = data.index.to_pydatetime()
                date_range = (max(dates) - min(dates)).days
                if date_range < 1:
                    raise ValidationError("Data must span at least 1 day")
            
            return True
            
        except ValidationError:
            raise
        except Exception as e:
            raise ValidationError(f"Data validation failed: {e}")
    
    def _standardize_columns(self, data: pd.DataFrame) -> pd.DataFrame:
        """Standardize column names to expected format.
        
        Args:
            data: DataFrame with potentially different column names
            
        Returns:
            DataFrame with standardized column names
        """
        # Common column name mappings
        column_mapping = {
            'Open': 'open',
            'High': 'high',
            'Low': 'low',
            'Close': 'close',
            'Volume': 'volume',
            'Adj Close': 'adjusted_close',
            'Adjusted Close': 'adjusted_close'
        }
        
        # Apply mapping
        data = data.rename(columns=column_mapping)
        
        # Ensure required columns exist
        required_columns = ['open', 'high', 'low', 'close', 'volume']
        missing_columns = set(required_columns) - set(data.columns)
        
        if missing_columns:
            raise DataLoadingError(f"Missing required columns after standardization: {missing_columns}")
        
        # Add adjusted_close if missing (use close as fallback)
        if 'adjusted_close' not in data.columns:
            data['adjusted_close'] = data['close']
        
        return data
    
    def _clean_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Clean and preprocess loaded data.
        
        Args:
            data: Raw DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        # Remove any duplicate dates
        if data.index.duplicated().any():
            logger.warning("Removing duplicate dates from data")
            data = data[~data.index.duplicated(keep='first')]
        
        # Sort by date
        data = data.sort_index()
        
        # Remove any rows with all NaN values
        data = data.dropna(how='all')
        
        # Forward fill missing values (common in stock data)
        data = data.fillna(method='ffill')
        
        # Remove any remaining NaN values
        data = data.dropna()
        
        return data