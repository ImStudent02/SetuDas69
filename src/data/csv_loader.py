"""CSV data loader for local stock data files."""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any
from src.data.loaders import BaseStockDataLoader
from src.utils.exceptions import DataLoadingError
from src.utils.logging import get_logger

logger = get_logger(__name__)


class CSVDataLoader(BaseStockDataLoader):
    """Load stock data from local CSV files."""
    
    def __init__(self, data_directory: str = "Dataset/Stocks", config: Optional[Dict[str, Any]] = None):
        """Initialize CSV data loader.
        
        Args:
            data_directory: Directory containing CSV stock files
            config: Configuration dictionary
        """
        super().__init__(config)
        self.data_directory = Path(data_directory)
        
        if not self.data_directory.exists():
            raise DataLoadingError(f"Data directory {data_directory} does not exist")
    
    def load_data(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        """Load stock data from CSV file.
        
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
            # Find the CSV file for the symbol
            csv_file = self._find_csv_file(symbol)
            
            logger.info(f"Loading data for {symbol} from {csv_file}")
            
            # Load the CSV file
            data = pd.read_csv(csv_file)
            
            # Process the data
            data = self._process_csv_data(data)
            
            # Filter by date range
            data = self._filter_by_date_range(data, start_date, end_date)
            
            # Clean and standardize
            data = self._clean_data(data)
            data = self._standardize_columns(data)
            
            logger.info(f"Successfully loaded {len(data)} records for {symbol}")
            return data
            
        except Exception as e:
            if isinstance(e, DataLoadingError):
                raise
            raise DataLoadingError(f"Failed to load data for {symbol}: {e}")
    
    def _find_csv_file(self, symbol: str) -> Path:
        """Find the CSV file for a given symbol.
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Path to the CSV file
            
        Raises:
            DataLoadingError: If file not found
        """
        # Try different filename formats
        possible_names = [
            f"{symbol.lower()}.us.txt",
            f"{symbol.upper()}.us.txt",
            f"{symbol.lower()}.csv",
            f"{symbol.upper()}.csv"
        ]
        
        for filename in possible_names:
            file_path = self.data_directory / filename
            if file_path.exists():
                return file_path
        
        raise DataLoadingError(f"No data file found for symbol {symbol}")
    
    def _process_csv_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Process raw CSV data.
        
        Args:
            data: Raw data from CSV
            
        Returns:
            Processed DataFrame
        """
        # Set date as index
        if 'Date' in data.columns:
            data['Date'] = pd.to_datetime(data['Date'])
            data.set_index('Date', inplace=True)
        
        # Remove OpenInt column if it exists (not needed)
        if 'OpenInt' in data.columns:
            data = data.drop('OpenInt', axis=1)
        
        # Ensure numeric types
        numeric_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
        for col in numeric_columns:
            if col in data.columns:
                data[col] = pd.to_numeric(data[col], errors='coerce')
        
        # Remove any null entries
        data = data.dropna()
        
        return data
    
    def _filter_by_date_range(self, data: pd.DataFrame, start_date: str, end_date: str) -> pd.DataFrame:
        """Filter data by date range.
        
        Args:
            data: DataFrame with date index
            start_date: Start date string
            end_date: End date string
            
        Returns:
            Filtered DataFrame
        """
        try:
            start = pd.to_datetime(start_date)
            end = pd.to_datetime(end_date)
            
            # Filter data within date range
            mask = (data.index >= start) & (data.index <= end)
            filtered_data = data.loc[mask]
            
            if filtered_data.empty:
                # If no data in range, get the last available data
                logger.warning(f"No data in specified range {start_date} to {end_date}, using available data")
                # Get the most recent data available
                if len(data) > 500:
                    filtered_data = data.tail(500)  # Last 500 records
                else:
                    filtered_data = data
            
            return filtered_data
            
        except Exception as e:
            logger.warning(f"Date filtering failed: {e}, returning all data")
            return data
    
    def list_available_symbols(self) -> list:
        """List all available stock symbols in the dataset.
        
        Returns:
            List of available symbols
        """
        symbols = []
        
        for file_path in self.data_directory.glob("*.txt"):
            # Extract symbol from filename (e.g., "aapl.us.txt" -> "AAPL")
            symbol = file_path.stem.split('.')[0].upper()
            symbols.append(symbol)
        
        return sorted(symbols)
    
    def get_data_info(self, symbol: str) -> Dict[str, Any]:
        """Get information about available data for a symbol.
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Dictionary with data information
        """
        try:
            csv_file = self._find_csv_file(symbol)
            data = pd.read_csv(csv_file)
            
            if 'Date' in data.columns:
                data['Date'] = pd.to_datetime(data['Date'])
                start_date = data['Date'].min()
                end_date = data['Date'].max()
            else:
                start_date = None
                end_date = None
            
            return {
                'symbol': symbol.upper(),
                'file_path': str(csv_file),
                'total_records': len(data),
                'start_date': start_date.strftime('%Y-%m-%d') if start_date else None,
                'end_date': end_date.strftime('%Y-%m-%d') if end_date else None,
                'columns': list(data.columns)
            }
            
        except Exception as e:
            return {
                'symbol': symbol.upper(),
                'error': str(e)
            }