"""Tests for data loader base classes."""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from src.data.loaders import DataLoader, BaseStockDataLoader
from src.utils.exceptions import DataLoadingError, ValidationError


class MockDataLoader(BaseStockDataLoader):
    """Mock data loader for testing."""
    
    def __init__(self, mock_data=None, should_fail=False):
        super().__init__()
        self.mock_data = mock_data
        self.should_fail = should_fail
    
    def load_data(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        """Mock data loading."""
        if self.should_fail:
            raise Exception("Mock loading failure")
        
        if self.mock_data is not None:
            return self.mock_data.copy()
        
        # Generate mock data
        dates = pd.date_range(start=start_date, end=end_date, freq='D')
        data = pd.DataFrame({
            'open': np.random.uniform(100, 200, len(dates)),
            'high': np.random.uniform(150, 250, len(dates)),
            'low': np.random.uniform(50, 150, len(dates)),
            'close': np.random.uniform(100, 200, len(dates)),
            'volume': np.random.randint(1000, 10000, len(dates))
        }, index=dates)
        
        # Ensure price relationships are valid
        data['high'] = np.maximum(data['high'], data[['open', 'close']].max(axis=1))
        data['low'] = np.minimum(data['low'], data[['open', 'close']].min(axis=1))
        
        return data


class TestDataLoader:
    """Test cases for DataLoader base class."""
    
    def test_validate_symbol_success(self):
        """Test successful symbol validation."""
        loader = MockDataLoader()
        # Should not raise exception
        loader._validate_symbol("AAPL")
    
    def test_validate_symbol_empty(self):
        """Test symbol validation with empty string."""
        loader = MockDataLoader()
        with pytest.raises(DataLoadingError, match="Symbol must be a non-empty string"):
            loader._validate_symbol("")
    
    def test_validate_symbol_invalid_format(self):
        """Test symbol validation with invalid format."""
        loader = MockDataLoader()
        with pytest.raises(DataLoadingError, match="Symbol must contain only letters"):
            loader._validate_symbol("AAPL123")
    
    def test_validate_date_range_success(self):
        """Test successful date range validation."""
        loader = MockDataLoader()
        start_date = "2023-01-01"
        end_date = "2023-12-31"
        # Should not raise exception
        loader._validate_date_range(start_date, end_date)
    
    def test_validate_date_range_invalid_order(self):
        """Test date range validation with invalid order."""
        loader = MockDataLoader()
        with pytest.raises(DataLoadingError, match="Start date must be before end date"):
            loader._validate_date_range("2023-12-31", "2023-01-01")
    
    def test_validate_date_range_invalid_format(self):
        """Test date range validation with invalid format."""
        loader = MockDataLoader()
        with pytest.raises(DataLoadingError, match="Invalid date format"):
            loader._validate_date_range("2023/01/01", "2023/12/31")
    
    def test_cache_functionality(self):
        """Test data caching functionality."""
        loader = MockDataLoader()
        
        # First load should call load_data
        data1 = loader.load_data_with_validation("AAPL", "2023-01-01", "2023-01-31")
        
        # Second load should use cache
        data2 = loader.load_data_with_validation("AAPL", "2023-01-01", "2023-01-31")
        
        # Data should be identical
        pd.testing.assert_frame_equal(data1, data2)


class TestBaseStockDataLoader:
    """Test cases for BaseStockDataLoader."""
    
    def test_load_data_with_validation_success(self):
        """Test successful data loading and validation."""
        loader = MockDataLoader()
        data = loader.load_data_with_validation("AAPL", "2023-01-01", "2023-01-31")
        
        assert isinstance(data, pd.DataFrame)
        assert len(data) >= 30  # Should have at least 30 records
        assert all(col in data.columns for col in ['open', 'high', 'low', 'close', 'volume'])
    
    def test_load_data_with_validation_failure(self):
        """Test data loading failure."""
        loader = MockDataLoader(should_fail=True)
        
        with pytest.raises(DataLoadingError, match="Failed to load data"):
            loader.load_data_with_validation("AAPL", "2023-01-01", "2023-01-31")
    
    def test_validate_data_insufficient_records(self):
        """Test validation with insufficient data records."""
        # Create data with less than 30 records
        dates = pd.date_range(start="2023-01-01", periods=10, freq='D')
        data = pd.DataFrame({
            'open': [100] * 10,
            'high': [110] * 10,
            'low': [90] * 10,
            'close': [105] * 10,
            'volume': [1000] * 10
        }, index=dates)
        
        loader = MockDataLoader(mock_data=data)
        
        with pytest.raises(DataLoadingError, match="Failed to load data"):
            loader.load_data_with_validation("AAPL", "2023-01-01", "2023-01-10")
    
    def test_standardize_columns(self):
        """Test column name standardization."""
        # Create data with non-standard column names
        data = pd.DataFrame({
            'Open': [100, 101, 102],
            'High': [110, 111, 112],
            'Low': [90, 91, 92],
            'Close': [105, 106, 107],
            'Volume': [1000, 1100, 1200],
            'Adj Close': [105, 106, 107]
        })
        
        loader = MockDataLoader()
        standardized = loader._standardize_columns(data)
        
        expected_columns = ['open', 'high', 'low', 'close', 'volume', 'adjusted_close']
        assert all(col in standardized.columns for col in expected_columns)
    
    def test_clean_data(self):
        """Test data cleaning functionality."""
        # Create data with duplicates and NaN values
        dates = pd.date_range(start="2023-01-01", periods=5, freq='D')
        data = pd.DataFrame({
            'open': [100, 101, np.nan, 103, 104],
            'high': [110, 111, 112, 113, 114],
            'low': [90, 91, 92, 93, 94],
            'close': [105, 106, 107, 108, 109],
            'volume': [1000, 1100, 1200, 1300, 1400]
        }, index=dates)
        
        # Add duplicate index
        data = pd.concat([data, data.iloc[[0]]])
        
        loader = MockDataLoader()
        cleaned = loader._clean_data(data)
        
        # Should have no duplicates and no NaN values
        assert not cleaned.index.duplicated().any()
        assert not cleaned.isnull().any().any()
        assert len(cleaned) == 5  # Original length without duplicates