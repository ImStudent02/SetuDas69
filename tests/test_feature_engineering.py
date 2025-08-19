"""Tests for feature engineering functionality."""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from src.data.feature_engineering import FeatureEngineer
from src.utils.exceptions import ValidationError


class TestFeatureEngineer:
    """Test cases for FeatureEngineer class."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample stock data for testing."""
        dates = pd.date_range(start="2023-01-01", periods=100, freq='D')
        np.random.seed(42)  # For reproducible tests
        
        # Generate realistic stock data
        base_price = 100
        returns = np.random.normal(0.001, 0.02, len(dates))
        prices = [base_price]
        
        for ret in returns[1:]:
            prices.append(prices[-1] * (1 + ret))
        
        data = pd.DataFrame({
            'open': [p * np.random.uniform(0.98, 1.02) for p in prices],
            'high': [p * np.random.uniform(1.01, 1.05) for p in prices],
            'low': [p * np.random.uniform(0.95, 0.99) for p in prices],
            'close': prices,
            'volume': np.random.randint(1000000, 5000000, len(dates))
        }, index=dates)
        
        # Ensure price relationships are valid
        data['high'] = np.maximum(data['high'], data[['open', 'close']].max(axis=1))
        data['low'] = np.minimum(data['low'], data[['open', 'close']].min(axis=1))
        
        return data
    
    @pytest.fixture
    def feature_engineer(self):
        """Create FeatureEngineer instance."""
        return FeatureEngineer()
    
    def test_create_technical_indicators(self, feature_engineer, sample_data):
        """Test technical indicator creation."""
        result = feature_engineer.create_technical_indicators(sample_data)
        
        # Check that new columns were added
        assert len(result.columns) > len(sample_data.columns)
        
        # Check for specific indicators
        expected_indicators = ['sma_5', 'sma_10', 'sma_20', 'ema_5', 'rsi', 'macd', 'bb_upper', 'bb_lower']
        for indicator in expected_indicators:
            assert indicator in result.columns, f"Missing indicator: {indicator}"
        
        # Check that original data is preserved
        for col in sample_data.columns:
            pd.testing.assert_series_equal(result[col], sample_data[col])
    
    def test_create_technical_indicators_empty_data(self, feature_engineer):
        """Test technical indicators with empty data."""
        empty_data = pd.DataFrame()
        
        with pytest.raises(ValidationError, match="Input data cannot be empty"):
            feature_engineer.create_technical_indicators(empty_data)
    
    def test_create_technical_indicators_missing_columns(self, feature_engineer):
        """Test technical indicators with missing required columns."""
        incomplete_data = pd.DataFrame({
            'open': [100, 101, 102],
            'high': [105, 106, 107]
            # Missing low, close, volume
        })
        
        with pytest.raises(ValidationError, match="Missing required columns"):
            feature_engineer.create_technical_indicators(incomplete_data)
    
    def test_create_lag_features(self, feature_engineer, sample_data):
        """Test lag feature creation."""
        lags = [1, 2, 5]
        result = feature_engineer.create_lag_features(sample_data, lags)
        
        # Check that lag columns were created
        expected_lag_columns = ['close_lag_1', 'close_lag_2', 'close_lag_5', 
                               'volume_lag_1', 'volume_lag_2', 'volume_lag_5']
        
        for col in expected_lag_columns:
            assert col in result.columns, f"Missing lag column: {col}"
        
        # Verify lag values are correct
        assert result['close_lag_1'].iloc[1] == sample_data['close'].iloc[0]
        assert result['close_lag_2'].iloc[2] == sample_data['close'].iloc[0]
    
    def test_create_rolling_features(self, feature_engineer, sample_data):
        """Test rolling feature creation."""
        windows = [5, 10]
        result = feature_engineer.create_rolling_features(sample_data, windows)
        
        # Check that rolling columns were created
        expected_rolling_columns = ['close_rolling_mean_5', 'close_rolling_std_5',
                                   'close_rolling_min_5', 'close_rolling_max_5']
        
        for col in expected_rolling_columns:
            assert col in result.columns, f"Missing rolling column: {col}"
        
        # Verify rolling calculations
        expected_mean = sample_data['close'].iloc[:5].mean()
        actual_mean = result['close_rolling_mean_5'].iloc[4]
        assert abs(expected_mean - actual_mean) < 1e-10
    
    def test_moving_averages(self, feature_engineer, sample_data):
        """Test moving average calculations."""
        result = feature_engineer._add_moving_averages(sample_data)
        
        # Check SMA calculation
        if len(sample_data) >= 5:
            expected_sma_5 = sample_data['close'].rolling(window=5).mean()
            pd.testing.assert_series_equal(result['sma_5'], expected_sma_5)
        
        # Check EMA calculation
        if len(sample_data) >= 5:
            expected_ema_5 = sample_data['close'].ewm(span=5).mean()
            pd.testing.assert_series_equal(result['ema_5'], expected_ema_5)
    
    def test_rsi_calculation(self, feature_engineer, sample_data):
        """Test RSI calculation."""
        result = feature_engineer._add_rsi(sample_data)
        
        if len(sample_data) >= 15:  # Need at least period + 1 data points
            assert 'rsi' in result.columns
            
            # RSI should be between 0 and 100
            rsi_values = result['rsi'].dropna()
            assert (rsi_values >= 0).all()
            assert (rsi_values <= 100).all()
    
    def test_macd_calculation(self, feature_engineer, sample_data):
        """Test MACD calculation."""
        result = feature_engineer._add_macd(sample_data)
        
        if len(sample_data) >= 26:  # Need at least slow period data points
            expected_columns = ['macd', 'macd_signal', 'macd_histogram']
            for col in expected_columns:
                assert col in result.columns
            
            # MACD histogram should equal MACD - Signal
            macd_diff = result['macd'] - result['macd_signal']
            pd.testing.assert_series_equal(result['macd_histogram'], macd_diff, check_names=False)
    
    def test_bollinger_bands(self, feature_engineer, sample_data):
        """Test Bollinger Bands calculation."""
        result = feature_engineer._add_bollinger_bands(sample_data)
        
        if len(sample_data) >= 20:
            expected_columns = ['bb_upper', 'bb_lower', 'bb_middle', 'bb_width', 'bb_position']
            for col in expected_columns:
                assert col in result.columns
            
            # Upper band should be > lower band
            assert (result['bb_upper'] >= result['bb_lower']).all()
            
            # Width should be positive
            assert (result['bb_width'] >= 0).all()
    
    def test_volume_indicators(self, feature_engineer, sample_data):
        """Test volume indicator calculations."""
        result = feature_engineer._add_volume_indicators(sample_data)
        
        expected_columns = ['obv', 'vpt']
        for col in expected_columns:
            assert col in result.columns
        
        # Check volume SMA columns
        if len(sample_data) >= 10:
            assert 'volume_sma_10' in result.columns
    
    def test_price_indicators(self, feature_engineer, sample_data):
        """Test price indicator calculations."""
        result = feature_engineer._add_price_indicators(sample_data)
        
        expected_columns = ['returns', 'log_returns', 'tr', 'price_position', 'gap', 'gap_percent']
        for col in expected_columns:
            assert col in result.columns
        
        # Returns should be calculated correctly
        expected_returns = sample_data['close'].pct_change()
        pd.testing.assert_series_equal(result['returns'], expected_returns)
        
        # Price position should be between 0 and 1
        price_pos = result['price_position'].dropna()
        assert (price_pos >= 0).all()
        assert (price_pos <= 1).all()
    
    def test_create_all_features(self, feature_engineer, sample_data):
        """Test creation of all features together."""
        result = feature_engineer.create_all_features(sample_data)
        
        # Should have significantly more columns
        assert len(result.columns) > len(sample_data.columns) * 3
        
        # Should have fewer rows due to NaN removal
        assert len(result) < len(sample_data)
        
        # Should not have any NaN values
        assert not result.isnull().any().any()
    
    def test_get_feature_names(self, feature_engineer, sample_data):
        """Test getting feature names."""
        feature_names = feature_engineer.get_feature_names(sample_data)
        
        # Should return a list of strings
        assert isinstance(feature_names, list)
        assert all(isinstance(name, str) for name in feature_names)
        
        # Should not include original column names
        original_columns = set(sample_data.columns)
        feature_columns = set(feature_names)
        assert not feature_columns.intersection(original_columns)
    
    def test_small_dataset_handling(self, feature_engineer):
        """Test handling of small datasets."""
        # Create very small dataset
        small_data = pd.DataFrame({
            'open': [100, 101],
            'high': [105, 106],
            'low': [95, 96],
            'close': [102, 103],
            'volume': [1000, 1100]
        })
        
        # Should not crash, but may have limited features
        result = feature_engineer.create_technical_indicators(small_data)
        assert len(result) == len(small_data)
        assert len(result.columns) >= len(small_data.columns)