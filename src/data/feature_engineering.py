"""Feature engineering utilities for stock data."""

import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional
from src.utils.exceptions import ValidationError
from src.utils.logging import get_logger

logger = get_logger(__name__)


class FeatureEngineer:
    """Feature engineering for stock market data."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize feature engineer with configuration.
        
        Args:
            config: Configuration dictionary for feature engineering
        """
        self.config = config or {}
        self.default_windows = [5, 10, 20, 50]
        self.default_lags = [1, 2, 3, 5, 10]
    
    def create_technical_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Create technical indicators for stock data.
        
        Args:
            data: DataFrame with OHLCV data
            
        Returns:
            DataFrame with additional technical indicator columns
            
        Raises:
            ValidationError: If input data is invalid
        """
        logger.info("Creating technical indicators")
        
        if data.empty:
            raise ValidationError("Input data cannot be empty")
        
        required_columns = ['open', 'high', 'low', 'close', 'volume']
        missing_columns = set(required_columns) - set(data.columns)
        if missing_columns:
            raise ValidationError(f"Missing required columns: {missing_columns}")
        
        result = data.copy()
        
        # Moving averages
        result = self._add_moving_averages(result)
        
        # RSI (Relative Strength Index)
        result = self._add_rsi(result)
        
        # MACD (Moving Average Convergence Divergence)
        result = self._add_macd(result)
        
        # Bollinger Bands
        result = self._add_bollinger_bands(result)
        
        # Volume indicators
        result = self._add_volume_indicators(result)
        
        # Price-based indicators
        result = self._add_price_indicators(result)
        
        logger.info(f"Created {len(result.columns) - len(data.columns)} technical indicators")
        return result
    
    def create_lag_features(self, data: pd.DataFrame, lags: Optional[List[int]] = None) -> pd.DataFrame:
        """Create lagged features for time series data.
        
        Args:
            data: DataFrame with time series data
            lags: List of lag periods to create
            
        Returns:
            DataFrame with lagged features
        """
        logger.info("Creating lag features")
        
        if lags is None:
            lags = self.default_lags
        
        result = data.copy()
        
        # Create lagged features for key columns
        lag_columns = ['close', 'volume', 'high', 'low']
        
        for col in lag_columns:
            if col in data.columns:
                for lag in lags:
                    result[f'{col}_lag_{lag}'] = data[col].shift(lag)
        
        logger.info(f"Created lag features for {len(lag_columns)} columns with {len(lags)} lags")
        return result
    
    def create_rolling_features(self, data: pd.DataFrame, windows: Optional[List[int]] = None) -> pd.DataFrame:
        """Create rolling window statistics.
        
        Args:
            data: DataFrame with time series data
            windows: List of window sizes for rolling calculations
            
        Returns:
            DataFrame with rolling features
        """
        logger.info("Creating rolling features")
        
        if windows is None:
            windows = self.default_windows
        
        result = data.copy()
        
        # Rolling statistics for key columns
        rolling_columns = ['close', 'volume', 'high', 'low']
        
        for col in rolling_columns:
            if col in data.columns:
                for window in windows:
                    # Rolling mean
                    result[f'{col}_rolling_mean_{window}'] = data[col].rolling(window=window).mean()
                    
                    # Rolling standard deviation
                    result[f'{col}_rolling_std_{window}'] = data[col].rolling(window=window).std()
                    
                    # Rolling min/max
                    result[f'{col}_rolling_min_{window}'] = data[col].rolling(window=window).min()
                    result[f'{col}_rolling_max_{window}'] = data[col].rolling(window=window).max()
        
        logger.info(f"Created rolling features for {len(rolling_columns)} columns with {len(windows)} windows")
        return result
    
    def _add_moving_averages(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add moving average indicators."""
        windows = [5, 10, 20, 50, 200]
        
        for window in windows:
            if len(data) >= window:
                # Simple Moving Average
                data[f'sma_{window}'] = data['close'].rolling(window=window).mean()
                
                # Exponential Moving Average
                data[f'ema_{window}'] = data['close'].ewm(span=window).mean()
        
        return data
    
    def _add_rsi(self, data: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        """Add Relative Strength Index."""
        if len(data) < period + 1:
            return data
        
        delta = data['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        
        rs = gain / loss
        data['rsi'] = 100 - (100 / (1 + rs))
        
        return data
    
    def _add_macd(self, data: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
        """Add MACD indicators."""
        if len(data) < slow:
            return data
        
        ema_fast = data['close'].ewm(span=fast).mean()
        ema_slow = data['close'].ewm(span=slow).mean()
        
        data['macd'] = ema_fast - ema_slow
        data['macd_signal'] = data['macd'].ewm(span=signal).mean()
        data['macd_histogram'] = data['macd'] - data['macd_signal']
        
        return data
    
    def _add_bollinger_bands(self, data: pd.DataFrame, window: int = 20, num_std: float = 2) -> pd.DataFrame:
        """Add Bollinger Bands."""
        if len(data) < window:
            return data
        
        rolling_mean = data['close'].rolling(window=window).mean()
        rolling_std = data['close'].rolling(window=window).std()
        
        data['bb_upper'] = rolling_mean + (rolling_std * num_std)
        data['bb_lower'] = rolling_mean - (rolling_std * num_std)
        data['bb_middle'] = rolling_mean
        data['bb_width'] = data['bb_upper'] - data['bb_lower']
        data['bb_position'] = (data['close'] - data['bb_lower']) / data['bb_width']
        
        return data
    
    def _add_volume_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add volume-based indicators."""
        # Volume moving averages
        windows = [10, 20, 50]
        for window in windows:
            if len(data) >= window:
                data[f'volume_sma_{window}'] = data['volume'].rolling(window=window).mean()
        
        # Volume ratio (current volume / average volume)
        if len(data) >= 20:
            data['volume_ratio'] = data['volume'] / data['volume'].rolling(window=20).mean()
        
        # On-Balance Volume (OBV)
        data['obv'] = (np.sign(data['close'].diff()) * data['volume']).fillna(0).cumsum()
        
        # Volume Price Trend (VPT)
        data['vpt'] = (data['volume'] * (data['close'].diff() / data['close'].shift(1))).fillna(0).cumsum()
        
        return data
    
    def _add_price_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add price-based indicators."""
        # Daily returns
        data['returns'] = data['close'].pct_change()
        
        # Log returns
        data['log_returns'] = np.log(data['close'] / data['close'].shift(1))
        
        # True Range
        data['tr'] = np.maximum(
            data['high'] - data['low'],
            np.maximum(
                abs(data['high'] - data['close'].shift(1)),
                abs(data['low'] - data['close'].shift(1))
            )
        )
        
        # Average True Range (ATR)
        if len(data) >= 14:
            data['atr'] = data['tr'].rolling(window=14).mean()
        
        # Price position within daily range
        data['price_position'] = (data['close'] - data['low']) / (data['high'] - data['low'])
        data['price_position'] = data['price_position'].fillna(0.5)  # Fill NaN with neutral position
        
        # Gap indicators
        data['gap'] = data['open'] - data['close'].shift(1)
        data['gap_percent'] = data['gap'] / data['close'].shift(1)
        
        # Intraday range
        data['intraday_range'] = (data['high'] - data['low']) / data['open']
        
        return data
    
    def create_all_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Create all available features.
        
        Args:
            data: DataFrame with OHLCV data
            
        Returns:
            DataFrame with all engineered features
        """
        logger.info("Creating all features")
        
        # Start with technical indicators
        result = self.create_technical_indicators(data)
        
        # Add lag features
        result = self.create_lag_features(result)
        
        # Add rolling features
        result = self.create_rolling_features(result)
        
        # Remove rows with NaN values (due to rolling windows and lags)
        initial_rows = len(result)
        result = result.dropna()
        final_rows = len(result)
        
        logger.info(f"Feature engineering complete: {len(result.columns)} features, "
                   f"{initial_rows - final_rows} rows removed due to NaN values")
        
        return result
    
    def get_feature_names(self, data: pd.DataFrame) -> List[str]:
        """Get list of engineered feature names.
        
        Args:
            data: DataFrame with original data
            
        Returns:
            List of feature names that would be created
        """
        # Create features on a small sample to get column names
        sample_data = data.head(100) if len(data) > 100 else data
        featured_data = self.create_all_features(sample_data)
        
        # Return only the new feature columns
        original_columns = set(data.columns)
        new_columns = [col for col in featured_data.columns if col not in original_columns]
        
        return sorted(new_columns)