"""Core data models for the stock forecasting system."""

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional
import pandas as pd
import numpy as np
from src.utils.exceptions import ValidationError


@dataclass
class StockData:
    """Represents stock market data for a single time point."""
    symbol: str
    timestamp: pd.Timestamp
    open_price: float
    high_price: float
    low_price: float
    close_price: float
    volume: int
    adjusted_close: float
    
    def __post_init__(self):
        """Validate data after initialization."""
        self.validate()
    
    def validate(self) -> None:
        """Validate stock data integrity."""
        if not self.symbol or not isinstance(self.symbol, str):
            raise ValidationError("Symbol must be a non-empty string")
        
        if not isinstance(self.timestamp, pd.Timestamp):
            raise ValidationError("Timestamp must be a pandas Timestamp")
        
        prices = [self.open_price, self.high_price, self.low_price, 
                 self.close_price, self.adjusted_close]
        
        for price in prices:
            if not isinstance(price, (int, float)) or price <= 0:
                raise ValidationError("All prices must be positive numbers")
        
        if self.high_price < max(self.open_price, self.close_price):
            raise ValidationError("High price must be >= open and close prices")
        
        if self.low_price > min(self.open_price, self.close_price):
            raise ValidationError("Low price must be <= open and close prices")
        
        if not isinstance(self.volume, int) or self.volume < 0:
            raise ValidationError("Volume must be a non-negative integer")


@dataclass
class PredictionResult:
    """Represents a model prediction result."""
    symbol: str
    prediction_date: pd.Timestamp
    predicted_price: float
    confidence_interval: Tuple[float, float]
    model_name: str
    features_used: List[str]
    
    def __post_init__(self):
        """Validate prediction result after initialization."""
        self.validate()
    
    def validate(self) -> None:
        """Validate prediction result."""
        if not self.symbol or not isinstance(self.symbol, str):
            raise ValidationError("Symbol must be a non-empty string")
        
        if not isinstance(self.prediction_date, pd.Timestamp):
            raise ValidationError("Prediction date must be a pandas Timestamp")
        
        if not isinstance(self.predicted_price, (int, float)) or self.predicted_price <= 0:
            raise ValidationError("Predicted price must be a positive number")
        
        if (not isinstance(self.confidence_interval, tuple) or 
            len(self.confidence_interval) != 2 or
            self.confidence_interval[0] >= self.confidence_interval[1]):
            raise ValidationError("Confidence interval must be a tuple (lower, upper) with lower < upper")
        
        if not self.model_name or not isinstance(self.model_name, str):
            raise ValidationError("Model name must be a non-empty string")
        
        if not isinstance(self.features_used, list):
            raise ValidationError("Features used must be a list")


@dataclass
class ExplanationResult:
    """Represents explanation results from SHAP or LIME."""
    prediction_id: str
    method: str
    feature_importance: Dict[str, float]
    local_explanation: Dict[str, Any]
    global_explanation: Dict[str, Any]
    visualization_data: Dict[str, Any]
    
    def __post_init__(self):
        """Validate explanation result after initialization."""
        self.validate()
    
    def validate(self) -> None:
        """Validate explanation result."""
        if not self.prediction_id or not isinstance(self.prediction_id, str):
            raise ValidationError("Prediction ID must be a non-empty string")
        
        if self.method not in ['shap', 'lime']:
            raise ValidationError("Method must be either 'shap' or 'lime'")
        
        if not isinstance(self.feature_importance, dict):
            raise ValidationError("Feature importance must be a dictionary")
        
        for feature, importance in self.feature_importance.items():
            if not isinstance(feature, str) or not isinstance(importance, (int, float)):
                raise ValidationError("Feature importance must map strings to numbers")
        
        for attr in [self.local_explanation, self.global_explanation, self.visualization_data]:
            if not isinstance(attr, dict):
                raise ValidationError("Explanation attributes must be dictionaries")


@dataclass
class ModelMetrics:
    """Represents model performance metrics."""
    model_name: str
    rmse: float
    mae: float
    r2_score: float
    mape: float
    training_time: float
    prediction_time: float
    
    def __post_init__(self):
        """Validate metrics after initialization."""
        self.validate()
    
    def validate(self) -> None:
        """Validate model metrics."""
        if not self.model_name or not isinstance(self.model_name, str):
            raise ValidationError("Model name must be a non-empty string")
        
        metrics = [self.rmse, self.mae, self.mape, self.training_time, self.prediction_time]
        for metric in metrics:
            if not isinstance(metric, (int, float)) or metric < 0:
                raise ValidationError("All metrics must be non-negative numbers")
        
        if not isinstance(self.r2_score, (int, float)):
            raise ValidationError("R² score must be a number")


def validate_dataframe(df: pd.DataFrame, required_columns: List[str]) -> None:
    """Validate that a DataFrame has required columns and proper data types.
    
    Args:
        df: DataFrame to validate
        required_columns: List of required column names
        
    Raises:
        ValidationError: If validation fails
    """
    if not isinstance(df, pd.DataFrame):
        raise ValidationError("Input must be a pandas DataFrame")
    
    if df.empty:
        raise ValidationError("DataFrame cannot be empty")
    
    missing_columns = set(required_columns) - set(df.columns)
    if missing_columns:
        raise ValidationError(f"Missing required columns: {missing_columns}")
    
    # Check for null values in required columns
    null_columns = [col for col in required_columns if df[col].isnull().any()]
    if null_columns:
        raise ValidationError(f"Null values found in required columns: {null_columns}")


def validate_stock_dataframe(df: pd.DataFrame) -> None:
    """Validate a DataFrame containing stock data.
    
    Args:
        df: DataFrame with stock data
        
    Raises:
        ValidationError: If validation fails
    """
    required_columns = ['open', 'high', 'low', 'close', 'volume']
    validate_dataframe(df, required_columns)
    
    # Validate price relationships
    invalid_high = df['high'] < df[['open', 'close']].max(axis=1)
    if invalid_high.any():
        raise ValidationError("High prices must be >= open and close prices")
    
    invalid_low = df['low'] > df[['open', 'close']].min(axis=1)
    if invalid_low.any():
        raise ValidationError("Low prices must be <= open and close prices")
    
    # Validate positive values
    price_columns = ['open', 'high', 'low', 'close']
    for col in price_columns:
        if (df[col] <= 0).any():
            raise ValidationError(f"All {col} prices must be positive")
    
    if (df['volume'] < 0).any():
        raise ValidationError("Volume must be non-negative")