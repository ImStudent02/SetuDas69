"""Tests for data models and validation."""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime
from src.data.models import (
    StockData, PredictionResult, ExplanationResult, ModelMetrics,
    validate_dataframe, validate_stock_dataframe
)
from src.utils.exceptions import ValidationError


class TestStockData:
    """Test cases for StockData model."""
    
    def test_valid_stock_data(self):
        """Test creation of valid stock data."""
        data = StockData(
            symbol="AAPL",
            timestamp=pd.Timestamp("2023-01-01"),
            open_price=150.0,
            high_price=155.0,
            low_price=148.0,
            close_price=152.0,
            volume=1000000,
            adjusted_close=152.0
        )
        assert data.symbol == "AAPL"
        assert data.predicted_price == 152.0
    
    def test_invalid_symbol(self):
        """Test validation with invalid symbol."""
        with pytest.raises(ValidationError, match="Symbol must be a non-empty string"):
            StockData(
                symbol="",
                timestamp=pd.Timestamp("2023-01-01"),
                open_price=150.0,
                high_price=155.0,
                low_price=148.0,
                close_price=152.0,
                volume=1000000,
                adjusted_close=152.0
            )
    
    def test_invalid_price_relationships(self):
        """Test validation with invalid price relationships."""
        with pytest.raises(ValidationError, match="High price must be"):
            StockData(
                symbol="AAPL",
                timestamp=pd.Timestamp("2023-01-01"),
                open_price=150.0,
                high_price=145.0,  # High < open
                low_price=148.0,
                close_price=152.0,
                volume=1000000,
                adjusted_close=152.0
            )
    
    def test_negative_volume(self):
        """Test validation with negative volume."""
        with pytest.raises(ValidationError, match="Volume must be a non-negative integer"):
            StockData(
                symbol="AAPL",
                timestamp=pd.Timestamp("2023-01-01"),
                open_price=150.0,
                high_price=155.0,
                low_price=148.0,
                close_price=152.0,
                volume=-1000,
                adjusted_close=152.0
            )


class TestPredictionResult:
    """Test cases for PredictionResult model."""
    
    def test_valid_prediction_result(self):
        """Test creation of valid prediction result."""
        result = PredictionResult(
            symbol="AAPL",
            prediction_date=pd.Timestamp("2023-01-02"),
            predicted_price=155.0,
            confidence_interval=(150.0, 160.0),
            model_name="XGBoost",
            features_used=["open", "high", "low", "volume"]
        )
        assert result.symbol == "AAPL"
        assert result.predicted_price == 155.0
    
    def test_invalid_confidence_interval(self):
        """Test validation with invalid confidence interval."""
        with pytest.raises(ValidationError, match="Confidence interval must be"):
            PredictionResult(
                symbol="AAPL",
                prediction_date=pd.Timestamp("2023-01-02"),
                predicted_price=155.0,
                confidence_interval=(160.0, 150.0),  # Lower > upper
                model_name="XGBoost",
                features_used=["open", "high", "low", "volume"]
            )


class TestExplanationResult:
    """Test cases for ExplanationResult model."""
    
    def test_valid_explanation_result(self):
        """Test creation of valid explanation result."""
        result = ExplanationResult(
            prediction_id="pred_001",
            method="shap",
            feature_importance={"open": 0.5, "volume": 0.3},
            local_explanation={"instance": 0},
            global_explanation={"summary": "test"},
            visualization_data={"plot": "data"}
        )
        assert result.method == "shap"
        assert result.feature_importance["open"] == 0.5
    
    def test_invalid_method(self):
        """Test validation with invalid method."""
        with pytest.raises(ValidationError, match="Method must be either"):
            ExplanationResult(
                prediction_id="pred_001",
                method="invalid",
                feature_importance={"open": 0.5},
                local_explanation={},
                global_explanation={},
                visualization_data={}
            )


class TestModelMetrics:
    """Test cases for ModelMetrics model."""
    
    def test_valid_model_metrics(self):
        """Test creation of valid model metrics."""
        metrics = ModelMetrics(
            model_name="XGBoost",
            rmse=2.5,
            mae=1.8,
            r2_score=0.85,
            mape=3.2,
            training_time=45.0,
            prediction_time=0.1
        )
        assert metrics.model_name == "XGBoost"
        assert metrics.r2_score == 0.85
    
    def test_negative_metrics(self):
        """Test validation with negative metrics."""
        with pytest.raises(ValidationError, match="All metrics must be non-negative"):
            ModelMetrics(
                model_name="XGBoost",
                rmse=-2.5,  # Negative RMSE
                mae=1.8,
                r2_score=0.85,
                mape=3.2,
                training_time=45.0,
                prediction_time=0.1
            )


class TestDataFrameValidation:
    """Test cases for DataFrame validation functions."""
    
    def test_validate_dataframe_success(self):
        """Test successful DataFrame validation."""
        df = pd.DataFrame({
            'open': [100, 101, 102],
            'high': [105, 106, 107],
            'low': [98, 99, 100],
            'close': [103, 104, 105],
            'volume': [1000, 1100, 1200]
        })
        
        # Should not raise any exception
        validate_dataframe(df, ['open', 'high', 'low', 'close'])
    
    def test_validate_dataframe_missing_columns(self):
        """Test DataFrame validation with missing columns."""
        df = pd.DataFrame({
            'open': [100, 101, 102],
            'high': [105, 106, 107]
        })
        
        with pytest.raises(ValidationError, match="Missing required columns"):
            validate_dataframe(df, ['open', 'high', 'low', 'close'])
    
    def test_validate_stock_dataframe_success(self):
        """Test successful stock DataFrame validation."""
        df = pd.DataFrame({
            'open': [100.0, 101.0, 102.0],
            'high': [105.0, 106.0, 107.0],
            'low': [98.0, 99.0, 100.0],
            'close': [103.0, 104.0, 105.0],
            'volume': [1000, 1100, 1200]
        })
        
        # Should not raise any exception
        validate_stock_dataframe(df)
    
    def test_validate_stock_dataframe_invalid_prices(self):
        """Test stock DataFrame validation with invalid price relationships."""
        df = pd.DataFrame({
            'open': [100.0, 101.0, 102.0],
            'high': [95.0, 96.0, 97.0],  # High < open
            'low': [98.0, 99.0, 100.0],
            'close': [103.0, 104.0, 105.0],
            'volume': [1000, 1100, 1200]
        })
        
        with pytest.raises(ValidationError, match="High prices must be"):
            validate_stock_dataframe(df)