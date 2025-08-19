"""Tests for base model trainer functionality."""

import pytest
import pandas as pd
import numpy as np
import tempfile
import os
from unittest.mock import Mock, patch
from src.models.base import ModelTrainer
from src.utils.exceptions import ModelTrainingError, ValidationError


class MockModelTrainer(ModelTrainer):
    """Mock model trainer for testing."""
    
    def __init__(self, config=None, should_fail_training=False, should_fail_prediction=False):
        super().__init__(config)
        self.should_fail_training = should_fail_training
        self.should_fail_prediction = should_fail_prediction
        self.mock_model = Mock()
    
    def train(self, X_train: pd.DataFrame, y_train: pd.Series):
        """Mock training implementation."""
        if self.should_fail_training:
            raise Exception("Mock training failure")
        
        self.model = self.mock_model
        return self.model
    
    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        """Mock prediction implementation."""
        if self.should_fail_prediction:
            raise Exception("Mock prediction failure")
        
        # Return mock predictions
        return np.random.random(len(X_test))
    
    def get_feature_importance(self) -> dict:
        """Mock feature importance implementation."""
        if not self.is_trained:
            raise ModelTrainingError("Model not trained")
        
        if self.feature_names:
            return {name: np.random.random() for name in self.feature_names}
        return {}


class TestModelTrainer:
    """Test cases for ModelTrainer base class."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample training data."""
        np.random.seed(42)
        X = pd.DataFrame({
            'feature1': np.random.random(100),
            'feature2': np.random.random(100),
            'feature3': np.random.random(100)
        })
        y = pd.Series(np.random.random(100))
        return X, y
    
    @pytest.fixture
    def model_trainer(self):
        """Create mock model trainer."""
        return MockModelTrainer()
    
    def test_initialization(self):
        """Test model trainer initialization."""
        config = {'param1': 'value1'}
        trainer = MockModelTrainer(config)
        
        assert trainer.config == config
        assert trainer.model is None
        assert not trainer.is_trained
        assert trainer.feature_names is None
        assert trainer.training_metrics == {}
        assert trainer.model_name == 'MockModel'
    
    def test_validate_training_data_success(self, model_trainer, sample_data):
        """Test successful training data validation."""
        X, y = sample_data
        # Should not raise any exception
        model_trainer.validate_training_data(X, y)
    
    def test_validate_training_data_empty(self, model_trainer):
        """Test training data validation with empty data."""
        empty_X = pd.DataFrame()
        empty_y = pd.Series(dtype=float)
        
        with pytest.raises(ValidationError, match="Training data cannot be empty"):
            model_trainer.validate_training_data(empty_X, empty_y)
    
    def test_validate_training_data_length_mismatch(self, model_trainer):
        """Test training data validation with length mismatch."""
        X = pd.DataFrame({'feature1': [1, 2, 3]})
        y = pd.Series([1, 2])  # Different length
        
        with pytest.raises(ValidationError, match="must have the same length"):
            model_trainer.validate_training_data(X, y)
    
    def test_validate_training_data_insufficient(self, model_trainer):
        """Test training data validation with insufficient data."""
        X = pd.DataFrame({'feature1': [1, 2, 3]})  # Less than 10 samples
        y = pd.Series([1, 2, 3])
        
        with pytest.raises(ValidationError, match="Insufficient training data"):
            model_trainer.validate_training_data(X, y)
    
    def test_validate_training_data_nan_values(self, model_trainer):
        """Test training data validation with NaN values."""
        X = pd.DataFrame({'feature1': [1, 2, np.nan] + [4] * 7})
        y = pd.Series([1] * 10)
        
        with pytest.raises(ValidationError, match="contain NaN values"):
            model_trainer.validate_training_data(X, y)
    
    def test_validate_training_data_infinite_values(self, model_trainer):
        """Test training data validation with infinite values."""
        X = pd.DataFrame({'feature1': [1, 2, np.inf] + [4] * 7})
        y = pd.Series([1] * 10)
        
        with pytest.raises(ValidationError, match="contain infinite values"):
            model_trainer.validate_training_data(X, y)
    
    def test_train_with_validation_success(self, model_trainer, sample_data):
        """Test successful training with validation."""
        X, y = sample_data
        
        model = model_trainer.train_with_validation(X, y)
        
        assert model is not None
        assert model_trainer.is_trained
        assert model_trainer.feature_names == list(X.columns)
        assert 'training_time' in model_trainer.training_metrics
    
    def test_train_with_validation_failure(self, sample_data):
        """Test training failure handling."""
        X, y = sample_data
        trainer = MockModelTrainer(should_fail_training=True)
        
        with pytest.raises(ModelTrainingError, match="Training failed"):
            trainer.train_with_validation(X, y)
        
        assert not trainer.is_trained
    
    def test_validate_prediction_data_not_trained(self, model_trainer, sample_data):
        """Test prediction validation when model is not trained."""
        X, _ = sample_data
        
        with pytest.raises(ModelTrainingError, match="Model must be trained"):
            model_trainer.validate_prediction_data(X)
    
    def test_validate_prediction_data_empty(self, model_trainer, sample_data):
        """Test prediction validation with empty data."""
        X, y = sample_data
        model_trainer.train_with_validation(X, y)
        
        empty_X = pd.DataFrame()
        with pytest.raises(ValidationError, match="Prediction data cannot be empty"):
            model_trainer.validate_prediction_data(empty_X)
    
    def test_validate_prediction_data_missing_features(self, model_trainer, sample_data):
        """Test prediction validation with missing features."""
        X, y = sample_data
        model_trainer.train_with_validation(X, y)
        
        # Create test data missing a feature
        X_test = pd.DataFrame({'feature1': [1, 2, 3]})  # Missing feature2, feature3
        
        with pytest.raises(ValidationError, match="Missing features"):
            model_trainer.validate_prediction_data(X_test)
    
    def test_predict_with_validation_success(self, model_trainer, sample_data):
        """Test successful prediction with validation."""
        X, y = sample_data
        model_trainer.train_with_validation(X, y)
        
        predictions = model_trainer.predict_with_validation(X)
        
        assert isinstance(predictions, np.ndarray)
        assert len(predictions) == len(X)
        assert 'prediction_time' in model_trainer.training_metrics
    
    def test_predict_with_validation_failure(self, sample_data):
        """Test prediction failure handling."""
        X, y = sample_data
        trainer = MockModelTrainer(should_fail_prediction=True)
        trainer.train_with_validation(X, y)
        
        with pytest.raises(ModelTrainingError, match="Prediction failed"):
            trainer.predict_with_validation(X)
    
    def test_save_and_load_model(self, model_trainer, sample_data):
        """Test model saving and loading."""
        X, y = sample_data
        model_trainer.train_with_validation(X, y)
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pkl') as tmp_file:
            filepath = tmp_file.name
        
        try:
            # Save model
            model_trainer.save_model(filepath)
            assert os.path.exists(filepath)
            
            # Create new trainer and load model
            new_trainer = MockModelTrainer()
            new_trainer.load_model(filepath)
            
            # Check that model state was restored
            assert new_trainer.is_trained
            assert new_trainer.feature_names == model_trainer.feature_names
            assert new_trainer.model_name == model_trainer.model_name
            
        finally:
            if os.path.exists(filepath):
                os.unlink(filepath)
    
    def test_save_model_not_trained(self, model_trainer):
        """Test saving untrained model."""
        with pytest.raises(ModelTrainingError, match="Cannot save untrained model"):
            model_trainer.save_model("test.pkl")
    
    def test_get_model_info(self, model_trainer, sample_data):
        """Test getting model information."""
        X, y = sample_data
        
        # Before training
        info = model_trainer.get_model_info()
        assert not info['is_trained']
        assert info['feature_count'] == 0
        
        # After training
        model_trainer.train_with_validation(X, y)
        info = model_trainer.get_model_info()
        assert info['is_trained']
        assert info['feature_count'] == len(X.columns)
        assert info['feature_names'] == list(X.columns)
    
    def test_predict_with_confidence(self, model_trainer, sample_data):
        """Test prediction with confidence intervals."""
        X, y = sample_data
        model_trainer.train_with_validation(X, y)
        
        predictions, confidence = model_trainer.predict_with_confidence(X)
        
        assert isinstance(predictions, np.ndarray)
        assert isinstance(confidence, np.ndarray)
        assert len(predictions) == len(X)
        assert confidence.shape == (len(X), 2)
    
    def test_cross_validate_not_implemented(self, model_trainer, sample_data):
        """Test that cross-validation raises NotImplementedError in base class."""
        X, y = sample_data
        
        with pytest.raises(NotImplementedError, match="Cross-validation not implemented"):
            model_trainer.cross_validate(X, y)
    
    def test_hyperparameter_management(self, model_trainer):
        """Test hyperparameter getting and setting."""
        # Initially empty
        assert model_trainer.get_hyperparameters() == {}
        
        # Set hyperparameters
        hyperparams = {'param1': 1, 'param2': 'value'}
        model_trainer.set_hyperparameters(hyperparams)
        
        assert model_trainer.get_hyperparameters() == hyperparams
    
    def test_hyperparameter_change_resets_training(self, model_trainer, sample_data):
        """Test that changing hyperparameters resets training state."""
        X, y = sample_data
        model_trainer.train_with_validation(X, y)
        
        assert model_trainer.is_trained
        
        # Change hyperparameters
        model_trainer.set_hyperparameters({'new_param': 'value'})
        
        assert not model_trainer.is_trained
        assert model_trainer.model is None
    
    def test_get_feature_importance(self, model_trainer, sample_data):
        """Test getting feature importance."""
        X, y = sample_data
        model_trainer.train_with_validation(X, y)
        
        importance = model_trainer.get_feature_importance()
        
        assert isinstance(importance, dict)
        assert len(importance) == len(X.columns)
        assert all(isinstance(v, float) for v in importance.values())