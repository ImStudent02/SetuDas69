"""Base classes for machine learning models."""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Tuple, List
import pandas as pd
import numpy as np
import pickle
import joblib
from pathlib import Path
import time
from src.utils.exceptions import ModelTrainingError, ValidationError
from src.utils.logging import get_logger

logger = get_logger(__name__)


class ModelTrainer(ABC):
    """Abstract base class for machine learning model trainers."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize model trainer with configuration.
        
        Args:
            config: Configuration dictionary for the model
        """
        self.config = config or {}
        self.model = None
        self.is_trained = False
        self.feature_names = None
        self.training_metrics = {}
        self.model_name = self.__class__.__name__.replace('Trainer', '')
    
    @abstractmethod
    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> Any:
        """Train the model on provided data.
        
        Args:
            X_train: Training features
            y_train: Training targets
            
        Returns:
            Trained model instance
            
        Raises:
            ModelTrainingError: If training fails
        """
        pass
    
    @abstractmethod
    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        """Make predictions on test data.
        
        Args:
            X_test: Test features
            
        Returns:
            Array of predictions
            
        Raises:
            ModelTrainingError: If model is not trained or prediction fails
        """
        pass
    
    @abstractmethod
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance scores.
        
        Returns:
            Dictionary mapping feature names to importance scores
            
        Raises:
            ModelTrainingError: If model is not trained
        """
        pass
    
    def validate_training_data(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """Validate training data before model training.
        
        Args:
            X_train: Training features
            y_train: Training targets
            
        Raises:
            ValidationError: If data validation fails
        """
        if X_train.empty or y_train.empty:
            raise ValidationError("Training data cannot be empty")
        
        if len(X_train) != len(y_train):
            raise ValidationError("X_train and y_train must have the same length")
        
        if len(X_train) < 10:
            raise ValidationError("Insufficient training data: minimum 10 samples required")
        
        # Check for NaN values
        if X_train.isnull().any().any():
            raise ValidationError("Training features contain NaN values")
        
        if y_train.isnull().any():
            raise ValidationError("Training targets contain NaN values")
        
        # Check for infinite values
        if np.isinf(X_train.values).any():
            raise ValidationError("Training features contain infinite values")
        
        if np.isinf(y_train.values).any():
            raise ValidationError("Training targets contain infinite values")
    
    def validate_prediction_data(self, X_test: pd.DataFrame) -> None:
        """Validate prediction data.
        
        Args:
            X_test: Test features
            
        Raises:
            ValidationError: If data validation fails
        """
        if not self.is_trained:
            raise ModelTrainingError("Model must be trained before making predictions")
        
        if X_test.empty:
            raise ValidationError("Prediction data cannot be empty")
        
        # Check feature consistency
        if self.feature_names is not None:
            missing_features = set(self.feature_names) - set(X_test.columns)
            if missing_features:
                raise ValidationError(f"Missing features in prediction data: {missing_features}")
            
            extra_features = set(X_test.columns) - set(self.feature_names)
            if extra_features:
                logger.warning(f"Extra features in prediction data will be ignored: {extra_features}")
                X_test = X_test[self.feature_names]
        
        # Check for NaN values
        if X_test.isnull().any().any():
            raise ValidationError("Prediction features contain NaN values")
        
        # Check for infinite values
        if np.isinf(X_test.values).any():
            raise ValidationError("Prediction features contain infinite values")
    
    def train_with_validation(self, X_train: pd.DataFrame, y_train: pd.Series) -> Any:
        """Train model with data validation and timing.
        
        Args:
            X_train: Training features
            y_train: Training targets
            
        Returns:
            Trained model instance
        """
        logger.info(f"Starting training for {self.model_name}")
        
        # Validate training data
        self.validate_training_data(X_train, y_train)
        
        # Store feature names
        self.feature_names = list(X_train.columns)
        
        # Time the training
        start_time = time.time()
        
        try:
            # Train the model
            model = self.train(X_train, y_train)
            
            # Record training time
            training_time = time.time() - start_time
            self.training_metrics['training_time'] = training_time
            
            # Mark as trained
            self.is_trained = True
            
            logger.info(f"Training completed for {self.model_name} in {training_time:.2f} seconds")
            return model
            
        except Exception as e:
            logger.error(f"Training failed for {self.model_name}: {e}")
            raise ModelTrainingError(f"Training failed: {e}")
    
    def predict_with_validation(self, X_test: pd.DataFrame) -> np.ndarray:
        """Make predictions with data validation and timing.
        
        Args:
            X_test: Test features
            
        Returns:
            Array of predictions
        """
        logger.info(f"Making predictions with {self.model_name}")
        
        # Validate prediction data
        self.validate_prediction_data(X_test)
        
        # Ensure feature order matches training
        if self.feature_names is not None:
            X_test = X_test[self.feature_names]
        
        # Time the prediction
        start_time = time.time()
        
        try:
            # Make predictions
            predictions = self.predict(X_test)
            
            # Record prediction time
            prediction_time = time.time() - start_time
            self.training_metrics['prediction_time'] = prediction_time
            
            logger.info(f"Predictions completed for {self.model_name} in {prediction_time:.4f} seconds")
            return predictions
            
        except Exception as e:
            logger.error(f"Prediction failed for {self.model_name}: {e}")
            raise ModelTrainingError(f"Prediction failed: {e}")
    
    def save_model(self, filepath: str) -> None:
        """Save trained model to file.
        
        Args:
            filepath: Path to save the model
            
        Raises:
            ModelTrainingError: If model is not trained or saving fails
        """
        if not self.is_trained:
            raise ModelTrainingError("Cannot save untrained model")
        
        try:
            # Create directory if it doesn't exist
            Path(filepath).parent.mkdir(parents=True, exist_ok=True)
            
            # Save model and metadata
            model_data = {
                'model': self.model,
                'feature_names': self.feature_names,
                'training_metrics': self.training_metrics,
                'model_name': self.model_name,
                'config': self.config
            }
            
            # Use joblib for sklearn models, pickle for others
            if hasattr(self.model, 'fit') and hasattr(self.model, 'predict'):
                joblib.dump(model_data, filepath)
            else:
                with open(filepath, 'wb') as f:
                    pickle.dump(model_data, f)
            
            logger.info(f"Model saved to {filepath}")
            
        except Exception as e:
            logger.error(f"Failed to save model: {e}")
            raise ModelTrainingError(f"Failed to save model: {e}")
    
    def load_model(self, filepath: str) -> None:
        """Load trained model from file.
        
        Args:
            filepath: Path to load the model from
            
        Raises:
            ModelTrainingError: If loading fails
        """
        try:
            # Try joblib first, then pickle
            try:
                model_data = joblib.load(filepath)
            except:
                with open(filepath, 'rb') as f:
                    model_data = pickle.load(f)
            
            # Restore model state
            self.model = model_data['model']
            self.feature_names = model_data['feature_names']
            self.training_metrics = model_data['training_metrics']
            self.model_name = model_data['model_name']
            self.config = model_data.get('config', {})
            self.is_trained = True
            
            logger.info(f"Model loaded from {filepath}")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise ModelTrainingError(f"Failed to load model: {e}")
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the trained model.
        
        Returns:
            Dictionary with model information
        """
        return {
            'model_name': self.model_name,
            'is_trained': self.is_trained,
            'feature_count': len(self.feature_names) if self.feature_names else 0,
            'feature_names': self.feature_names,
            'training_metrics': self.training_metrics,
            'config': self.config
        }
    
    def predict_with_confidence(self, X_test: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Make predictions with confidence intervals (if supported).
        
        Args:
            X_test: Test features
            
        Returns:
            Tuple of (predictions, confidence_intervals)
            
        Note:
            Base implementation returns predictions with zero confidence intervals.
            Subclasses should override this method if they support confidence estimation.
        """
        predictions = self.predict_with_validation(X_test)
        confidence_intervals = np.zeros((len(predictions), 2))  # [lower, upper] bounds
        
        return predictions, confidence_intervals
    
    def cross_validate(self, X: pd.DataFrame, y: pd.Series, cv_folds: int = 5) -> Dict[str, float]:
        """Perform cross-validation on the model.
        
        Args:
            X: Features
            y: Targets
            cv_folds: Number of cross-validation folds
            
        Returns:
            Dictionary with cross-validation metrics
            
        Note:
            Base implementation raises NotImplementedError.
            Subclasses should implement this method for cross-validation support.
        """
        raise NotImplementedError("Cross-validation not implemented in base class")
    
    def get_hyperparameters(self) -> Dict[str, Any]:
        """Get current hyperparameters.
        
        Returns:
            Dictionary of hyperparameters
        """
        return self.config.get('hyperparameters', {})
    
    def set_hyperparameters(self, hyperparameters: Dict[str, Any]) -> None:
        """Set hyperparameters.
        
        Args:
            hyperparameters: Dictionary of hyperparameters to set
        """
        if 'hyperparameters' not in self.config:
            self.config['hyperparameters'] = {}
        
        self.config['hyperparameters'].update(hyperparameters)
        
        # Reset training state if hyperparameters change
        if self.is_trained:
            logger.warning("Hyperparameters changed. Model will need to be retrained.")
            self.is_trained = False
            self.model = None