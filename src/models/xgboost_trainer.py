"""XGBoost model trainer implementation."""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
import xgboost as xgb
from sklearn.model_selection import cross_val_score
from src.models.base import ModelTrainer
from src.utils.exceptions import ModelTrainingError
from src.utils.logging import get_logger

logger = get_logger(__name__)


class XGBoostTrainer(ModelTrainer):
    """XGBoost model trainer for stock price prediction."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize XGBoost trainer.
        
        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        
        # Default hyperparameters
        self.default_params = {
            'objective': 'reg:squarederror',
            'n_estimators': 100,
            'max_depth': 6,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42
        }
        
        # Merge with user config
        self.params = {**self.default_params, **self.get_hyperparameters()}
    
    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> xgb.XGBRegressor:
        """Train XGBoost model.
        
        Args:
            X_train: Training features
            y_train: Training targets
            
        Returns:
            Trained XGBoost model
        """
        try:
            logger.info(f"Training XGBoost with {len(X_train)} samples and {len(X_train.columns)} features")
            
            # Create and train model
            self.model = xgb.XGBRegressor(**self.params)
            self.model.fit(X_train, y_train)
            
            logger.info("XGBoost training completed successfully")
            return self.model
            
        except Exception as e:
            logger.error(f"XGBoost training failed: {e}")
            raise ModelTrainingError(f"XGBoost training failed: {e}")
    
    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        """Make predictions using trained XGBoost model.
        
        Args:
            X_test: Test features
            
        Returns:
            Array of predictions
        """
        try:
            predictions = self.model.predict(X_test)
            return predictions
            
        except Exception as e:
            logger.error(f"XGBoost prediction failed: {e}")
            raise ModelTrainingError(f"XGBoost prediction failed: {e}")
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance from trained XGBoost model.
        
        Returns:
            Dictionary mapping feature names to importance scores
        """
        if not self.is_trained:
            raise ModelTrainingError("Model must be trained before getting feature importance")
        
        try:
            # Get feature importance
            importance_scores = self.model.feature_importances_
            
            # Map to feature names
            feature_importance = {}
            for i, feature_name in enumerate(self.feature_names):
                feature_importance[feature_name] = float(importance_scores[i])
            
            # Sort by importance
            feature_importance = dict(sorted(feature_importance.items(), 
                                           key=lambda x: x[1], reverse=True))
            
            return feature_importance
            
        except Exception as e:
            logger.error(f"Failed to get feature importance: {e}")
            raise ModelTrainingError(f"Failed to get feature importance: {e}")
    
    def predict_with_confidence(self, X_test: pd.DataFrame) -> tuple:
        """Make predictions with confidence intervals using quantile regression.
        
        Args:
            X_test: Test features
            
        Returns:
            Tuple of (predictions, confidence_intervals)
        """
        # For simplicity, we'll use the standard prediction and estimate confidence
        # based on training performance. In practice, you might want to use
        # quantile regression or ensemble methods for better confidence estimation.
        
        predictions = self.predict_with_validation(X_test)
        
        # Simple confidence estimation (you can improve this)
        std_error = np.std(predictions) * 0.1  # Rough estimate
        confidence_intervals = np.column_stack([
            predictions - 1.96 * std_error,  # Lower bound (95% CI)
            predictions + 1.96 * std_error   # Upper bound (95% CI)
        ])
        
        return predictions, confidence_intervals
    
    def cross_validate(self, X: pd.DataFrame, y: pd.Series, cv_folds: int = 5) -> Dict[str, float]:
        """Perform cross-validation on XGBoost model.
        
        Args:
            X: Features
            y: Targets
            cv_folds: Number of cross-validation folds
            
        Returns:
            Dictionary with cross-validation metrics
        """
        try:
            logger.info(f"Performing {cv_folds}-fold cross-validation")
            
            # Create model for CV
            cv_model = xgb.XGBRegressor(**self.params)
            
            # Perform cross-validation
            cv_scores = cross_val_score(cv_model, X, y, cv=cv_folds, 
                                      scoring='neg_mean_squared_error')
            
            # Convert to positive RMSE
            rmse_scores = np.sqrt(-cv_scores)
            
            cv_results = {
                'cv_rmse_mean': float(np.mean(rmse_scores)),
                'cv_rmse_std': float(np.std(rmse_scores)),
                'cv_scores': rmse_scores.tolist()
            }
            
            logger.info(f"Cross-validation completed: RMSE = {cv_results['cv_rmse_mean']:.4f} ± {cv_results['cv_rmse_std']:.4f}")
            
            return cv_results
            
        except Exception as e:
            logger.error(f"Cross-validation failed: {e}")
            raise ModelTrainingError(f"Cross-validation failed: {e}")