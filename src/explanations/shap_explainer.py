"""SHAP-based explanation generator."""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
import shap
from src.explanations.base import ExplanationGenerator
from src.utils.exceptions import ExplanationError
from src.utils.logging import get_logger

logger = get_logger(__name__)


class SHAPExplainer(ExplanationGenerator):
    """SHAP-based explanation generator for model interpretability."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize SHAP explainer.
        
        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        
        # Default configuration
        self.explainer_type = self.config.get('explainer_type', 'tree')
        self.max_evals = self.config.get('max_evals', 100)
        self.check_additivity = self.config.get('check_additivity', False)
    
    def explain_prediction(self, model: Any, X: pd.DataFrame, instance_idx: int) -> Dict[str, Any]:
        """Generate SHAP explanation for a single prediction.
        
        Args:
            model: Trained model instance
            X: Feature data
            instance_idx: Index of the instance to explain
            
        Returns:
            Dictionary containing SHAP explanation results
        """
        try:
            logger.info(f"Generating SHAP explanation for instance {instance_idx}")
            
            # Validate inputs
            self.validate_inputs(model, X, instance_idx)
            
            # Initialize explainer if not already done
            if not self.is_fitted:
                self._initialize_explainer(model, X)
            
            # Get SHAP values for the specific instance
            instance_data = X.iloc[[instance_idx]]
            shap_values = self.explainer.shap_values(instance_data)
            
            # Handle different SHAP value formats
            if isinstance(shap_values, list):
                # For multi-class classification, take the first class
                shap_values = shap_values[0]
            
            # Ensure shap_values is 2D
            if len(shap_values.shape) == 1:
                shap_values = shap_values.reshape(1, -1)
            
            # Get feature names
            feature_names = self.get_feature_names(X)
            
            # Calculate feature importance for this instance
            feature_importance = {}
            for i, feature in enumerate(feature_names):
                feature_importance[feature] = float(abs(shap_values[0, i]))
            
            # Sort by importance
            feature_importance = dict(sorted(feature_importance.items(), 
                                           key=lambda x: x[1], reverse=True))
            
            # Create local explanation data
            local_explanation = {
                'instance_idx': instance_idx,
                'shap_values': shap_values[0].tolist(),
                'base_value': float(self.explainer.expected_value),
                'prediction': float(model.predict(instance_data)[0]),
                'feature_values': X.iloc[instance_idx].to_dict()
            }
            
            # Create visualization data
            visualization_data = {
                'waterfall_data': self._create_waterfall_data(
                    shap_values[0], feature_names, X.iloc[instance_idx]
                ),
                'force_plot_data': {
                    'base_value': float(self.explainer.expected_value),
                    'shap_values': shap_values[0].tolist(),
                    'feature_values': X.iloc[instance_idx].tolist(),
                    'feature_names': feature_names
                }
            }
            
            return self.format_explanation_result(
                method='shap',
                feature_importance=feature_importance,
                local_explanation=local_explanation,
                global_explanation={},
                visualization_data=visualization_data
            )
            
        except Exception as e:
            logger.error(f"SHAP explanation failed: {e}")
            raise ExplanationError(f"SHAP explanation failed: {e}")
    
    def explain_global(self, model: Any, X: pd.DataFrame) -> Dict[str, Any]:
        """Generate global SHAP explanation for the model.
        
        Args:
            model: Trained model instance
            X: Feature data
            
        Returns:
            Dictionary containing global SHAP explanation results
        """
        try:
            logger.info("Generating global SHAP explanation")
            
            # Validate inputs
            self.validate_inputs(model, X)
            
            # Initialize explainer if not already done
            if not self.is_fitted:
                self._initialize_explainer(model, X)
            
            # Get SHAP values for all instances (or a sample)
            sample_size = min(len(X), self.max_evals)
            X_sample = X.sample(n=sample_size, random_state=42) if len(X) > sample_size else X
            
            shap_values = self.explainer.shap_values(X_sample)
            
            # Handle different SHAP value formats
            if isinstance(shap_values, list):
                shap_values = shap_values[0]
            
            # Calculate global feature importance
            feature_names = self.get_feature_names(X)
            global_importance = {}
            
            for i, feature in enumerate(feature_names):
                # Use mean absolute SHAP value as importance
                global_importance[feature] = float(np.mean(np.abs(shap_values[:, i])))
            
            # Sort by importance
            global_importance = dict(sorted(global_importance.items(), 
                                          key=lambda x: x[1], reverse=True))
            
            # Create global explanation data
            global_explanation = {
                'sample_size': sample_size,
                'mean_shap_values': np.mean(shap_values, axis=0).tolist(),
                'std_shap_values': np.std(shap_values, axis=0).tolist(),
                'base_value': float(self.explainer.expected_value)
            }
            
            # Create visualization data
            visualization_data = {
                'summary_plot_data': {
                    'shap_values': shap_values.tolist(),
                    'feature_values': X_sample.values.tolist(),
                    'feature_names': feature_names
                },
                'feature_importance_data': global_importance
            }
            
            return self.format_explanation_result(
                method='shap',
                feature_importance=global_importance,
                local_explanation={},
                global_explanation=global_explanation,
                visualization_data=visualization_data
            )
            
        except Exception as e:
            logger.error(f"Global SHAP explanation failed: {e}")
            raise ExplanationError(f"Global SHAP explanation failed: {e}")
    
    def _initialize_explainer(self, model: Any, X: pd.DataFrame) -> None:
        """Initialize the SHAP explainer.
        
        Args:
            model: Trained model instance
            X: Feature data for background
        """
        try:
            logger.info(f"Initializing SHAP {self.explainer_type} explainer")
            
            if self.explainer_type == 'tree':
                # For tree-based models (XGBoost, Random Forest, etc.)
                self.explainer = shap.TreeExplainer(model)
            elif self.explainer_type == 'linear':
                # For linear models
                self.explainer = shap.LinearExplainer(model, X)
            elif self.explainer_type == 'kernel':
                # For any model (slower but more general)
                background = shap.sample(X, min(100, len(X)))
                self.explainer = shap.KernelExplainer(model.predict, background)
            else:
                # Try to auto-detect the best explainer
                try:
                    self.explainer = shap.TreeExplainer(model)
                    logger.info("Using TreeExplainer (auto-detected)")
                except:
                    background = shap.sample(X, min(100, len(X)))
                    self.explainer = shap.KernelExplainer(model.predict, background)
                    logger.info("Using KernelExplainer (fallback)")
            
            self.is_fitted = True
            logger.info("SHAP explainer initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize SHAP explainer: {e}")
            raise ExplanationError(f"Failed to initialize SHAP explainer: {e}")
    
    def _create_waterfall_data(self, shap_values: np.ndarray, feature_names: list, 
                              feature_values: pd.Series) -> Dict[str, Any]:
        """Create data for waterfall plot visualization.
        
        Args:
            shap_values: SHAP values for the instance
            feature_names: List of feature names
            feature_values: Feature values for the instance
            
        Returns:
            Dictionary with waterfall plot data
        """
        # Sort features by absolute SHAP value
        feature_impact = [(name, shap_val, feature_values[name]) 
                         for name, shap_val in zip(feature_names, shap_values)]
        feature_impact.sort(key=lambda x: abs(x[1]), reverse=True)
        
        # Take top features for visualization
        top_features = feature_impact[:15]  # Top 15 features
        
        return {
            'features': [f[0] for f in top_features],
            'shap_values': [float(f[1]) for f in top_features],
            'feature_values': [float(f[2]) for f in top_features],
            'base_value': float(self.explainer.expected_value)
        }
    
    def get_feature_importance(self, shap_values: np.ndarray, feature_names: list) -> Dict[str, float]:
        """Calculate feature importance from SHAP values.
        
        Args:
            shap_values: SHAP values array
            feature_names: List of feature names
            
        Returns:
            Dictionary mapping feature names to importance scores
        """
        importance = {}
        for i, feature in enumerate(feature_names):
            importance[feature] = float(np.mean(np.abs(shap_values[:, i])))
        
        return dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))