"""Base classes for explanation generation."""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import pandas as pd
import numpy as np
from src.utils.exceptions import ExplanationError
from src.utils.logging import get_logger

logger = get_logger(__name__)


class ExplanationGenerator(ABC):
    """Abstract base class for explanation generators."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize explanation generator with configuration.
        
        Args:
            config: Configuration dictionary for the explainer
        """
        self.config = config or {}
        self.explainer = None
        self.is_fitted = False
    
    @abstractmethod
    def explain_prediction(self, model: Any, X: pd.DataFrame, instance_idx: int) -> Dict[str, Any]:
        """Generate explanation for a single prediction.
        
        Args:
            model: Trained model instance
            X: Feature data
            instance_idx: Index of the instance to explain
            
        Returns:
            Dictionary containing explanation results
            
        Raises:
            ExplanationError: If explanation generation fails
        """
        pass
    
    @abstractmethod
    def explain_global(self, model: Any, X: pd.DataFrame) -> Dict[str, Any]:
        """Generate global explanation for the model.
        
        Args:
            model: Trained model instance
            X: Feature data
            
        Returns:
            Dictionary containing global explanation results
            
        Raises:
            ExplanationError: If explanation generation fails
        """
        pass
    
    def validate_inputs(self, model: Any, X: pd.DataFrame, instance_idx: Optional[int] = None) -> None:
        """Validate inputs for explanation generation.
        
        Args:
            model: Model instance
            X: Feature data
            instance_idx: Instance index (optional)
            
        Raises:
            ExplanationError: If validation fails
        """
        if model is None:
            raise ExplanationError("Model cannot be None")
        
        if X is None or X.empty:
            raise ExplanationError("Feature data cannot be None or empty")
        
        if instance_idx is not None:
            if instance_idx < 0 or instance_idx >= len(X):
                raise ExplanationError(f"Instance index {instance_idx} out of range [0, {len(X)-1}]")
    
    def get_feature_names(self, X: pd.DataFrame) -> list:
        """Get feature names from DataFrame.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            List of feature names
        """
        return list(X.columns)
    
    def format_explanation_result(self, 
                                method: str,
                                feature_importance: Dict[str, float],
                                local_explanation: Dict[str, Any],
                                global_explanation: Dict[str, Any],
                                visualization_data: Dict[str, Any]) -> Dict[str, Any]:
        """Format explanation results into standard format.
        
        Args:
            method: Explanation method name
            feature_importance: Feature importance scores
            local_explanation: Local explanation data
            global_explanation: Global explanation data
            visualization_data: Data for visualization
            
        Returns:
            Formatted explanation result
        """
        return {
            'method': method,
            'feature_importance': feature_importance,
            'local_explanation': local_explanation,
            'global_explanation': global_explanation,
            'visualization_data': visualization_data,
            'config': self.config
        }