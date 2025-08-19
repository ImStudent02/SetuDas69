"""Configuration management utilities."""

import yaml
import json
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    """Configuration for machine learning models."""
    model_type: str
    hyperparameters: Dict[str, Any] = field(default_factory=dict)
    feature_selection: list = field(default_factory=list)
    target_variable: str = "close_price"
    train_test_split: float = 0.8


@dataclass
class ExplanationConfig:
    """Configuration for explanation methods."""
    methods: list = field(default_factory=lambda: ['shap', 'lime'])
    shap_explainer_type: str = 'tree'
    lime_mode: str = 'tabular'
    num_features: int = 10
    num_samples: int = 1000


@dataclass
class DataConfig:
    """Configuration for data loading and preprocessing."""
    sources: list = field(default_factory=lambda: ['alpha_vantage'])
    alpha_vantage_api_key: Optional[str] = None
    kaggle_username: Optional[str] = None
    kaggle_key: Optional[str] = None
    cache_dir: str = "data/cache"
    preprocessing: Dict[str, Any] = field(default_factory=dict)


class ConfigManager:
    """Manages application configuration from files and environment."""
    
    def __init__(self, config_path: Optional[str] = None):
        self.config_path = Path(config_path) if config_path else Path("config.yaml")
        self._config = {}
        
    def load_config(self) -> Dict[str, Any]:
        """Load configuration from file."""
        if self.config_path.exists():
            with open(self.config_path, 'r') as f:
                if self.config_path.suffix.lower() == '.yaml':
                    self._config = yaml.safe_load(f)
                elif self.config_path.suffix.lower() == '.json':
                    self._config = json.load(f)
        return self._config
    
    def get_model_config(self) -> ModelConfig:
        """Get model configuration."""
        model_cfg = self._config.get('model', {})
        return ModelConfig(**model_cfg)
    
    def get_explanation_config(self) -> ExplanationConfig:
        """Get explanation configuration."""
        exp_cfg = self._config.get('explanation', {})
        return ExplanationConfig(**exp_cfg)
    
    def get_data_config(self) -> DataConfig:
        """Get data configuration."""
        data_cfg = self._config.get('data', {})
        return DataConfig(**data_cfg)