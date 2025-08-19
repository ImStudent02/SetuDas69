"""Model configuration classes and validation."""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List, Union
import yaml
import json
from pathlib import Path
from src.utils.exceptions import ConfigurationError
from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ModelConfig:
    """Configuration for machine learning models."""
    
    # Model type and parameters
    model_type: str = "xgboost"
    model_params: Dict[str, Any] = field(default_factory=lambda: {
        'n_estimators': 100,
        'max_depth': 6,
        'learning_rate': 0.1,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'random_state': 42
    })
    
    # Training configuration
    train_test_split: float = 0.2
    validation_split: float = 0.2
    cross_validation_folds: int = 5
    early_stopping_rounds: Optional[int] = 10
    
    # Feature engineering
    feature_engineering: Dict[str, Any] = field(default_factory=lambda: {
        'technical_indicators': True,
        'lag_features': True,
        'rolling_features': True,
        'lag_periods': [1, 2, 3, 5, 10],
        'rolling_windows': [5, 10, 20, 50],
        'technical_indicators_config': {
            'sma_periods': [5, 10, 20, 50],
            'ema_periods': [12, 26],
            'rsi_period': 14,
            'macd_config': {'fast': 12, 'slow': 26, 'signal': 9},
            'bollinger_period': 20,
            'bollinger_std': 2
        }
    })
    
    # Data preprocessing
    preprocessing: Dict[str, Any] = field(default_factory=lambda: {
        'normalize_features': True,
        'handle_missing_values': 'forward_fill',
        'outlier_detection': True,
        'outlier_method': 'iqr',
        'outlier_threshold': 1.5
    })
    
    # Model evaluation
    evaluation_metrics: List[str] = field(default_factory=lambda: [
        'rmse', 'mae', 'mape', 'r2_score'
    ])
    
    def validate(self) -> None:
        """Validate configuration parameters."""
        try:
            # Validate model type
            valid_models = ['xgboost', 'random_forest', 'linear_regression', 'lstm']
            if self.model_type not in valid_models:
                raise ConfigurationError(f"Invalid model type: {self.model_type}. Must be one of {valid_models}")
            
            # Validate splits
            if not 0 < self.train_test_split < 1:
                raise ConfigurationError(f"train_test_split must be between 0 and 1, got {self.train_test_split}")
            
            if not 0 < self.validation_split < 1:
                raise ConfigurationError(f"validation_split must be between 0 and 1, got {self.validation_split}")
            
            # Validate cross validation
            if self.cross_validation_folds < 2:
                raise ConfigurationError(f"cross_validation_folds must be >= 2, got {self.cross_validation_folds}")
            
            # Validate feature engineering parameters
            if 'lag_periods' in self.feature_engineering:
                lag_periods = self.feature_engineering['lag_periods']
                if not all(isinstance(p, int) and p > 0 for p in lag_periods):
                    raise ConfigurationError("All lag_periods must be positive integers")
            
            if 'rolling_windows' in self.feature_engineering:
                rolling_windows = self.feature_engineering['rolling_windows']
                if not all(isinstance(w, int) and w > 0 for w in rolling_windows):
                    raise ConfigurationError("All rolling_windows must be positive integers")
            
            # Validate preprocessing
            valid_missing_methods = ['forward_fill', 'backward_fill', 'interpolate', 'drop']
            missing_method = self.preprocessing.get('handle_missing_values')
            if missing_method not in valid_missing_methods:
                raise ConfigurationError(f"Invalid missing value method: {missing_method}")
            
            valid_outlier_methods = ['iqr', 'zscore', 'isolation_forest']
            outlier_method = self.preprocessing.get('outlier_method')
            if outlier_method not in valid_outlier_methods:
                raise ConfigurationError(f"Invalid outlier detection method: {outlier_method}")
            
            # Validate evaluation metrics
            valid_metrics = ['rmse', 'mae', 'mape', 'r2_score', 'mse']
            for metric in self.evaluation_metrics:
                if metric not in valid_metrics:
                    raise ConfigurationError(f"Invalid evaluation metric: {metric}")
            
            logger.info("Model configuration validation passed")
            
        except Exception as e:
            logger.error(f"Model configuration validation failed: {e}")
            raise ConfigurationError(f"Model configuration validation failed: {e}")
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'ModelConfig':
        """Create ModelConfig from dictionary."""
        try:
            # Handle nested dictionaries
            config = cls()
            
            for key, value in config_dict.items():
                if hasattr(config, key):
                    setattr(config, key, value)
                else:
                    logger.warning(f"Unknown configuration key: {key}")
            
            config.validate()
            return config
            
        except Exception as e:
            logger.error(f"Failed to create ModelConfig from dict: {e}")
            raise ConfigurationError(f"Failed to create ModelConfig from dict: {e}")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert ModelConfig to dictionary."""
        return {
            'model_type': self.model_type,
            'model_params': self.model_params,
            'train_test_split': self.train_test_split,
            'validation_split': self.validation_split,
            'cross_validation_folds': self.cross_validation_folds,
            'early_stopping_rounds': self.early_stopping_rounds,
            'feature_engineering': self.feature_engineering,
            'preprocessing': self.preprocessing,
            'evaluation_metrics': self.evaluation_metrics
        }


@dataclass
class ExplanationConfig:
    """Configuration for model explanations."""
    
    # SHAP configuration
    shap_config: Dict[str, Any] = field(default_factory=lambda: {
        'explainer_type': 'tree',  # 'tree', 'linear', 'kernel'
        'max_evals': 1000,
        'feature_perturbation': 'tree_path_dependent',
        'check_additivity': False
    })
    
    # LIME configuration
    lime_config: Dict[str, Any] = field(default_factory=lambda: {
        'mode': 'regression',
        'num_features': 10,
        'num_samples': 5000,
        'distance_metric': 'euclidean',
        'kernel_width': None
    })
    
    # Global explanation settings
    global_explanation: Dict[str, Any] = field(default_factory=lambda: {
        'top_features': 20,
        'sample_size': 1000,
        'aggregation_method': 'mean'
    })
    
    # Visualization settings
    visualization: Dict[str, Any] = field(default_factory=lambda: {
        'plot_type': 'summary',  # 'summary', 'waterfall', 'force'
        'max_display': 15,
        'show_values': True,
        'color_scheme': 'RdYlBu_r'
    })
    
    # Performance settings
    performance: Dict[str, Any] = field(default_factory=lambda: {
        'parallel_processing': True,
        'n_jobs': -1,
        'batch_size': 100,
        'cache_explanations': True
    })
    
    def validate(self) -> None:
        """Validate explanation configuration."""
        try:
            # Validate SHAP configuration
            valid_shap_types = ['tree', 'linear', 'kernel', 'deep', 'gradient']
            shap_type = self.shap_config.get('explainer_type')
            if shap_type not in valid_shap_types:
                raise ConfigurationError(f"Invalid SHAP explainer type: {shap_type}")
            
            # Validate LIME configuration
            valid_lime_modes = ['regression', 'classification']
            lime_mode = self.lime_config.get('mode')
            if lime_mode not in valid_lime_modes:
                raise ConfigurationError(f"Invalid LIME mode: {lime_mode}")
            
            if self.lime_config.get('num_features', 0) <= 0:
                raise ConfigurationError("LIME num_features must be positive")
            
            if self.lime_config.get('num_samples', 0) <= 0:
                raise ConfigurationError("LIME num_samples must be positive")
            
            # Validate global explanation settings
            if self.global_explanation.get('top_features', 0) <= 0:
                raise ConfigurationError("top_features must be positive")
            
            if self.global_explanation.get('sample_size', 0) <= 0:
                raise ConfigurationError("sample_size must be positive")
            
            valid_aggregation = ['mean', 'median', 'max', 'min']
            agg_method = self.global_explanation.get('aggregation_method')
            if agg_method not in valid_aggregation:
                raise ConfigurationError(f"Invalid aggregation method: {agg_method}")
            
            # Validate visualization settings
            valid_plot_types = ['summary', 'waterfall', 'force', 'bar']
            plot_type = self.visualization.get('plot_type')
            if plot_type not in valid_plot_types:
                raise ConfigurationError(f"Invalid plot type: {plot_type}")
            
            logger.info("Explanation configuration validation passed")
            
        except Exception as e:
            logger.error(f"Explanation configuration validation failed: {e}")
            raise ConfigurationError(f"Explanation configuration validation failed: {e}")
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'ExplanationConfig':
        """Create ExplanationConfig from dictionary."""
        try:
            config = cls()
            
            for key, value in config_dict.items():
                if hasattr(config, key):
                    setattr(config, key, value)
                else:
                    logger.warning(f"Unknown configuration key: {key}")
            
            config.validate()
            return config
            
        except Exception as e:
            logger.error(f"Failed to create ExplanationConfig from dict: {e}")
            raise ConfigurationError(f"Failed to create ExplanationConfig from dict: {e}")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert ExplanationConfig to dictionary."""
        return {
            'shap_config': self.shap_config,
            'lime_config': self.lime_config,
            'global_explanation': self.global_explanation,
            'visualization': self.visualization,
            'performance': self.performance
        }


@dataclass
class DataConfig:
    """Configuration for data loading and processing."""
    
    # Data source configuration
    data_source: str = "yfinance"  # 'yfinance', 'alpha_vantage', 'csv', 'kaggle'
    data_params: Dict[str, Any] = field(default_factory=lambda: {
        'api_key': None,
        'rate_limit': 5,  # requests per minute
        'timeout': 30,
        'retry_attempts': 3
    })
    
    # Data selection
    symbols: List[str] = field(default_factory=lambda: ['AAPL'])
    date_range: Dict[str, str] = field(default_factory=lambda: {
        'start_date': '2020-01-01',
        'end_date': '2024-01-01'
    })
    
    # Data quality
    data_quality: Dict[str, Any] = field(default_factory=lambda: {
        'min_data_points': 100,
        'max_missing_ratio': 0.1,
        'validate_ohlc': True,
        'check_volume': True
    })
    
    # Caching
    caching: Dict[str, Any] = field(default_factory=lambda: {
        'enable_cache': True,
        'cache_dir': 'data/cache',
        'cache_expiry_hours': 24
    })
    
    def validate(self) -> None:
        """Validate data configuration."""
        try:
            # Validate data source
            valid_sources = ['yfinance', 'alpha_vantage', 'csv', 'kaggle']
            if self.data_source not in valid_sources:
                raise ConfigurationError(f"Invalid data source: {self.data_source}")
            
            # Validate symbols
            if not self.symbols:
                raise ConfigurationError("At least one symbol must be specified")
            
            # Validate date range
            if 'start_date' not in self.date_range or 'end_date' not in self.date_range:
                raise ConfigurationError("Both start_date and end_date must be specified")
            
            # Validate data quality parameters
            if self.data_quality.get('min_data_points', 0) <= 0:
                raise ConfigurationError("min_data_points must be positive")
            
            max_missing = self.data_quality.get('max_missing_ratio', 0)
            if not 0 <= max_missing <= 1:
                raise ConfigurationError("max_missing_ratio must be between 0 and 1")
            
            logger.info("Data configuration validation passed")
            
        except Exception as e:
            logger.error(f"Data configuration validation failed: {e}")
            raise ConfigurationError(f"Data configuration validation failed: {e}")
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'DataConfig':
        """Create DataConfig from dictionary."""
        try:
            config = cls()
            
            for key, value in config_dict.items():
                if hasattr(config, key):
                    setattr(config, key, value)
                else:
                    logger.warning(f"Unknown configuration key: {key}")
            
            config.validate()
            return config
            
        except Exception as e:
            logger.error(f"Failed to create DataConfig from dict: {e}")
            raise ConfigurationError(f"Failed to create DataConfig from dict: {e}")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert DataConfig to dictionary."""
        return {
            'data_source': self.data_source,
            'data_params': self.data_params,
            'symbols': self.symbols,
            'date_range': self.date_range,
            'data_quality': self.data_quality,
            'caching': self.caching
        }


class ConfigManager:
    """Manager for loading and saving configuration files."""
    
    def __init__(self, config_dir: str = "config"):
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(parents=True, exist_ok=True)
    
    def load_config(self, config_path: Union[str, Path], 
                   config_type: str = 'model') -> Union[ModelConfig, ExplanationConfig, DataConfig]:
        """Load configuration from file.
        
        Args:
            config_path: Path to configuration file
            config_type: Type of configuration ('model', 'explanation', 'data')
            
        Returns:
            Configuration object
        """
        try:
            config_path = Path(config_path)
            
            if not config_path.exists():
                raise ConfigurationError(f"Configuration file not found: {config_path}")
            
            # Load configuration data
            with open(config_path, 'r') as f:
                if config_path.suffix.lower() == '.yaml' or config_path.suffix.lower() == '.yml':
                    config_data = yaml.safe_load(f)
                elif config_path.suffix.lower() == '.json':
                    config_data = json.load(f)
                else:
                    raise ConfigurationError(f"Unsupported configuration format: {config_path.suffix}")
            
            # Create appropriate configuration object
            if config_type == 'model':
                return ModelConfig.from_dict(config_data)
            elif config_type == 'explanation':
                return ExplanationConfig.from_dict(config_data)
            elif config_type == 'data':
                return DataConfig.from_dict(config_data)
            else:
                raise ConfigurationError(f"Unknown configuration type: {config_type}")
            
        except Exception as e:
            logger.error(f"Failed to load configuration: {e}")
            raise ConfigurationError(f"Failed to load configuration: {e}")
    
    def save_config(self, config: Union[ModelConfig, ExplanationConfig, DataConfig], 
                   config_path: Union[str, Path], format: str = 'yaml') -> None:
        """Save configuration to file.
        
        Args:
            config: Configuration object to save
            config_path: Path to save configuration
            format: File format ('yaml' or 'json')
        """
        try:
            config_path = Path(config_path)
            config_path.parent.mkdir(parents=True, exist_ok=True)
            
            config_dict = config.to_dict()
            
            with open(config_path, 'w') as f:
                if format.lower() == 'yaml':
                    yaml.dump(config_dict, f, default_flow_style=False, indent=2)
                elif format.lower() == 'json':
                    json.dump(config_dict, f, indent=2)
                else:
                    raise ConfigurationError(f"Unsupported format: {format}")
            
            logger.info(f"Configuration saved to {config_path}")
            
        except Exception as e:
            logger.error(f"Failed to save configuration: {e}")
            raise ConfigurationError(f"Failed to save configuration: {e}")
    
    def create_default_configs(self) -> None:
        """Create default configuration files."""
        try:
            # Create default model config
            model_config = ModelConfig()
            self.save_config(model_config, self.config_dir / "model_config.yaml")
            
            # Create default explanation config
            explanation_config = ExplanationConfig()
            self.save_config(explanation_config, self.config_dir / "explanation_config.yaml")
            
            # Create default data config
            data_config = DataConfig()
            self.save_config(data_config, self.config_dir / "data_config.yaml")
            
            logger.info(f"Default configurations created in {self.config_dir}")
            
        except Exception as e:
            logger.error(f"Failed to create default configurations: {e}")
            raise ConfigurationError(f"Failed to create default configurations: {e}")
    
    def validate_all_configs(self, config_dir: Optional[Path] = None) -> bool:
        """Validate all configuration files in directory.
        
        Args:
            config_dir: Directory to validate (uses self.config_dir if None)
            
        Returns:
            True if all configurations are valid
        """
        try:
            if config_dir is None:
                config_dir = self.config_dir
            
            config_files = list(config_dir.glob("*.yaml")) + list(config_dir.glob("*.yml")) + list(config_dir.glob("*.json"))
            
            if not config_files:
                logger.warning(f"No configuration files found in {config_dir}")
                return True
            
            all_valid = True
            
            for config_file in config_files:
                try:
                    # Determine config type from filename
                    if 'model' in config_file.stem:
                        config_type = 'model'
                    elif 'explanation' in config_file.stem:
                        config_type = 'explanation'
                    elif 'data' in config_file.stem:
                        config_type = 'data'
                    else:
                        logger.warning(f"Cannot determine config type for {config_file}")
                        continue
                    
                    # Load and validate
                    self.load_config(config_file, config_type)
                    logger.info(f"✓ {config_file} is valid")
                    
                except Exception as e:
                    logger.error(f"✗ {config_file} is invalid: {e}")
                    all_valid = False
            
            return all_valid
            
        except Exception as e:
            logger.error(f"Failed to validate configurations: {e}")
            return False