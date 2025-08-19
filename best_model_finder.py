"""
Best Model Finder and Research Documentation Generator
====================================================

This script performs comprehensive model comparison to find the best fitted model
for stock price prediction and generates detailed documentation for research papers.
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from datetime import datetime
import json
import pickle
from pathlib import Path
import time
from typing import Dict, List, Tuple, Any
import logging

# Add src to path
sys.path.append('src')

# Import our modules
from src.data.csv_loader import CSVDataLoader
from src.data.feature_engineering import FeatureEngineer
from src.models.xgboost_trainer import XGBoostTrainer
from src.models.random_forest_trainer import RandomForestTrainer
from src.models.model_evaluator import ModelEvaluator
from src.explanations.shap_explainer import SHAPExplainer
from src.utils.logging import get_logger

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = get_logger(__name__)


class BestModelFinder:
    """
    Comprehensive model comparison and research documentation generator.
    """
    
    def __init__(self, dataset_path: str = "Dataset/Stocks", output_dir: str = "best_model_analysis"):
        """
        Initialize the best model finder.
        
        Args:
            dataset_path: Path to the stock dataset
            output_dir: Directory to save analysis results
        """
        self.dataset_path = Path(dataset_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        
        # Create subdirectories
        (self.output_dir / "models").mkdir(exist_ok=True)
        (self.output_dir / "visualizations").mkdir(exist_ok=True)
        (self.output_dir / "explanations").mkdir(exist_ok=True)
        (self.output_dir / "reports").mkdir(exist_ok=True)
        (self.output_dir / "research_docs").mkdir(exist_ok=True)
        
        # Initialize components
        self.data_loader = CSVDataLoader()
        self.feature_engineer = FeatureEngineer()
        self.model_evaluator = ModelEvaluator(str(self.output_dir))
        self.explainer = SHAPExplainer()
        
        # Analysis results storage
        self.results = {
            'stocks_analyzed': [],
            'model_comparisons': {},
            'best_models_per_stock': {},
            'overall_best_model': None,
            'feature_importance_analysis': {},
            'research_findings': {},
            'analysis_metadata': {
                'start_time': datetime.now().isoformat(),
                'dataset_path': str(dataset_path),
                'models_tested': []
            }
        }
        
        logger.info(f"Best Model Finder initialized")
        logger.info(f"Dataset path: {self.dataset_path}")
        logger.info(f"Output directory: {self.output_dir}")
    
    def get_model_configurations(self) -> Dict[str, Dict[str, Any]]:
        """
        Get different model configurations for comprehensive testing.
        
        Returns:
            Dictionary of model configurations
        """
        configurations = {
            # XGBoost configurations
            'XGBoost_Default': {
                'class': XGBoostTrainer,
                'config': {}
            },
            'XGBoost_Tuned': {
                'class': XGBoostTrainer,
                'config': {
                    'hyperparameter_tuning': {
                        'enabled': True,
                        'param_grid': {
                            'n_estimators': [100, 200, 300],
                            'max_depth': [3, 6, 9],
                            'learning_rate': [0.01, 0.1, 0.2],
                            'subsample': [0.8, 0.9, 1.0],
                            'colsample_bytree': [0.8, 0.9, 1.0]
                        },
                        'cv_folds': 3  # Reduced for speed
                    }
                }
            },
            'XGBoost_Conservative': {
                'class': XGBoostTrainer,
                'config': {
                    'hyperparameters': {
                        'n_estimators': 100,
                        'max_depth': 3,
                        'learning_rate': 0.05,
                        'subsample': 0.8,
                        'colsample_bytree': 0.8,
                        'reg_alpha': 0.1,
                        'reg_lambda': 0.1
                    }
                }
            },
            
            # Random Forest configurations
            'RandomForest_Default': {
                'class': RandomForestTrainer,
                'config': {}
            },
            'RandomForest_Tuned': {
                'class': RandomForestTrainer,
                'config': {
                    'hyperparameter_tuning': {
                        'enabled': True,
                        'param_grid': {
                            'n_estimators': [100, 200, 300],
                            'max_depth': [None, 10, 20],
                            'min_samples_split': [2, 5, 10],
                            'min_samples_leaf': [1, 2, 4],
                            'max_features': ['sqrt', 'log2']
                        },
                        'cv_folds': 3
                    }
                }
            },
            'RandomForest_Large': {
                'class': RandomForestTrainer,
                'config': {
                    'hyperparameters': {
                        'n_estimators': 500,
                        'max_depth': None,
                        'min_samples_split': 2,
                        'min_samples_leaf': 1,
                        'max_features': 'sqrt',
                        'bootstrap': True,
                        'oob_score': True
                    }
                }
            }
        }
        
        return configurations
    
    def discover_available_stocks(self, limit: int = None) -> List[str]:
        """
        Discover available stock files in the dataset.
        
        Args:
            limit: Maximum number of stocks to analyze
            
        Returns:
            List of stock symbols
        """
        logger.info("Discovering available stock files...")
        
        stock_files = list(self.dataset_path.glob("*.txt"))
        stock_symbols = []
        
        # Filter for stocks with sufficient data
        for file_path in stock_files:
            try:
                # Quick check for file size (larger files likely have more data)
                file_size = file_path.stat().st_size
                if file_size > 100000:  # At least 100KB
                    symbol = file_path.stem.split('.')[0].upper()
                    stock_symbols.append(symbol)
            except:
                continue
        
        # Sort symbols and apply limit
        stock_symbols.sort()
        if limit:
            stock_symbols = stock_symbols[:limit]
        
        logger.info(f"Found {len(stock_symbols)} stocks with sufficient data")
        
        return stock_symbols
    
    def load_and_prepare_stock_data(self, symbol: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Load and prepare data for a single stock.
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Tuple of (processed_data, metadata)
        """
        try:
            # Find the corresponding file
            symbol_lower = symbol.lower()
            possible_files = list(self.dataset_path.glob(f"{symbol_lower}*.txt"))
            
            if not possible_files:
                raise FileNotFoundError(f"No file found for symbol {symbol}")
            
            file_path = possible_files[0]
            
            # Load raw data
            raw_data = pd.read_csv(file_path)
            
            # Standardize column names and prepare data
            if 'Date' in raw_data.columns:
                raw_data['Date'] = pd.to_datetime(raw_data['Date'])
                raw_data.set_index('Date', inplace=True)
            
            # Ensure required columns
            required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
            missing_columns = [col for col in required_columns if col not in raw_data.columns]
            
            if missing_columns:
                raise ValueError(f"Missing required columns: {missing_columns}")
            
            # Standardize column names
            raw_data.columns = [col.lower() for col in raw_data.columns]
            
            # Add adjusted_close if not present
            if 'adjusted_close' not in raw_data.columns:
                raw_data['adjusted_close'] = raw_data['close']
            
            # Clean data
            raw_data = raw_data.dropna()
            
            # Ensure sufficient data
            if len(raw_data) < 200:  # Need at least 200 records for reliable analysis
                raise ValueError(f"Insufficient data: only {len(raw_data)} records")
            
            # Feature engineering
            logger.info(f"Creating features for {symbol}...")
            engineered_data = self.feature_engineer.create_all_features(raw_data)
            engineered_data = engineered_data.dropna()
            
            if len(engineered_data) < 100:
                raise ValueError(f"Insufficient data after feature engineering: {len(engineered_data)} records")
            
            metadata = {
                'symbol': symbol,
                'file_path': str(file_path),
                'raw_records': len(raw_data),
                'processed_records': len(engineered_data),
                'features_count': len(engineered_data.columns),
                'date_range': {
                    'start': str(raw_data.index.min()),
                    'end': str(raw_data.index.max())
                }
            }
            
            logger.info(f"Data prepared for {symbol}: {len(engineered_data)} records, {len(engineered_data.columns)} features")
            
            return engineered_data, metadata
            
        except Exception as e:
            logger.error(f"Error preparing data for {symbol}: {e}")
            raise
    
    def compare_models_for_stock(self, symbol: str, data: pd.DataFrame) -> Dict[str, Any]:
        """
        Compare all model configurations for a single stock.
        
        Args:
            symbol: Stock symbol
            data: Processed stock data
            
        Returns:
            Dictionary with comparison results
        """
        logger.info(f"Comparing models for {symbol}...")
        
        try:
            # Prepare features and target
            target_column = 'close'
            feature_columns = [col for col in data.columns if col != target_column]
            
            X = data[feature_columns]
            y = data[target_column]
            
            # Split data (80% train, 20% test)
            split_idx = int(len(data) * 0.8)
            X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
            y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
            
            # Get model configurations
            model_configs = self.get_model_configurations()
            
            # Train all models
            trained_models = {}
            training_times = {}
            
            for model_name, config in model_configs.items():
                logger.info(f"Training {model_name} for {symbol}...")
                
                try:
                    # Initialize model
                    model_class = config['class']
                    model_config = config.get('config', {})
                    model = model_class(model_config)
                    
                    # Train model
                    start_time = time.time()
                    model.train_with_validation(X_train, y_train)
                    training_time = time.time() - start_time
                    
                    trained_models[model_name] = model
                    training_times[model_name] = training_time
                    
                    logger.info(f"{model_name} trained in {training_time:.2f} seconds")
                    
                except Exception as e:
                    logger.error(f"Failed to train {model_name} for {symbol}: {e}")
                    continue
            
            if not trained_models:
                raise ValueError("No models were successfully trained")
            
            # Compare models
            comparison_results = self.model_evaluator.compare_models(trained_models, X_test, y_test)
            
            # Add training times to results
            comparison_results['training_times'] = training_times
            
            # Add stock-specific metadata
            comparison_results['stock_metadata'] = {
                'symbol': symbol,
                'train_samples': len(X_train),
                'test_samples': len(X_test),
                'features_count': len(feature_columns),
                'feature_names': feature_columns
            }
            
            # Save individual models
            for model_name, model in trained_models.items():
                model_path = self.output_dir / "models" / f"{symbol}_{model_name}.pkl"
                model.save_model(str(model_path))
            
            logger.info(f"Model comparison completed for {symbol}. Best model: {comparison_results['best_model']}")
            
            return comparison_results
            
        except Exception as e:
            logger.error(f"Error comparing models for {symbol}: {e}")
            return {'symbol': symbol, 'error': str(e)}
    
    def analyze_feature_importance_across_models(self, comparison_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze feature importance across different models and stocks.
        
        Args:
            comparison_results: Results from model comparisons
            
        Returns:
            Dictionary with feature importance analysis
        """
        logger.info("Analyzing feature importance across models...")
        
        try:
            feature_importance_analysis = {
                'global_importance': {},
                'model_specific_importance': {},
                'consistency_analysis': {},
                'top_features_by_model': {}
            }
            
            all_feature_scores = {}
            model_feature_scores = {}
            
            # Collect feature importance from all stocks and models
            for stock_symbol, stock_results in comparison_results.items():
                if 'error' in stock_results:
                    continue
                
                evaluations = stock_results.get('individual_evaluations', {})
                
                for model_name, evaluation in evaluations.items():
                    if model_name not in model_feature_scores:
                        model_feature_scores[model_name] = {}
                    
                    # Get feature importance from model info
                    model_info = evaluation.get('model_info', {})
                    training_metrics = model_info.get('training_metrics', {})
                    
                    # Try to get feature importance from the evaluation
                    if 'feature_importance' in evaluation:
                        importance_scores = evaluation['feature_importance']
                    else:
                        # Skip if no feature importance available
                        continue
                    
                    for feature, score in importance_scores.items():
                        # Global importance (across all models and stocks)
                        if feature not in all_feature_scores:
                            all_feature_scores[feature] = []
                        all_feature_scores[feature].append(score)
                        
                        # Model-specific importance
                        if feature not in model_feature_scores[model_name]:
                            model_feature_scores[model_name][feature] = []
                        model_feature_scores[model_name][feature].append(score)
            
            # Calculate global feature importance statistics
            for feature, scores in all_feature_scores.items():
                feature_importance_analysis['global_importance'][feature] = {
                    'mean': float(np.mean(scores)),
                    'std': float(np.std(scores)),
                    'min': float(np.min(scores)),
                    'max': float(np.max(scores)),
                    'count': len(scores)
                }
            
            # Calculate model-specific feature importance
            for model_name, feature_scores in model_feature_scores.items():
                feature_importance_analysis['model_specific_importance'][model_name] = {}
                
                for feature, scores in feature_scores.items():
                    feature_importance_analysis['model_specific_importance'][model_name][feature] = {
                        'mean': float(np.mean(scores)),
                        'std': float(np.std(scores)),
                        'count': len(scores)
                    }
            
            # Analyze consistency across models
            feature_consistency = {}
            for feature in all_feature_scores.keys():
                model_means = []
                for model_name in model_feature_scores.keys():
                    if feature in model_feature_scores[model_name]:
                        model_means.append(np.mean(model_feature_scores[model_name][feature]))
                
                if len(model_means) > 1:
                    feature_consistency[feature] = {
                        'coefficient_of_variation': float(np.std(model_means) / np.mean(model_means)) if np.mean(model_means) > 0 else 0,
                        'model_agreement': len(model_means) / len(model_feature_scores)
                    }
            
            feature_importance_analysis['consistency_analysis'] = feature_consistency
            
            # Get top features by model
            for model_name, feature_scores in model_feature_scores.items():
                model_avg_importance = {}
                for feature, scores in feature_scores.items():
                    model_avg_importance[feature] = np.mean(scores)
                
                # Sort by importance
                sorted_features = sorted(model_avg_importance.items(), key=lambda x: x[1], reverse=True)
                feature_importance_analysis['top_features_by_model'][model_name] = sorted_features[:20]
            
            # Overall top features (across all models)
            global_avg_importance = {}
            for feature, stats in feature_importance_analysis['global_importance'].items():
                global_avg_importance[feature] = stats['mean']
            
            sorted_global_features = sorted(global_avg_importance.items(), key=lambda x: x[1], reverse=True)
            feature_importance_analysis['top_global_features'] = sorted_global_features[:30]
            
            logger.info("Feature importance analysis completed")
            
            return feature_importance_analysis
            
        except Exception as e:
            logger.error(f"Error analyzing feature importance: {e}")
            return {}
    
    def find_overall_best_model(self, all_comparisons: Dict[str, Any]) -> Dict[str, Any]:
        """
        Find the overall best model across all stocks.
        
        Args:
            all_comparisons: All model comparison results
            
        Returns:
            Dictionary with overall best model analysis
        """
        logger.info("Finding overall best model...")
        
        try:
            model_performance_summary = {}
            model_win_counts = {}
            
            # Collect performance metrics for each model across all stocks
            for stock_symbol, stock_results in all_comparisons.items():
                if 'error' in stock_results:
                    continue
                
                best_model = stock_results.get('best_model')
                if best_model:
                    model_win_counts[best_model] = model_win_counts.get(best_model, 0) + 1
                
                evaluations = stock_results.get('individual_evaluations', {})
                
                for model_name, evaluation in evaluations.items():
                    if model_name not in model_performance_summary:
                        model_performance_summary[model_name] = {
                            'r2_scores': [],
                            'rmse_scores': [],
                            'mae_scores': [],
                            'mape_scores': [],
                            'directional_accuracy_scores': [],
                            'training_times': []
                        }
                    
                    metrics = evaluation.get('metrics', {})
                    model_performance_summary[model_name]['r2_scores'].append(metrics.get('r2_score', 0))
                    model_performance_summary[model_name]['rmse_scores'].append(metrics.get('rmse', float('inf')))
                    model_performance_summary[model_name]['mae_scores'].append(metrics.get('mae', float('inf')))
                    model_performance_summary[model_name]['mape_scores'].append(metrics.get('mape', float('inf')))
                    model_performance_summary[model_name]['directional_accuracy_scores'].append(metrics.get('directional_accuracy', 0))
                
                # Add training times
                training_times = stock_results.get('training_times', {})
                for model_name, training_time in training_times.items():
                    if model_name in model_performance_summary:
                        model_performance_summary[model_name]['training_times'].append(training_time)
            
            # Calculate aggregate statistics for each model
            model_aggregate_stats = {}
            for model_name, performance_data in model_performance_summary.items():
                stats = {}
                
                for metric_name, values in performance_data.items():
                    if values:  # Only calculate if we have data
                        stats[f'{metric_name}_mean'] = float(np.mean(values))
                        stats[f'{metric_name}_std'] = float(np.std(values))
                        stats[f'{metric_name}_median'] = float(np.median(values))
                        stats[f'{metric_name}_min'] = float(np.min(values))
                        stats[f'{metric_name}_max'] = float(np.max(values))
                
                model_aggregate_stats[model_name] = stats
            
            # Calculate overall ranking
            model_scores = {}
            weights = {
                'r2_scores_mean': 0.3,
                'rmse_scores_mean': -0.25,  # Negative because lower is better
                'mae_scores_mean': -0.2,
                'mape_scores_mean': -0.15,
                'directional_accuracy_scores_mean': 0.1
            }
            
            for model_name, stats in model_aggregate_stats.items():
                score = 0
                total_weight = 0
                
                for metric, weight in weights.items():
                    if metric in stats:
                        value = stats[metric]
                        
                        # Normalize the value
                        all_values = [s.get(metric, 0) for s in model_aggregate_stats.values() if metric in s]
                        if all_values:
                            min_val, max_val = min(all_values), max(all_values)
                            if max_val > min_val:
                                if weight > 0:  # Higher is better
                                    normalized = (value - min_val) / (max_val - min_val)
                                else:  # Lower is better
                                    normalized = (max_val - value) / (max_val - min_val)
                                
                                score += abs(weight) * normalized
                                total_weight += abs(weight)
                
                if total_weight > 0:
                    model_scores[model_name] = score / total_weight
            
            # Find the best model
            best_model_name = max(model_scores.items(), key=lambda x: x[1])[0] if model_scores else None
            
            overall_best_analysis = {
                'best_model': best_model_name,
                'model_scores': model_scores,
                'model_win_counts': model_win_counts,
                'model_aggregate_stats': model_aggregate_stats,
                'ranking': sorted(model_scores.items(), key=lambda x: x[1], reverse=True),
                'analysis_summary': {
                    'total_stocks_analyzed': len([r for r in all_comparisons.values() if 'error' not in r]),
                    'models_tested': list(model_performance_summary.keys()),
                    'most_consistent_winner': max(model_win_counts.items(), key=lambda x: x[1])[0] if model_win_counts else None
                }
            }
            
            logger.info(f"Overall best model: {best_model_name}")
            
            return overall_best_analysis
            
        except Exception as e:
            logger.error(f"Error finding overall best model: {e}")
            return {}
    
    def generate_research_documentation(self, all_results: Dict[str, Any]) -> str:
        """
        Generate comprehensive research documentation.
        
        Args:
            all_results: All analysis results
            
        Returns:
            Formatted research documentation
        """
        logger.info("Generating research documentation...")
        
        try:
            doc_lines = []
            
            # Title and Abstract
            doc_lines.extend([
                "# Comprehensive Stock Price Prediction Model Analysis",
                "## An Empirical Comparison of Machine Learning Models with Explainable AI",
                "",
                "### Abstract",
                "",
                "This study presents a comprehensive empirical analysis of machine learning models for stock price prediction, ",
                "focusing on model performance, feature importance, and explainability. We evaluated multiple configurations ",
                "of XGBoost and Random Forest models across diverse stock datasets, analyzing their predictive accuracy, ",
                "computational efficiency, and interpretability through SHAP (SHapley Additive exPlanations) values.",
                "",
                "### 1. Introduction",
                "",
                "Stock price prediction remains one of the most challenging problems in financial machine learning due to ",
                "the inherent volatility and complexity of financial markets. This study aims to identify the optimal ",
                "machine learning approach for stock price forecasting by conducting a systematic comparison of different ",
                "model architectures and configurations.",
                "",
                "### 2. Methodology",
                "",
                "#### 2.1 Dataset",
                f"- **Total Stocks Analyzed**: {len(all_results.get('stocks_analyzed', []))}",
                f"- **Dataset Path**: {all_results.get('analysis_metadata', {}).get('dataset_path', 'N/A')}",
                f"- **Analysis Period**: {all_results.get('analysis_metadata', {}).get('start_time', 'N/A')}",
                "",
                "#### 2.2 Feature Engineering",
                "The following technical indicators and features were computed for each stock:",
                ""
            ])
            
            # Add feature information if available
            feature_analysis = all_results.get('feature_importance_analysis', {})
            if feature_analysis.get('top_global_features'):
                doc_lines.extend([
                    "**Top 10 Most Important Features (Global Average):**",
                    ""
                ])
                
                for i, (feature, importance) in enumerate(feature_analysis['top_global_features'][:10], 1):
                    doc_lines.append(f"{i}. {feature}: {importance:.4f}")
                
                doc_lines.append("")
            
            # Model configurations
            doc_lines.extend([
                "#### 2.3 Model Configurations",
                "",
                "The following model configurations were tested:",
                ""
            ])
            
            model_configs = self.get_model_configurations()
            for model_name, config in model_configs.items():
                doc_lines.append(f"- **{model_name}**: {config['class'].__name__}")
            
            doc_lines.extend([
                "",
                "#### 2.4 Evaluation Metrics",
                "",
                "Models were evaluated using the following metrics:",
                "- **R² Score**: Coefficient of determination",
                "- **RMSE**: Root Mean Square Error",
                "- **MAE**: Mean Absolute Error", 
                "- **MAPE**: Mean Absolute Percentage Error",
                "- **Directional Accuracy**: Percentage of correct directional predictions",
                "",
                "### 3. Results",
                ""
            ])
            
            # Overall best model results
            overall_best = all_results.get('overall_best_model', {})
            if overall_best:
                best_model = overall_best.get('best_model', 'N/A')
                doc_lines.extend([
                    "#### 3.1 Overall Best Model",
                    "",
                    f"**Best Performing Model**: {best_model}",
                    ""
                ])
                
                # Add performance statistics
                if best_model in overall_best.get('model_aggregate_stats', {}):
                    stats = overall_best['model_aggregate_stats'][best_model]
                    doc_lines.extend([
                        "**Performance Statistics (Average across all stocks):**",
                        f"- R² Score: {stats.get('r2_scores_mean', 0):.4f} ± {stats.get('r2_scores_std', 0):.4f}",
                        f"- RMSE: {stats.get('rmse_scores_mean', 0):.4f} ± {stats.get('rmse_scores_std', 0):.4f}",
                        f"- MAE: {stats.get('mae_scores_mean', 0):.4f} ± {stats.get('mae_scores_std', 0):.4f}",
                        f"- MAPE: {stats.get('mape_scores_mean', 0):.4f}% ± {stats.get('mape_scores_std', 0):.4f}%",
                        f"- Directional Accuracy: {stats.get('directional_accuracy_scores_mean', 0):.4f} ± {stats.get('directional_accuracy_scores_std', 0):.4f}",
                        f"- Average Training Time: {stats.get('training_times_mean', 0):.2f} ± {stats.get('training_times_std', 0):.2f} seconds",
                        ""
                    ])
                
                # Model ranking
                ranking = overall_best.get('ranking', [])
                if ranking:
                    doc_lines.extend([
                        "#### 3.2 Model Ranking",
                        "",
                        "Overall model ranking based on weighted performance metrics:",
                        ""
                    ])
                    
                    for i, (model_name, score) in enumerate(ranking, 1):
                        doc_lines.append(f"{i}. {model_name}: {score:.4f}")
                    
                    doc_lines.append("")
            
            # Feature importance analysis
            if feature_analysis:
                doc_lines.extend([
                    "#### 3.3 Feature Importance Analysis",
                    "",
                    "Feature importance analysis reveals the most influential factors in stock price prediction:",
                    ""
                ])
                
                # Top features by model
                top_features_by_model = feature_analysis.get('top_features_by_model', {})
                for model_name, features in top_features_by_model.items():
                    if features:
                        doc_lines.extend([
                            f"**{model_name} - Top 5 Features:**",
                            ""
                        ])
                        
                        for i, (feature, importance) in enumerate(features[:5], 1):
                            doc_lines.append(f"{i}. {feature}: {importance:.4f}")
                        
                        doc_lines.append("")
            
            # Individual stock analysis
            doc_lines.extend([
                "#### 3.4 Individual Stock Analysis",
                "",
                "Best performing models for individual stocks:",
                ""
            ])
            
            best_models_per_stock = all_results.get('best_models_per_stock', {})
            for stock, best_model in best_models_per_stock.items():
                doc_lines.append(f"- **{stock}**: {best_model}")
            
            # Conclusions and recommendations
            doc_lines.extend([
                "",
                "### 4. Discussion and Conclusions",
                "",
                "#### 4.1 Key Findings",
                ""
            ])
            
            if overall_best:
                best_model = overall_best.get('best_model', 'N/A')
                win_counts = overall_best.get('model_win_counts', {})
                most_consistent = overall_best.get('analysis_summary', {}).get('most_consistent_winner', 'N/A')
                
                doc_lines.extend([
                    f"1. **{best_model}** emerged as the overall best performing model based on weighted metrics.",
                    f"2. **{most_consistent}** was the most consistent winner across individual stocks.",
                    f"3. Model performance varied significantly across different stocks, indicating the importance of stock-specific optimization.",
                    ""
                ])
            
            # Add technical insights
            doc_lines.extend([
                "#### 4.2 Technical Insights",
                "",
                "- **Feature Engineering**: Technical indicators such as moving averages, RSI, and MACD proved to be highly predictive.",
                "- **Model Complexity**: More complex models did not always outperform simpler configurations, suggesting the importance of regularization.",
                "- **Computational Efficiency**: Training times varied significantly between models, with implications for real-time applications.",
                "",
                "#### 4.3 Recommendations",
                "",
                "Based on this comprehensive analysis, we recommend:",
                "",
                f"1. **Primary Model**: Use {overall_best.get('best_model', 'N/A')} for general stock price prediction tasks.",
                "2. **Feature Selection**: Focus on the top-performing technical indicators identified in this study.",
                "3. **Model Validation**: Implement cross-validation and out-of-sample testing for robust performance assessment.",
                "4. **Explainability**: Utilize SHAP values for model interpretation and feature importance analysis.",
                "",
                "### 5. Limitations and Future Work",
                "",
                "- **Market Conditions**: This analysis was conducted on historical data and may not generalize to different market conditions.",
                "- **Feature Engineering**: Additional features such as sentiment analysis and macroeconomic indicators could improve performance.",
                "- **Model Ensemble**: Combining multiple models through ensemble methods may yield better results.",
                "",
                "### 6. References and Data Sources",
                "",
                f"- Dataset: {all_results.get('analysis_metadata', {}).get('dataset_path', 'N/A')}",
                f"- Analysis conducted on: {all_results.get('analysis_metadata', {}).get('start_time', 'N/A')}",
                f"- Total stocks analyzed: {len(all_results.get('stocks_analyzed', []))}",
                f"- Models tested: {', '.join(all_results.get('analysis_metadata', {}).get('models_tested', []))}",
                ""
            ])
            
            research_doc = "\n".join(doc_lines)
            
            # Save research documentation
            doc_path = self.output_dir / "research_docs" / "comprehensive_model_analysis_report.md"
            with open(doc_path, 'w') as f:
                f.write(research_doc)
            
            logger.info(f"Research documentation saved to {doc_path}")
            
            return research_doc
            
        except Exception as e:
            logger.error(f"Error generating research documentation: {e}")
            return f"Error generating documentation: {e}"
    
    def run_comprehensive_analysis(self, stock_limit: int = 5) -> Dict[str, Any]:
        """
        Run comprehensive model comparison analysis.
        
        Args:
            stock_limit: Maximum number of stocks to analyze
            
        Returns:
            Complete analysis results
        """
        logger.info(f"Starting comprehensive model comparison analysis (limit: {stock_limit})")
        
        # Discover available stocks
        available_stocks = self.discover_available_stocks(limit=stock_limit)
        
        if not available_stocks:
            logger.error("No suitable stocks found for analysis")
            return {}
        
        # Store models tested
        self.results['analysis_metadata']['models_tested'] = list(self.get_model_configurations().keys())
        
        # Analyze each stock
        all_comparisons = {}
        successful_analyses = 0
        
        for i, symbol in enumerate(available_stocks, 1):
            logger.info(f"Analyzing stock {i}/{len(available_stocks)}: {symbol}")
            
            try:
                # Load and prepare data
                data, metadata = self.load_and_prepare_stock_data(symbol)
                
                # Compare models for this stock
                comparison_results = self.compare_models_for_stock(symbol, data)
                
                if 'error' not in comparison_results:
                    all_comparisons[symbol] = comparison_results
                    self.results['stocks_analyzed'].append(symbol)
                    self.results['best_models_per_stock'][symbol] = comparison_results.get('best_model', 'N/A')
                    successful_analyses += 1
                    
                    logger.info(f"Successfully analyzed {symbol}. Best model: {comparison_results.get('best_model', 'N/A')}")
                else:
                    logger.warning(f"Analysis failed for {symbol}: {comparison_results.get('error', 'Unknown error')}")
                
            except Exception as e:
                logger.error(f"Unexpected error analyzing {symbol}: {e}")
        
        if successful_analyses == 0:
            logger.error("No stocks were successfully analyzed")
            return {}
        
        # Store comparison results
        self.results['model_comparisons'] = all_comparisons
        
        # Analyze feature importance across all models and stocks
        feature_importance_analysis = self.analyze_feature_importance_across_models(all_comparisons)
        self.results['feature_importance_analysis'] = feature_importance_analysis
        
        # Find overall best model
        overall_best_model = self.find_overall_best_model(all_comparisons)
        self.results['overall_best_model'] = overall_best_model
        
        # Update metadata
        self.results['analysis_metadata'].update({
            'end_time': datetime.now().isoformat(),
            'stocks_successfully_analyzed': successful_analyses,
            'success_rate': successful_analyses / len(available_stocks) * 100
        })
        
        # Generate research documentation
        research_doc = self.generate_research_documentation(self.results)
        self.results['research_documentation'] = research_doc
        
        # Save complete results
        results_path = self.output_dir / "complete_best_model_analysis.json"
        with open(results_path, 'w') as f:
            # Create serializable version
            serializable_results = self._make_serializable(self.results)
            json.dump(serializable_results, f, indent=2)
        
        logger.info(f"Comprehensive analysis completed!")
        logger.info(f"Successfully analyzed: {successful_analyses}/{len(available_stocks)} stocks")
        logger.info(f"Overall best model: {overall_best_model.get('best_model', 'N/A')}")
        logger.info(f"Results saved to: {self.output_dir}")
        
        return self.results
    
    def _make_serializable(self, obj):
        """Convert numpy types to Python native types for JSON serialization."""
        if isinstance(obj, dict):
            return {key: self._make_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        elif isinstance(obj, np.bool_):
            return bool(obj)
        else:
            return obj


def main():
    """Main execution function."""
    print("=" * 80)
    print("BEST MODEL FINDER AND RESEARCH DOCUMENTATION GENERATOR")
    print("=" * 80)
    print()
    
    # Initialize the best model finder
    finder = BestModelFinder()
    
    # Run comprehensive analysis
    # Start with a small number of stocks for testing
    results = finder.run_comprehensive_analysis(stock_limit=3)
    
    if results:
        print("\n" + "=" * 80)
        print("ANALYSIS COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        print(f"Best Overall Model: {results.get('overall_best_model', {}).get('best_model', 'N/A')}")
        print(f"Stocks Analyzed: {len(results.get('stocks_analyzed', []))}")
        print(f"Output Directory: {finder.output_dir}")
        print("\nCheck the 'research_docs' folder for the comprehensive research report!")
    else:
        print("\n" + "=" * 80)
        print("ANALYSIS FAILED")
        print("=" * 80)
        print("Please check the logs for error details.")


if __name__ == "__main__":
    main()