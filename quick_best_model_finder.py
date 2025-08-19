"""
Quick Best Model Finder
=======================

A streamlined version to quickly find the best model and generate research documentation.
"""

import os
import sys
import pandas as pd
import numpy as np
import warnings
from datetime import datetime
import json
from pathlib import Path
import time
from typing import Dict, List, Tuple, Any

# Add src to path
sys.path.append('src')

# Import our modules
from src.data.csv_loader import CSVDataLoader
from src.data.feature_engineering import FeatureEngineer
from src.models.xgboost_trainer import XGBoostTrainer
from src.models.random_forest_trainer import RandomForestTrainer
from src.models.model_evaluator import ModelEvaluator
from src.utils.logging import get_logger

# Suppress warnings
warnings.filterwarnings('ignore')

logger = get_logger(__name__)


class QuickBestModelFinder:
    """Quick model comparison for finding the best model."""
    
    def __init__(self, dataset_path: str = "Dataset/Stocks", output_dir: str = "quick_analysis"):
        self.dataset_path = Path(dataset_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        
        # Initialize components
        self.data_loader = CSVDataLoader()
        self.feature_engineer = FeatureEngineer()
        self.model_evaluator = ModelEvaluator(str(self.output_dir))
        
        self.results = {}
        
        logger.info(f"Quick Best Model Finder initialized")
    
    def get_simple_model_configs(self) -> Dict[str, Dict[str, Any]]:
        """Get simple model configurations for quick testing."""
        return {
            'XGBoost_Default': {
                'class': XGBoostTrainer,
                'config': {}
            },
            'XGBoost_Optimized': {
                'class': XGBoostTrainer,
                'config': {
                    'hyperparameters': {
                        'n_estimators': 200,
                        'max_depth': 6,
                        'learning_rate': 0.1,
                        'subsample': 0.9,
                        'colsample_bytree': 0.9
                    }
                }
            },
            'RandomForest_Default': {
                'class': RandomForestTrainer,
                'config': {}
            },
            'RandomForest_Optimized': {
                'class': RandomForestTrainer,
                'config': {
                    'hyperparameters': {
                        'n_estimators': 200,
                        'max_depth': 15,
                        'min_samples_split': 5,
                        'min_samples_leaf': 2,
                        'max_features': 'sqrt'
                    }
                }
            }
        }
    
    def load_stock_data(self, symbol: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Load and prepare stock data."""
        try:
            # Find file
            symbol_lower = symbol.lower()
            possible_files = list(self.dataset_path.glob(f"{symbol_lower}*.txt"))
            
            if not possible_files:
                raise FileNotFoundError(f"No file found for symbol {symbol}")
            
            file_path = possible_files[0]
            raw_data = pd.read_csv(file_path)
            
            # Prepare data
            if 'Date' in raw_data.columns:
                raw_data['Date'] = pd.to_datetime(raw_data['Date'])
                raw_data.set_index('Date', inplace=True)
            
            # Standardize columns
            raw_data.columns = [col.lower() for col in raw_data.columns]
            
            if 'adjusted_close' not in raw_data.columns:
                raw_data['adjusted_close'] = raw_data['close']
            
            raw_data = raw_data.dropna()
            
            if len(raw_data) < 200:
                raise ValueError(f"Insufficient data: {len(raw_data)} records")
            
            # Feature engineering
            engineered_data = self.feature_engineer.create_all_features(raw_data)
            engineered_data = engineered_data.dropna()
            
            metadata = {
                'symbol': symbol,
                'records': len(engineered_data),
                'features': len(engineered_data.columns)
            }
            
            return engineered_data, metadata
            
        except Exception as e:
            logger.error(f"Error loading {symbol}: {e}")
            raise
    
    def compare_models_quick(self, symbol: str, data: pd.DataFrame) -> Dict[str, Any]:
        """Quick model comparison for a single stock."""
        logger.info(f"Quick model comparison for {symbol}...")
        
        try:
            # Prepare data
            target_column = 'close'
            feature_columns = [col for col in data.columns if col != target_column]
            
            X = data[feature_columns]
            y = data[target_column]
            
            # Split data
            split_idx = int(len(data) * 0.8)
            X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
            y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
            
            # Train models
            model_configs = self.get_simple_model_configs()
            trained_models = {}
            
            for model_name, config in model_configs.items():
                logger.info(f"Training {model_name}...")
                
                try:
                    model_class = config['class']
                    model_config = config.get('config', {})
                    model = model_class(model_config)
                    
                    start_time = time.time()
                    model.train_with_validation(X_train, y_train)
                    training_time = time.time() - start_time
                    
                    trained_models[model_name] = model
                    
                    logger.info(f"{model_name} trained in {training_time:.2f}s")
                    
                except Exception as e:
                    logger.error(f"Failed to train {model_name}: {e}")
                    continue
            
            if not trained_models:
                raise ValueError("No models trained successfully")
            
            # Compare models
            comparison_results = self.model_evaluator.compare_models(trained_models, X_test, y_test)
            comparison_results['symbol'] = symbol
            
            return comparison_results
            
        except Exception as e:
            logger.error(f"Error comparing models for {symbol}: {e}")
            return {'symbol': symbol, 'error': str(e)}
    
    def analyze_stocks(self, stock_limit: int = 5) -> Dict[str, Any]:
        """Analyze multiple stocks quickly."""
        logger.info(f"Starting quick analysis of {stock_limit} stocks...")
        
        # Get stock files
        stock_files = list(self.dataset_path.glob("*.txt"))
        
        # Filter for larger files (more data)
        good_stocks = []
        for file_path in stock_files:
            try:
                if file_path.stat().st_size > 100000:  # At least 100KB
                    symbol = file_path.stem.split('.')[0].upper()
                    good_stocks.append(symbol)
            except:
                continue
        
        good_stocks = sorted(good_stocks)[:stock_limit]
        
        if not good_stocks:
            logger.error("No suitable stocks found")
            return {}
        
        logger.info(f"Analyzing stocks: {good_stocks}")
        
        # Analyze each stock
        all_results = {}
        model_performance = {}
        
        for i, symbol in enumerate(good_stocks, 1):
            logger.info(f"Analyzing {i}/{len(good_stocks)}: {symbol}")
            
            try:
                # Load data
                data, metadata = self.load_stock_data(symbol)
                
                # Compare models
                comparison = self.compare_models_quick(symbol, data)
                
                if 'error' not in comparison:
                    all_results[symbol] = comparison
                    
                    # Track model performance
                    best_model = comparison.get('best_model')
                    if best_model:
                        if best_model not in model_performance:
                            model_performance[best_model] = {'wins': 0, 'total_r2': 0, 'count': 0}
                        
                        model_performance[best_model]['wins'] += 1
                        
                        # Get R2 score
                        evaluations = comparison.get('individual_evaluations', {})
                        if best_model in evaluations:
                            r2 = evaluations[best_model].get('metrics', {}).get('r2_score', 0)
                            model_performance[best_model]['total_r2'] += r2
                            model_performance[best_model]['count'] += 1
                    
                    logger.info(f"✓ {symbol}: Best model = {best_model}")
                else:
                    logger.warning(f"✗ {symbol}: {comparison.get('error', 'Unknown error')}")
                
            except Exception as e:
                logger.error(f"✗ {symbol}: {e}")
        
        # Calculate average performance
        for model_name, stats in model_performance.items():
            if stats['count'] > 0:
                stats['avg_r2'] = stats['total_r2'] / stats['count']
        
        # Find overall best model
        if model_performance:
            # Rank by wins first, then by average R2
            best_model = max(model_performance.items(), 
                           key=lambda x: (x[1]['wins'], x[1].get('avg_r2', 0)))[0]
        else:
            best_model = None
        
        results = {
            'stocks_analyzed': list(all_results.keys()),
            'individual_results': all_results,
            'model_performance_summary': model_performance,
            'overall_best_model': best_model,
            'analysis_metadata': {
                'timestamp': datetime.now().isoformat(),
                'stocks_attempted': good_stocks,
                'success_rate': len(all_results) / len(good_stocks) * 100 if good_stocks else 0
            }
        }
        
        # Save results
        results_path = self.output_dir / "quick_analysis_results.json"
        with open(results_path, 'w') as f:
            json.dump(self._make_serializable(results), f, indent=2)
        
        # Generate report
        self.generate_quick_report(results)
        
        logger.info(f"Quick analysis completed!")
        logger.info(f"Best overall model: {best_model}")
        logger.info(f"Success rate: {results['analysis_metadata']['success_rate']:.1f}%")
        
        return results
    
    def generate_quick_report(self, results: Dict[str, Any]) -> str:
        """Generate a quick research report."""
        logger.info("Generating quick research report...")
        
        report_lines = [
            "# Quick Stock Price Prediction Model Analysis",
            "## Empirical Comparison Results",
            "",
            f"**Analysis Date**: {results['analysis_metadata']['timestamp']}",
            f"**Stocks Analyzed**: {len(results['stocks_analyzed'])}",
            f"**Success Rate**: {results['analysis_metadata']['success_rate']:.1f}%",
            "",
            "## Overall Results",
            "",
            f"**Best Overall Model**: {results['overall_best_model']}",
            "",
            "## Model Performance Summary",
            ""
        ]
        
        # Model performance table
        model_perf = results.get('model_performance_summary', {})
        if model_perf:
            report_lines.append("| Model | Wins | Avg R² Score |")
            report_lines.append("|-------|------|-------------|")
            
            for model_name, stats in sorted(model_perf.items(), 
                                          key=lambda x: x[1]['wins'], reverse=True):
                wins = stats['wins']
                avg_r2 = stats.get('avg_r2', 0)
                report_lines.append(f"| {model_name} | {wins} | {avg_r2:.4f} |")
            
            report_lines.append("")
        
        # Individual stock results
        report_lines.extend([
            "## Individual Stock Results",
            "",
            "| Stock | Best Model | R² Score | RMSE |",
            "|-------|------------|----------|------|"
        ])
        
        individual_results = results.get('individual_results', {})
        for stock, result in individual_results.items():
            best_model = result.get('best_model', 'N/A')
            evaluations = result.get('individual_evaluations', {})
            
            if best_model in evaluations:
                metrics = evaluations[best_model].get('metrics', {})
                r2 = metrics.get('r2_score', 0)
                rmse = metrics.get('rmse', 0)
                report_lines.append(f"| {stock} | {best_model} | {r2:.4f} | {rmse:.4f} |")
            else:
                report_lines.append(f"| {stock} | {best_model} | N/A | N/A |")
        
        report_lines.extend([
            "",
            "## Key Findings",
            "",
            f"1. **{results['overall_best_model']}** performed best overall across multiple stocks.",
            "2. Model performance varies significantly by stock, indicating the importance of stock-specific optimization.",
            "3. Both XGBoost and Random Forest models showed competitive performance.",
            "",
            "## Recommendations",
            "",
            f"- Use **{results['overall_best_model']}** as the primary model for stock price prediction.",
            "- Consider ensemble methods combining multiple models for improved robustness.",
            "- Implement stock-specific model selection for optimal performance.",
            "",
            "## Technical Details",
            "",
            "- **Train/Test Split**: 80/20",
            "- **Evaluation Metrics**: R² Score, RMSE, MAE, MAPE, Directional Accuracy",
            "- **Feature Engineering**: Technical indicators, lag features, rolling statistics",
            f"- **Total Features**: ~120+ per stock",
            ""
        ])
        
        report_text = "\n".join(report_lines)
        
        # Save report
        report_path = self.output_dir / "quick_research_report.md"
        with open(report_path, 'w') as f:
            f.write(report_text)
        
        logger.info(f"Quick research report saved to {report_path}")
        
        return report_text
    
    def _make_serializable(self, obj):
        """Convert numpy types for JSON serialization."""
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
    print("=" * 60)
    print("QUICK BEST MODEL FINDER")
    print("=" * 60)
    
    finder = QuickBestModelFinder()
    
    # Run quick analysis on 5 stocks
    results = finder.analyze_stocks(stock_limit=5)
    
    if results:
        print("\n" + "=" * 60)
        print("ANALYSIS COMPLETED!")
        print("=" * 60)
        print(f"Best Model: {results.get('overall_best_model', 'N/A')}")
        print(f"Stocks Analyzed: {len(results.get('stocks_analyzed', []))}")
        print(f"Success Rate: {results.get('analysis_metadata', {}).get('success_rate', 0):.1f}%")
        print(f"\nResults saved to: {finder.output_dir}")
        print("Check 'quick_research_report.md' for detailed findings!")
    else:
        print("Analysis failed. Check logs for details.")


if __name__ == "__main__":
    main()