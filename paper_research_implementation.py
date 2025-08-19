"""
Research Implementation for Paper: Explainable AI in Stock Price Forecasting
===========================================================================

This implementation focuses on generating paper-quality results with:
- Real dataset analysis from Dataset/Stocks/
- Comprehensive metrics documentation
- Research-grade visualizations
- Detailed logging for reproducibility
"""

import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
import json
import time
from pathlib import Path
import logging
from typing import Dict, List, Tuple, Any
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append('src')

from data.feature_engineering import FeatureEngineer
from models.xgboost_trainer import XGBoostTrainer
from explanations.shap_explainer import SHAPExplainer
from utils.logging import setup_logging

# Configure matplotlib for paper-quality plots
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 11
plt.style.use('seaborn-v0_8-whitegrid')

# Set up logging
logger = setup_logging(level="INFO", log_file="logs/paper_research.log")


class PaperResearchSystem:
    """Research system focused on generating paper-quality results."""
    
    def __init__(self, output_dir: str = "paper_results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories
        (self.output_dir / "figures").mkdir(exist_ok=True)
        (self.output_dir / "metrics").mkdir(exist_ok=True)
        (self.output_dir / "logs").mkdir(exist_ok=True)
        (self.output_dir / "models").mkdir(exist_ok=True)
        
        # Initialize components
        self.feature_engineer = FeatureEngineer()
        self.results = {
            'experiment_info': {
                'start_time': datetime.now().isoformat(),
                'dataset_path': 'Dataset/Stocks/',
                'methodology': 'XGBoost with SHAP explanations'
            },
            'stocks_analyzed': {},
            'comparative_metrics': {},
            'paper_figures': []
        }
        
        logger.info("Paper Research System initialized")
    
    def load_stock_data(self, symbol: str) -> pd.DataFrame:
        """Load stock data from the dataset."""
        try:
            file_path = f"Dataset/Stocks/{symbol.lower()}.us.txt"
            
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"Stock data file not found: {file_path}")
            
            # Load data
            data = pd.read_csv(file_path)
            
            # Convert Date column to datetime and set as index
            data['Date'] = pd.to_datetime(data['Date'])
            data.set_index('Date', inplace=True)
            
            # Rename columns to standard format
            data.columns = ['open', 'high', 'low', 'close', 'volume', 'openint']
            
            # Remove OpenInt column as it's not needed
            data = data.drop('openint', axis=1)
            
            # Sort by date
            data = data.sort_index()
            
            logger.info(f"Loaded {len(data)} records for {symbol}")
            return data
            
        except Exception as e:
            logger.error(f"Failed to load data for {symbol}: {e}")
            raise
    
    def analyze_stock(self, symbol: str, train_years: int = 5) -> Dict[str, Any]:
        """Analyze a single stock with comprehensive metrics."""
        logger.info(f"Starting analysis for {symbol}")
        start_time = time.time()
        
        # Load data
        data = self.load_stock_data(symbol)
        
        # Use recent data for training (last train_years years)
        cutoff_date = data.index.max() - timedelta(days=train_years * 365)
        recent_data = data[data.index >= cutoff_date].copy()
        
        if len(recent_data) < 500:
            logger.warning(f"Insufficient recent data for {symbol}: {len(recent_data)} records")
            return None
        
        # Feature engineering
        logger.info(f"Engineering features for {symbol}")
        feature_config = {
            'technical_indicators': True,
            'lag_features': True,
            'rolling_features': True,
            'lag_periods': [1, 2, 3, 5, 10],
            'rolling_windows': [5, 10, 20, 50]
        }
        
        engineered_data = self.feature_engineer.create_all_features(recent_data)
        
        # Prepare features and target
        feature_columns = [col for col in engineered_data.columns if col != 'close']
        X = engineered_data[feature_columns]
        y = engineered_data['close']
        
        # Train-test split (80-20)
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
        
        logger.info(f"Training set: {len(X_train)}, Test set: {len(X_test)}")
        
        # Train model
        trainer = XGBoostTrainer()
        trainer.train_with_validation(X_train, y_train)
        
        # Make predictions
        train_predictions = trainer.predict_with_validation(X_train)
        test_predictions = trainer.predict_with_validation(X_test)
        
        # Evaluate model
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        
        # Calculate training metrics
        train_rmse = np.sqrt(mean_squared_error(y_train, train_predictions))
        train_mae = mean_absolute_error(y_train, train_predictions)
        train_r2 = r2_score(y_train, train_predictions)
        train_mape = np.mean(np.abs((y_train - train_predictions) / y_train)) * 100
        
        train_metrics = {
            'rmse': train_rmse,
            'mae': train_mae,
            'r2_score': train_r2,
            'mape': train_mape
        }
        
        # Calculate test metrics
        test_rmse = np.sqrt(mean_squared_error(y_test, test_predictions))
        test_mae = mean_absolute_error(y_test, test_predictions)
        test_r2 = r2_score(y_test, test_predictions)
        test_mape = np.mean(np.abs((y_test - test_predictions) / y_test)) * 100
        
        # Directional accuracy for test set
        y_test_diff = np.diff(y_test.values)
        test_pred_diff = np.diff(test_predictions)
        directional_accuracy = np.mean(np.sign(y_test_diff) == np.sign(test_pred_diff)) * 100
        
        test_metrics = {
            'rmse': test_rmse,
            'mae': test_mae,
            'r2_score': test_r2,
            'mape': test_mape,
            'directional_accuracy': directional_accuracy
        }
        
        # Get feature importance
        feature_importance = trainer.get_feature_importance()
        
        # Generate SHAP explanations
        logger.info(f"Generating SHAP explanations for {symbol}")
        explainer = SHAPExplainer()
        
        # Sample data for SHAP (for efficiency)
        sample_size = min(500, len(X_test))
        X_sample = X_test.sample(sample_size)
        
        global_explanation = explainer.explain_global(trainer.model, X_sample)
        
        # Calculate additional metrics
        analysis_time = time.time() - start_time
        
        results = {
            'symbol': symbol,
            'data_info': {
                'total_records': len(data),
                'recent_records': len(recent_data),
                'features_count': len(feature_columns),
                'date_range': {
                    'start': str(recent_data.index.min().date()),
                    'end': str(recent_data.index.max().date())
                }
            },
            'model_performance': {
                'train_metrics': train_metrics,
                'test_metrics': test_metrics,
                'feature_importance': feature_importance
            },
            'explanations': {
                'global_explanation': global_explanation,
                'shap_importance': global_explanation.get('feature_importance', {})
            },
            'analysis_time': analysis_time,
            'model_object': trainer.model,  # For later use
            'test_data': {
                'X_test': X_test,
                'y_test': y_test,
                'predictions': test_predictions
            }
        }
        
        logger.info(f"Analysis completed for {symbol} in {analysis_time:.2f}s")
        logger.info(f"Test RMSE: {test_metrics.get('rmse', 'N/A'):.4f}, R²: {test_metrics.get('r2_score', 'N/A'):.4f}")
        
        return results
    
    def create_paper_visualizations(self, results: Dict[str, Any]) -> List[str]:
        """Create publication-quality visualizations."""
        symbol = results['symbol']
        figures_created = []
        
        logger.info(f"Creating paper visualizations for {symbol}")
        
        # 1. Time Series Prediction Plot
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
        
        # Get test data
        y_test = results['test_data']['y_test']
        predictions = results['test_data']['predictions']
        
        # Plot actual vs predicted
        ax1.plot(y_test.index, y_test.values, label='Actual Price', linewidth=2, alpha=0.8)
        ax1.plot(y_test.index, predictions, label='Predicted Price', linewidth=2, alpha=0.8, linestyle='--')
        ax1.set_title(f'{symbol} Stock Price Prediction', fontsize=16, fontweight='bold')
        ax1.set_ylabel('Price ($)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot residuals
        residuals = y_test.values - predictions
        ax2.plot(y_test.index, residuals, color='red', alpha=0.7)
        ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5)
        ax2.set_title('Prediction Residuals', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Date')
        ax2.set_ylabel('Residual ($)')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        fig_path = self.output_dir / "figures" / f"{symbol}_prediction_analysis.png"
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close()
        figures_created.append(str(fig_path))
        
        # 2. Feature Importance Plot
        fig, ax = plt.subplots(figsize=(12, 8))
        
        feature_importance = results['model_performance']['feature_importance']
        top_features = dict(list(feature_importance.items())[:15])
        
        features = list(top_features.keys())
        importances = list(top_features.values())
        
        bars = ax.barh(range(len(features)), importances, color='steelblue', alpha=0.8)
        ax.set_yticks(range(len(features)))
        ax.set_yticklabels(features)
        ax.set_xlabel('Feature Importance Score')
        ax.set_title(f'{symbol} - XGBoost Feature Importance', fontsize=16, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        
        # Add value labels
        for i, (bar, importance) in enumerate(zip(bars, importances)):
            ax.text(importance + max(importances) * 0.01, i, f'{importance:.3f}', 
                   va='center', fontsize=10)
        
        ax.invert_yaxis()
        plt.tight_layout()
        fig_path = self.output_dir / "figures" / f"{symbol}_feature_importance.png"
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close()
        figures_created.append(str(fig_path))
        
        # 3. SHAP Summary Plot
        if 'shap_importance' in results['explanations']:
            fig, ax = plt.subplots(figsize=(12, 8))
            
            shap_importance = results['explanations']['shap_importance']
            top_shap_features = dict(list(shap_importance.items())[:15])
            
            features = list(top_shap_features.keys())
            importances = list(top_shap_features.values())
            
            # Create horizontal bar plot with different colors for positive/negative
            colors = ['green' if imp > 0 else 'red' for imp in importances]
            bars = ax.barh(range(len(features)), importances, color=colors, alpha=0.7)
            
            ax.set_yticks(range(len(features)))
            ax.set_yticklabels(features)
            ax.set_xlabel('SHAP Importance Score')
            ax.set_title(f'{symbol} - SHAP Feature Importance', fontsize=16, fontweight='bold')
            ax.axvline(x=0, color='black', linestyle='-', alpha=0.5)
            ax.grid(True, alpha=0.3, axis='x')
            
            # Add value labels
            for i, (bar, importance) in enumerate(zip(bars, importances)):
                offset = max(importances) * 0.01 if importance > 0 else min(importances) * 0.01
                ax.text(importance + offset, i, f'{importance:.3f}', 
                       va='center', fontsize=10)
            
            ax.invert_yaxis()
            plt.tight_layout()
            fig_path = self.output_dir / "figures" / f"{symbol}_shap_importance.png"
            plt.savefig(fig_path, dpi=300, bbox_inches='tight')
            plt.close()
            figures_created.append(str(fig_path))
        
        # 4. Model Performance Metrics
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        test_metrics = results['model_performance']['test_metrics']
        
        # Scatter plot: Actual vs Predicted
        ax1.scatter(y_test.values, predictions, alpha=0.6, color='steelblue')
        min_val = min(min(y_test.values), min(predictions))
        max_val = max(max(y_test.values), max(predictions))
        ax1.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8)
        ax1.set_xlabel('Actual Price ($)')
        ax1.set_ylabel('Predicted Price ($)')
        ax1.set_title('Actual vs Predicted Prices')
        ax1.grid(True, alpha=0.3)
        
        # Residuals histogram
        ax2.hist(residuals, bins=30, alpha=0.7, color='orange', edgecolor='black')
        ax2.set_xlabel('Residuals ($)')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Residuals Distribution')
        ax2.grid(True, alpha=0.3)
        
        # Metrics bar chart
        metrics_names = list(test_metrics.keys())
        metrics_values = list(test_metrics.values())
        ax3.bar(metrics_names, metrics_values, color='lightgreen', alpha=0.8)
        ax3.set_title('Model Performance Metrics')
        ax3.set_ylabel('Score')
        plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45)
        ax3.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for i, (name, value) in enumerate(zip(metrics_names, metrics_values)):
            ax3.text(i, value + max(metrics_values) * 0.01, f'{value:.4f}', 
                    ha='center', va='bottom')
        
        # Time series of residuals
        ax4.plot(y_test.index, residuals, color='red', alpha=0.7)
        ax4.axhline(y=0, color='black', linestyle='-', alpha=0.5)
        ax4.set_title('Residuals Over Time')
        ax4.set_xlabel('Date')
        ax4.set_ylabel('Residual ($)')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        fig_path = self.output_dir / "figures" / f"{symbol}_performance_analysis.png"
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close()
        figures_created.append(str(fig_path))
        
        logger.info(f"Created {len(figures_created)} figures for {symbol}")
        return figures_created
    
    def save_metrics_report(self, symbol: str, results: Dict[str, Any]) -> str:
        """Save detailed metrics report for the paper."""
        report = {
            'stock_symbol': symbol,
            'analysis_timestamp': datetime.now().isoformat(),
            'dataset_info': results['data_info'],
            'model_performance': {
                'training_metrics': results['model_performance']['train_metrics'],
                'testing_metrics': results['model_performance']['test_metrics']
            },
            'feature_analysis': {
                'total_features': len(results['model_performance']['feature_importance']),
                'top_10_features': dict(list(results['model_performance']['feature_importance'].items())[:10]),
                'top_10_shap_features': dict(list(results['explanations']['shap_importance'].items())[:10])
            },
            'computational_metrics': {
                'analysis_time_seconds': results['analysis_time'],
                'training_data_size': results['data_info']['recent_records'] * 0.8,
                'testing_data_size': results['data_info']['recent_records'] * 0.2
            }
        }
        
        # Save as JSON
        report_path = self.output_dir / "metrics" / f"{symbol}_metrics_report.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        logger.info(f"Metrics report saved: {report_path}")
        return str(report_path)
    
    def run_paper_experiment(self, symbols: List[str]) -> Dict[str, Any]:
        """Run the complete paper experiment."""
        logger.info(f"Starting paper experiment with {len(symbols)} stocks")
        print(f"\n🔬 PAPER RESEARCH EXPERIMENT")
        print(f"{'='*60}")
        print(f"Analyzing {len(symbols)} stocks for research paper")
        print(f"Output directory: {self.output_dir}")
        print(f"{'='*60}")
        
        experiment_start = time.time()
        successful_analyses = 0
        
        for i, symbol in enumerate(symbols, 1):
            try:
                print(f"\n📊 [{i}/{len(symbols)}] Analyzing {symbol.upper()}")
                print("-" * 40)
                
                # Analyze stock
                results = self.analyze_stock(symbol)
                if results is None:
                    continue
                
                # Create visualizations
                figures = self.create_paper_visualizations(results)
                results['figures_created'] = figures
                
                # Save metrics report
                report_path = self.save_metrics_report(symbol, results)
                results['metrics_report'] = report_path
                
                # Store results
                self.results['stocks_analyzed'][symbol] = results
                successful_analyses += 1
                
                # Print summary
                test_metrics = results['model_performance']['test_metrics']
                print(f"✅ Analysis completed:")
                print(f"   RMSE: {test_metrics.get('rmse', 'N/A'):.4f}")
                print(f"   MAE: {test_metrics.get('mae', 'N/A'):.4f}")
                print(f"   R²: {test_metrics.get('r2_score', 'N/A'):.4f}")
                print(f"   Figures: {len(figures)}")
                print(f"   Time: {results['analysis_time']:.2f}s")
                
            except Exception as e:
                logger.error(f"Failed to analyze {symbol}: {e}")
                print(f"❌ Failed to analyze {symbol}: {e}")
                continue
        
        # Generate comparative analysis
        if successful_analyses > 1:
            self._generate_comparative_analysis()
        
        # Save final experiment results
        experiment_time = time.time() - experiment_start
        self.results['experiment_info']['end_time'] = datetime.now().isoformat()
        self.results['experiment_info']['total_time'] = experiment_time
        self.results['experiment_info']['successful_analyses'] = successful_analyses
        
        # Save complete results
        results_path = self.output_dir / "complete_experiment_results.json"
        with open(results_path, 'w') as f:
            # Create serializable version
            serializable_results = self._make_serializable(self.results)
            json.dump(serializable_results, f, indent=2, default=str)
        
        print(f"\n🎉 EXPERIMENT COMPLETED")
        print(f"{'='*60}")
        print(f"✅ Successfully analyzed: {successful_analyses}/{len(symbols)} stocks")
        print(f"⏱️  Total time: {experiment_time:.2f} seconds")
        print(f"📁 Results saved to: {self.output_dir}")
        print(f"📊 Complete results: {results_path}")
        
        return self.results
    
    def _generate_comparative_analysis(self):
        """Generate comparative analysis across all stocks."""
        logger.info("Generating comparative analysis")
        
        # Collect metrics from all stocks
        all_metrics = {}
        for symbol, results in self.results['stocks_analyzed'].items():
            test_metrics = results['model_performance']['test_metrics']
            all_metrics[symbol] = test_metrics
        
        # Create comparative visualization
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        symbols = list(all_metrics.keys())
        
        # 1. RMSE comparison
        rmse_values = [all_metrics[symbol].get('rmse', 0) for symbol in symbols]
        ax1.bar(symbols, rmse_values, color='lightcoral', alpha=0.8)
        ax1.set_title('RMSE Comparison Across Stocks', fontweight='bold')
        ax1.set_ylabel('RMSE')
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
        ax1.grid(True, alpha=0.3)
        
        # 2. R² comparison
        r2_values = [all_metrics[symbol].get('r2_score', 0) for symbol in symbols]
        ax2.bar(symbols, r2_values, color='lightblue', alpha=0.8)
        ax2.set_title('R² Score Comparison Across Stocks', fontweight='bold')
        ax2.set_ylabel('R² Score')
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
        ax2.grid(True, alpha=0.3)
        
        # 3. MAE comparison
        mae_values = [all_metrics[symbol].get('mae', 0) for symbol in symbols]
        ax3.bar(symbols, mae_values, color='lightgreen', alpha=0.8)
        ax3.set_title('MAE Comparison Across Stocks', fontweight='bold')
        ax3.set_ylabel('MAE')
        plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45)
        ax3.grid(True, alpha=0.3)
        
        # 4. MAPE comparison
        mape_values = [all_metrics[symbol].get('mape', 0) for symbol in symbols]
        ax4.bar(symbols, mape_values, color='gold', alpha=0.8)
        ax4.set_title('MAPE Comparison Across Stocks', fontweight='bold')
        ax4.set_ylabel('MAPE (%)')
        plt.setp(ax4.xaxis.get_majorticklabels(), rotation=45)
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        fig_path = self.output_dir / "figures" / "comparative_analysis.png"
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        # Calculate summary statistics
        self.results['comparative_metrics'] = {
            'average_rmse': np.mean(rmse_values),
            'average_mae': np.mean(mae_values),
            'average_r2': np.mean(r2_values),
            'average_mape': np.mean(mape_values),
            'best_performing_stock': {
                'by_rmse': symbols[np.argmin(rmse_values)],
                'by_r2': symbols[np.argmax(r2_values)]
            }
        }
        
        self.results['paper_figures'].append(str(fig_path))
        logger.info("Comparative analysis completed")
    
    def _make_serializable(self, obj):
        """Convert object to JSON-serializable format."""
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items() 
                   if k not in ['model_object', 'test_data']}  # Exclude non-serializable objects
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        elif hasattr(obj, '__dict__'):
            return str(obj)
        else:
            return obj


def main():
    """Run the paper research experiment."""
    print("🔬 EXPLAINABLE AI STOCK FORECASTING - RESEARCH IMPLEMENTATION")
    print("=" * 80)
    print("This implementation generates paper-quality results using your dataset.")
    print("=" * 80)
    
    # Initialize research system
    research_system = PaperResearchSystem()
    
    # Select stocks for analysis (you can modify this list)
    stocks_to_analyze = [
        'aapl',  # Apple
        'googl', # Google
        'msft',  # Microsoft
        'tsla',  # Tesla
        'amzn',  # Amazon
        'nvda',  # NVIDIA
        'nflx',  # Netflix
        'dis',   # Disney
        'ko'     # Coca-Cola
    ]
    
    # Run the experiment
    results = research_system.run_paper_experiment(stocks_to_analyze)
    
    print(f"\n📋 FINAL SUMMARY")
    print(f"{'='*50}")
    print(f"📊 Stocks analyzed: {len(results['stocks_analyzed'])}")
    print(f"📈 Figures generated: {sum(len(stock['figures_created']) for stock in results['stocks_analyzed'].values())}")
    print(f"📁 Output directory: {research_system.output_dir}")
    
    if 'comparative_metrics' in results:
        comp_metrics = results['comparative_metrics']
        print(f"\n📊 AVERAGE PERFORMANCE METRICS:")
        print(f"   Average RMSE: {comp_metrics['average_rmse']:.4f}")
        print(f"   Average MAE: {comp_metrics['average_mae']:.4f}")
        print(f"   Average R²: {comp_metrics['average_r2']:.4f}")
        print(f"   Average MAPE: {comp_metrics['average_mape']:.4f}%")
        print(f"   Best stock (R²): {comp_metrics['best_performing_stock']['by_r2']}")
    
    print(f"\n✅ Research implementation completed successfully!")
    print(f"📁 Check '{research_system.output_dir}' for all results, figures, and metrics.")


if __name__ == "__main__":
    main()