"""Research-Grade XAI Stock Forecasting System

A comprehensive implementation with detailed logging, visualizations, and analysis
suitable for research publications and academic work.
"""

import sys
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
import json
import time
from pathlib import Path
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append('src')

from data.csv_loader import CSVDataLoader
from data.feature_engineering import FeatureEngineer
from models.xgboost_trainer import XGBoostTrainer
from explanations.shap_explainer import SHAPExplainer
from visualization.base import PlotGenerator
from visualization.time_series import TimeSeriesPlotter
from visualization.explanations import ExplanationPlotter
from visualization.dashboards import DashboardGenerator
from utils.logging import setup_logging
from utils.exceptions import DataLoadingError, ModelTrainingError, ExplanationError

# Set up comprehensive logging
logger = setup_logging(level="INFO", log_file="logs/research_experiment.log")


class ResearchExperiment:
    """Research-grade experiment runner with comprehensive logging and analysis."""
    
    def __init__(self, experiment_name: str, output_dir: str = "research_output"):
        self.experiment_name = experiment_name
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories
        (self.output_dir / "plots").mkdir(exist_ok=True)
        (self.output_dir / "models").mkdir(exist_ok=True)
        (self.output_dir / "data").mkdir(exist_ok=True)
        (self.output_dir / "logs").mkdir(exist_ok=True)
        
        self.results = {
            'experiment_name': experiment_name,
            'start_time': datetime.now().isoformat(),
            'data_info': {},
            'model_performance': {},
            'explanation_results': {},
            'feature_analysis': {},
            'visualizations': []
        }
        
        # Initialize components
        self.data_loader = CSVDataLoader()
        self.feature_engineer = FeatureEngineer()
        self.plot_generator = PlotGenerator()
        self.ts_plotter = TimeSeriesPlotter()
        self.exp_plotter = ExplanationPlotter()
        
        logger.info(f"Initialized research experiment: {experiment_name}")
    
    def run_comprehensive_analysis(self, symbols: list, 
                                 analysis_period_days: int = 730,
                                 test_split: float = 0.2):
        """Run comprehensive analysis on multiple stocks.
        
        Args:
            symbols: List of stock symbols to analyze
            analysis_period_days: Number of days of historical data to use
            test_split: Fraction of data to use for testing
        """
        logger.info(f"Starting comprehensive analysis for symbols: {symbols}")
        
        for symbol in symbols:
            try:
                print(f"\n{'='*80}")
                print(f"🔬 RESEARCH ANALYSIS: {symbol}")
                print(f"{'='*80}")
                
                # Run single stock analysis
                stock_results = self._analyze_single_stock(
                    symbol, analysis_period_days, test_split
                )
                
                # Store results
                self.results[f'{symbol}_analysis'] = stock_results
                
                print(f"✅ Completed analysis for {symbol}")
                
            except Exception as e:
                logger.error(f"Analysis failed for {symbol}: {e}")
                print(f"❌ Analysis failed for {symbol}: {e}")
                continue
        
        # Generate comparative analysis
        self._generate_comparative_analysis(symbols)
        
        # Save final results
        self._save_experiment_results()
        
        print(f"\n🎉 Research experiment '{self.experiment_name}' completed!")
        print(f"📁 Results saved to: {self.output_dir}")
    
    def _analyze_single_stock(self, symbol: str, 
                            analysis_period_days: int, 
                            test_split: float) -> dict:
        """Analyze a single stock with comprehensive logging."""
        stock_results = {
            'symbol': symbol,
            'analysis_start': datetime.now().isoformat()
        }
        
        stock_start_time = time.time()
        
        # 1. Data Loading and Exploration
        print(f"\n📊 Phase 1: Data Loading and Exploration")
        print("-" * 50)
        
        try:
            # For demo purposes, create mock data since we don't have real data files
            print(f"📅 Creating mock data for {symbol}")
            data = self._create_mock_stock_data(symbol, analysis_period_days)
            
            stock_results['data_info'] = {
                'total_records': len(data),
                'date_range': {
                    'start': str(data.index.min()),
                    'end': str(data.index.max())
                },
                'price_range': {
                    'min': float(data['close'].min()),
                    'max': float(data['close'].max()),
                    'mean': float(data['close'].mean()),
                    'std': float(data['close'].std())
                }
            }
            
            print(f"✅ Loaded {len(data)} records")
            print(f"💰 Price range: ${data['close'].min():.2f} - ${data['close'].max():.2f}")
            print(f"📈 Mean price: ${data['close'].mean():.2f} ± ${data['close'].std():.2f}")
            
        except Exception as e:
            logger.error(f"Data loading failed for {symbol}: {e}")
            raise DataLoadingError(f"Data loading failed: {e}")
        
        # 2. Feature Engineering
        print(f"\n🔧 Phase 2: Feature Engineering")
        print("-" * 50)
        
        start_time = time.time()
        
        # Configure feature engineering
        feature_config = {
            'technical_indicators': True,
            'lag_features': True,
            'rolling_features': True,
            'lag_periods': [1, 2, 3, 5, 10],
            'rolling_windows': [5, 10, 20, 50]
        }
        
        engineered_data = self.feature_engineer.create_features(data, feature_config)
        feature_time = time.time() - start_time
        
        stock_results['feature_engineering'] = {
            'original_features': len(data.columns),
            'engineered_features': len(engineered_data.columns),
            'processing_time': feature_time
        }
        
        print(f"✅ Feature engineering completed: {len(data.columns)} → {len(engineered_data.columns)} features")
        print(f"⏱️  Processing time: {feature_time:.2f}s")
        
        # 3. Model Training and Evaluation
        print(f"\n🤖 Phase 3: Model Training and Evaluation")
        print("-" * 50)
        
        # Prepare data for training
        feature_columns = [col for col in engineered_data.columns if col != 'close']
        X = engineered_data[feature_columns]
        y = engineered_data['close']
        
        # Split data
        split_idx = int(len(X) * (1 - test_split))
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
        
        print(f"📊 Training set: {len(X_train)} samples")
        print(f"📊 Test set: {len(X_test)} samples")
        
        # Initialize and train model
        trainer = XGBoostTrainer()
        
        training_start = time.time()
        trainer.train(X_train, y_train)
        training_time = time.time() - training_start
        
        # Make predictions
        train_predictions = trainer.predict(X_train)
        test_predictions = trainer.predict(X_test)
        
        # Evaluate model
        train_metrics = trainer.evaluate(y_train, train_predictions)
        test_metrics = trainer.evaluate(y_test, test_predictions)
        
        stock_results['model_performance'] = {
            'training_time': training_time,
            'train_metrics': train_metrics,
            'test_metrics': test_metrics,
            'feature_importance': trainer.get_feature_importance()
        }
        
        print(f"✅ Model training completed")
        print(f"📈 Training RMSE: {train_metrics.get('rmse', 'N/A'):.4f}")
        print(f"📈 Test RMSE: {test_metrics.get('rmse', 'N/A'):.4f}")
        print(f"📈 Test R²: {test_metrics.get('r2_score', 'N/A'):.4f}")
        print(f"⏱️  Training time: {training_time:.2f}s")
        
        # 4. Explanation Generation
        print(f"\n🔍 Phase 4: Explanation Generation")
        print("-" * 50)
        
        # Initialize explainer
        explainer = SHAPExplainer()
        
        explanation_start = time.time()
        
        # Generate global explanations
        global_explanation = explainer.explain_global(trainer.model, X_test.sample(min(500, len(X_test))))
        
        # Generate local explanations for recent predictions
        sample_size = min(50, len(X_test))
        local_explanations = []
        
        for i in range(sample_size):
            local_exp = explainer.explain_prediction(
                trainer.model,
                X_test.iloc[i:i+1],
                feature_names=feature_columns
            )
            local_explanations.append(local_exp)
        
        explanation_time = time.time() - explanation_start
        
        stock_results['explanations'] = {
            'global_explanation': global_explanation,
            'local_explanations': local_explanations,
            'explanation_time': explanation_time,
            'top_features': list(global_explanation.get('feature_importance', {}).keys())[:10]
        }
        
        print(f"✅ Explanation generation completed")
        print(f"🔍 Global explanations: Generated")
        print(f"🔍 Local explanations: {len(local_explanations)} samples")
        print(f"⏱️  Explanation time: {explanation_time:.2f}s")
        
        # Display top features
        if 'feature_importance' in global_explanation:
            top_features = list(global_explanation['feature_importance'].items())[:5]
            print(f"\n🏆 Top 5 Most Important Features:")
            for i, (feature, importance) in enumerate(top_features, 1):
                print(f"  {i}. {feature}: {importance:.4f}")
        
        # 5. Visualization Generation
        print(f"\n📊 Phase 5: Visualization Generation")
        print("-" * 50)
        
        viz_start = time.time()
        
        # Create visualizations
        viz_results = self._create_comprehensive_visualizations(
            symbol, data, engineered_data, 
            test_predictions, y_test,
            train_metrics, test_metrics,
            global_explanation, local_explanations
        )
        
        viz_time = time.time() - viz_start
        
        stock_results['visualizations'] = {
            'generated_plots': viz_results,
            'visualization_time': viz_time
        }
        
        print(f"✅ Visualization generation completed")
        print(f"📈 Generated {len(viz_results)} visualizations")
        print(f"⏱️  Visualization time: {viz_time:.2f}s")
        
        # Calculate total time for this stock
        total_stock_time = time.time() - stock_start_time
        stock_results['total_analysis_time'] = total_stock_time
        
        print(f"\n⏱️  Total analysis time for {symbol}: {total_stock_time:.2f}s")
        
        return stock_results
    
    def _create_mock_stock_data(self, symbol: str, days: int) -> pd.DataFrame:
        """Create mock stock data for demonstration."""
        # Create date range
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        dates = pd.date_range(start=start_date, end=end_date, freq='D')
        
        # Generate realistic stock price data
        np.random.seed(hash(symbol) % 2**32)  # Consistent seed per symbol
        
        # Base price varies by symbol
        base_prices = {'AAPL': 150, 'GOOGL': 2500, 'MSFT': 300, 'TSLA': 200}
        base_price = base_prices.get(symbol, 100)
        
        # Generate price series with trend and volatility
        returns = np.random.normal(0.0005, 0.02, len(dates))  # Daily returns
        prices = [base_price]
        
        for ret in returns[1:]:
            new_price = prices[-1] * (1 + ret)
            prices.append(max(new_price, 1))  # Ensure positive prices
        
        # Create OHLCV data
        data = pd.DataFrame(index=dates)
        data['close'] = prices
        
        # Generate OHLC from close prices
        data['open'] = data['close'].shift(1) * (1 + np.random.normal(0, 0.005, len(data)))
        data['high'] = np.maximum(data['open'], data['close']) * (1 + np.abs(np.random.normal(0, 0.01, len(data))))
        data['low'] = np.minimum(data['open'], data['close']) * (1 - np.abs(np.random.normal(0, 0.01, len(data))))
        data['volume'] = np.random.lognormal(15, 0.5, len(data)).astype(int)
        
        # Fill NaN values
        data = data.fillna(method='bfill')
        
        return data
    
    def _create_comprehensive_visualizations(self, symbol, raw_data, engineered_data, 
                                           predictions, actual, train_metrics, test_metrics,
                                           global_explanation, local_explanations):
        """Create comprehensive visualizations for research analysis."""
        viz_results = []
        
        try:
            # 1. Time Series Analysis Plot
            ts_fig = self.ts_plotter.create_prediction_analysis_plot(
                raw_data, predictions, 
                title=f"{symbol} - Prediction Analysis"
            )
            
            ts_filename = self.output_dir / "plots" / f"{symbol}_prediction_analysis.png"
            self.plot_generator.export_plot(ts_fig, str(ts_filename))
            viz_results.append(str(ts_filename))
            
            # 2. Feature Importance Plot
            if 'feature_importance' in global_explanation:
                importance_fig = self.plot_generator.create_feature_importance_plot(
                    global_explanation['feature_importance'],
                    title=f"{symbol} - Feature Importance"
                )
                
                importance_filename = self.output_dir / "plots" / f"{symbol}_feature_importance.png"
                self.plot_generator.export_plot(importance_fig, str(importance_filename))
                viz_results.append(str(importance_filename))
            
            # 3. Model Performance Metrics
            combined_metrics = {**train_metrics, **{f"test_{k}": v for k, v in test_metrics.items()}}
            metrics_fig = self.plot_generator.create_performance_metrics_plot(combined_metrics)
            
            metrics_filename = self.output_dir / "plots" / f"{symbol}_performance_metrics.png"
            self.plot_generator.export_plot(metrics_fig, str(metrics_filename))
            viz_results.append(str(metrics_filename))
            
            # 4. Residuals Analysis
            residuals_fig = self.plot_generator.create_residuals_plot(actual.values, predictions)
            
            residuals_filename = self.output_dir / "plots" / f"{symbol}_residuals_analysis.png"
            self.plot_generator.export_plot(residuals_fig, str(residuals_filename))
            viz_results.append(str(residuals_filename))
            
            # 5. SHAP Summary Plot
            if 'shap_values' in global_explanation and 'feature_data' in global_explanation:
                shap_fig = self.exp_plotter.create_shap_summary_plot(
                    global_explanation['shap_values'],
                    global_explanation['feature_data'],
                    title=f"{symbol} - SHAP Analysis"
                )
                
                shap_filename = self.output_dir / "plots" / f"{symbol}_shap_summary.png"
                self.plot_generator.export_plot(shap_fig, str(shap_filename))
                viz_results.append(str(shap_filename))
            
            # 6. Technical Indicators Plot (if available)
            if len(engineered_data.columns) > 10:  # Has technical indicators
                # Create a subset of technical indicators
                tech_indicators = {}
                for col in engineered_data.columns:
                    if any(indicator in col.lower() for indicator in ['sma', 'ema', 'rsi', 'macd']):
                        tech_indicators[col] = engineered_data[col]
                
                if tech_indicators:
                    tech_fig = self.ts_plotter.create_technical_indicators_plot(
                        raw_data, tech_indicators,
                        title=f"{symbol} - Technical Indicators"
                    )
                    
                    tech_filename = self.output_dir / "plots" / f"{symbol}_technical_indicators.png"
                    self.plot_generator.export_plot(tech_fig, str(tech_filename))
                    viz_results.append(str(tech_filename))
            
            return viz_results
            
        except Exception as e:
            logger.error(f"Visualization creation failed for {symbol}: {e}")
            return viz_results
    
    def _generate_comparative_analysis(self, symbols):
        """Generate comparative analysis across all analyzed stocks."""
        try:
            print(f"\n🔬 Generating Comparative Analysis")
            print("=" * 50)
            
            # Collect data for comparison
            stock_data = {}
            model_results = {}
            explanation_results = {}
            
            for symbol in symbols:
                if f'{symbol}_analysis' in self.results:
                    analysis = self.results[f'{symbol}_analysis']
                    
                    # Extract data for comparison
                    if 'data_info' in analysis:
                        stock_data[symbol] = analysis['data_info']
                    
                    if 'model_performance' in analysis:
                        model_results[symbol] = analysis['model_performance']
                    
                    if 'explanations' in analysis:
                        explanation_results[symbol] = analysis['explanations']
            
            # Generate comparative dashboards
            if len(stock_data) > 1:
                # Multi-stock comparison dashboard
                dashboard_generator = DashboardGenerator()
                
                # Create model performance comparison
                if model_results:
                    comparison_fig = dashboard_generator.create_model_performance_dashboard(
                        model_results, "Multi-Stock Model Performance Comparison"
                    )
                    
                    comparison_filename = self.output_dir / "plots" / "multi_stock_comparison.png"
                    dashboard_generator.export_dashboard(comparison_fig, str(comparison_filename))
                    
                    print(f"✅ Multi-stock comparison dashboard created")
                
                # Create explanation comparison
                if explanation_results:
                    explanation_comparison_fig = dashboard_generator.create_explanation_comparison_dashboard(
                        explanation_results, "Multi-Stock Explanation Analysis"
                    )
                    
                    explanation_comparison_filename = self.output_dir / "plots" / "explanation_comparison.png"
                    dashboard_generator.export_dashboard(explanation_comparison_fig, str(explanation_comparison_filename))
                    
                    print(f"✅ Explanation comparison dashboard created")
            
            # Generate summary statistics
            self._generate_summary_statistics(symbols)
            
        except Exception as e:
            logger.error(f"Comparative analysis failed: {e}")
            print(f"⚠️  Comparative analysis failed: {e}")
    
    def _generate_summary_statistics(self, symbols):
        """Generate summary statistics across all stocks."""
        try:
            summary_stats = {
                'total_symbols': len(symbols),
                'successful_analyses': 0,
                'average_performance': {},
                'best_performing_stock': None,
                'most_important_features': {},
                'total_processing_time': 0
            }
            
            # Collect metrics
            all_metrics = []
            all_features = {}
            
            for symbol in symbols:
                if f'{symbol}_analysis' in self.results:
                    analysis = self.results[f'{symbol}_analysis']
                    summary_stats['successful_analyses'] += 1
                    
                    # Collect performance metrics
                    if 'model_performance' in analysis and 'test_metrics' in analysis['model_performance']:
                        metrics = analysis['model_performance']['test_metrics']
                        all_metrics.append((symbol, metrics))
                    
                    # Collect feature importance
                    if 'explanations' in analysis and 'global_explanation' in analysis['explanations']:
                        global_exp = analysis['explanations']['global_explanation']
                        if 'feature_importance' in global_exp:
                            for feature, importance in global_exp['feature_importance'].items():
                                if feature not in all_features:
                                    all_features[feature] = []
                                all_features[feature].append(importance)
                    
                    # Add processing time
                    if 'total_analysis_time' in analysis:
                        summary_stats['total_processing_time'] += analysis['total_analysis_time']
            
            # Calculate average performance
            if all_metrics:
                avg_metrics = {}
                for metric_name in ['rmse', 'mae', 'r2_score', 'mape']:
                    values = [metrics.get(metric_name, 0) for _, metrics in all_metrics if metric_name in metrics]
                    if values:
                        avg_metrics[metric_name] = {
                            'mean': np.mean(values),
                            'std': np.std(values),
                            'min': np.min(values),
                            'max': np.max(values)
                        }
                
                summary_stats['average_performance'] = avg_metrics
                
                # Find best performing stock (highest R²)
                if 'r2_score' in avg_metrics:
                    best_stock = max(all_metrics, key=lambda x: x[1].get('r2_score', -1))
                    summary_stats['best_performing_stock'] = {
                        'symbol': best_stock[0],
                        'r2_score': best_stock[1].get('r2_score', 0)
                    }
            
            # Calculate most important features across all stocks
            if all_features:
                feature_avg_importance = {}
                for feature, importances in all_features.items():
                    feature_avg_importance[feature] = np.mean(importances)
                
                # Sort by importance
                sorted_features = sorted(feature_avg_importance.items(), 
                                       key=lambda x: x[1], reverse=True)
                summary_stats['most_important_features'] = dict(sorted_features[:10])
            
            # Save summary statistics
            self.results['summary_statistics'] = summary_stats
            
            # Print summary
            print(f"\n📊 EXPERIMENT SUMMARY")
            print("=" * 50)
            print(f"🎯 Symbols Analyzed: {summary_stats['successful_analyses']}/{summary_stats['total_symbols']}")
            print(f"⏱️  Total Processing Time: {summary_stats['total_processing_time']:.2f}s")
            
            if summary_stats['best_performing_stock']:
                best = summary_stats['best_performing_stock']
                print(f"🏆 Best Performing Stock: {best['symbol']} (R² = {best['r2_score']:.4f})")
            
            if summary_stats['average_performance']:
                avg_perf = summary_stats['average_performance']
                if 'r2_score' in avg_perf:
                    r2_stats = avg_perf['r2_score']
                    print(f"📈 Average R² Score: {r2_stats['mean']:.4f} ± {r2_stats['std']:.4f}")
                
                if 'rmse' in avg_perf:
                    rmse_stats = avg_perf['rmse']
                    print(f"📉 Average RMSE: {rmse_stats['mean']:.4f} ± {rmse_stats['std']:.4f}")
            
            if summary_stats['most_important_features']:
                print(f"\n🔍 Top 5 Most Important Features (Average):")
                top_features = list(summary_stats['most_important_features'].items())[:5]
                for i, (feature, importance) in enumerate(top_features, 1):
                    print(f"  {i}. {feature}: {importance:.4f}")
            
        except Exception as e:
            logger.error(f"Summary statistics generation failed: {e}")
            print(f"⚠️  Summary statistics generation failed: {e}")
    
    def _save_experiment_results(self):
        """Save complete experiment results."""
        try:
            # Save results as JSON
            results_file = self.output_dir / "experiment_results.json"
            
            # Create serializable version
            serializable_results = {}
            for key, value in self.results.items():
                try:
                    # Convert numpy arrays and other non-serializable objects
                    if isinstance(value, dict):
                        serializable_results[key] = self._make_serializable(value)
                    else:
                        serializable_results[key] = value
                except Exception as e:
                    logger.warning(f"Could not serialize {key}: {e}")
                    serializable_results[key] = str(value)
            
            with open(results_file, 'w') as f:
                json.dump(serializable_results, f, indent=2, default=str)
            
            print(f"💾 Experiment results saved to: {results_file}")
            
            # Save detailed results as pickle for later analysis
            import pickle
            pickle_file = self.output_dir / "experiment_results.pkl"
            with open(pickle_file, 'wb') as f:
                pickle.dump(self.results, f)
            
            print(f"💾 Detailed results saved to: {pickle_file}")
            
        except Exception as e:
            logger.error(f"Failed to save experiment results: {e}")
            print(f"⚠️  Failed to save experiment results: {e}")
    
    def _make_serializable(self, obj):
        """Convert object to JSON-serializable format."""
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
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
    """Run the research-grade example."""
    print("🔬 XAI Stock Forecasting Research System")
    print("=" * 80)
    print("This is a comprehensive research-grade implementation with detailed")
    print("logging, visualizations, and analysis suitable for academic work.")
    print("=" * 80)
    
    # Initialize experiment
    experiment = ResearchExperiment(
        experiment_name="comprehensive_xai_stock_analysis",
        output_dir="research_output"
    )
    
    # Define stocks to analyze
    symbols = ['AAPL', 'GOOGL', 'MSFT', 'TSLA']
    
    # Run comprehensive analysis
    experiment.run_comprehensive_analysis(
        symbols=symbols,
        analysis_period_days=730,  # 2 years of data
        test_split=0.2
    )
    
    print("\n🎉 Research experiment completed successfully!")
    print("📁 Check the 'research_output' directory for all results and visualizations.")


if __name__ == "__main__":
    main()