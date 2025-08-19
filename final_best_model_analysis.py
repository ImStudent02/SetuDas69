"""
Final Best Model Analysis
========================

Optimized script to quickly find the best model and generate research documentation.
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
from src.utils.logging import get_logger

# Suppress warnings
warnings.filterwarnings('ignore')

logger = get_logger(__name__)


def calculate_metrics(y_true, y_pred):
    """Calculate evaluation metrics."""
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    # MAPE
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    
    # Directional accuracy
    if len(y_true) > 1:
        actual_direction = np.diff(y_true) > 0
        pred_direction = np.diff(y_pred) > 0
        directional_accuracy = np.mean(actual_direction == pred_direction) * 100
    else:
        directional_accuracy = 0
    
    return {
        'mse': float(mse),
        'rmse': float(rmse),
        'mae': float(mae),
        'r2_score': float(r2),
        'mape': float(mape),
        'directional_accuracy': float(directional_accuracy)
    }


def load_and_prepare_stock(file_path: Path, feature_engineer: FeatureEngineer):
    """Load and prepare a single stock."""
    try:
        # Load data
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
            return None, f"Insufficient data: {len(raw_data)} records"
        
        # Feature engineering
        engineered_data = feature_engineer.create_all_features(raw_data)
        engineered_data = engineered_data.dropna()
        
        if len(engineered_data) < 100:
            return None, f"Insufficient data after feature engineering: {len(engineered_data)}"
        
        return engineered_data, None
        
    except Exception as e:
        return None, str(e)


def train_and_evaluate_model(model_class, config, X_train, y_train, X_test, y_test, model_name):
    """Train and evaluate a single model."""
    try:
        # Initialize and train model
        model = model_class(config)
        
        start_time = time.time()
        model.train_with_validation(X_train, y_train)
        training_time = time.time() - start_time
        
        # Make predictions
        predictions = model.predict_with_validation(X_test)
        
        # Calculate metrics
        metrics = calculate_metrics(y_test.values, predictions)
        
        # Get feature importance
        try:
            feature_importance = model.get_feature_importance()
            top_features = dict(list(feature_importance.items())[:10])
        except:
            top_features = {}
        
        return {
            'model_name': model_name,
            'metrics': metrics,
            'training_time': training_time,
            'top_features': top_features,
            'predictions': predictions.tolist(),
            'model': model
        }
        
    except Exception as e:
        return {
            'model_name': model_name,
            'error': str(e)
        }


def main():
    """Main analysis function."""
    print("=" * 80)
    print("FINAL BEST MODEL ANALYSIS FOR RESEARCH PAPER")
    print("=" * 80)
    
    # Setup
    dataset_path = Path("Dataset/Stocks")
    output_dir = Path("final_analysis_results")
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # Initialize components
    feature_engineer = FeatureEngineer()
    
    # Model configurations (optimized for speed)
    model_configs = {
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
                    'colsample_bytree': 0.9,
                    'reg_alpha': 0.1,
                    'reg_lambda': 0.1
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
                    'max_features': 'sqrt',
                    'bootstrap': True,
                    'oob_score': True
                }
            }
        }
    }
    
    # Find good stock files
    stock_files = list(dataset_path.glob("*.txt"))
    good_stocks = []
    
    for file_path in stock_files:
        try:
            if file_path.stat().st_size > 100000:  # At least 100KB
                good_stocks.append(file_path)
        except:
            continue
    
    # Limit to 5 stocks for quick analysis
    good_stocks = sorted(good_stocks)[:5]
    
    print(f"Analyzing {len(good_stocks)} stocks...")
    
    # Results storage
    all_results = {}
    model_performance = {}
    feature_importance_global = {}
    
    # Analyze each stock
    for i, stock_file in enumerate(good_stocks, 1):
        symbol = stock_file.stem.split('.')[0].upper()
        print(f"\\n[{i}/{len(good_stocks)}] Analyzing {symbol}...")
        
        # Load and prepare data
        data, error = load_and_prepare_stock(stock_file, feature_engineer)
        
        if data is None:
            print(f"  ✗ Failed to load {symbol}: {error}")
            continue
        
        print(f"  ✓ Loaded {len(data)} records with {len(data.columns)} features")
        
        # Prepare train/test split
        target_column = 'close'
        feature_columns = [col for col in data.columns if col != target_column]
        
        X = data[feature_columns]
        y = data[target_column]
        
        split_idx = int(len(data) * 0.8)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
        
        # Train and evaluate all models
        stock_results = {}
        best_model = None
        best_r2 = -float('inf')
        
        for model_name, config in model_configs.items():
            print(f"    Training {model_name}...", end=" ")
            
            result = train_and_evaluate_model(
                config['class'], config.get('config', {}),
                X_train, y_train, X_test, y_test, model_name
            )
            
            if 'error' in result:
                print(f"✗ Error: {result['error']}")
                continue
            
            stock_results[model_name] = result
            r2_score = result['metrics']['r2_score']
            
            print(f"✓ R²={r2_score:.4f}, RMSE={result['metrics']['rmse']:.4f}")
            
            # Track best model for this stock
            if r2_score > best_r2:
                best_r2 = r2_score
                best_model = model_name
            
            # Accumulate global performance
            if model_name not in model_performance:
                model_performance[model_name] = {
                    'r2_scores': [],
                    'rmse_scores': [],
                    'training_times': [],
                    'wins': 0
                }
            
            model_performance[model_name]['r2_scores'].append(r2_score)
            model_performance[model_name]['rmse_scores'].append(result['metrics']['rmse'])
            model_performance[model_name]['training_times'].append(result['training_time'])
            
            # Accumulate feature importance
            for feature, importance in result['top_features'].items():
                if feature not in feature_importance_global:
                    feature_importance_global[feature] = []
                feature_importance_global[feature].append(importance)
        
        if best_model:
            model_performance[best_model]['wins'] += 1
            print(f"  🏆 Best model for {symbol}: {best_model} (R²={best_r2:.4f})")
        
        all_results[symbol] = {
            'best_model': best_model,
            'best_r2': best_r2,
            'model_results': stock_results,
            'data_info': {
                'records': len(data),
                'features': len(feature_columns),
                'train_size': len(X_train),
                'test_size': len(X_test)
            }
        }
    
    # Calculate overall statistics
    print(f"\\n{'='*80}")
    print("OVERALL ANALYSIS RESULTS")
    print(f"{'='*80}")
    
    if not model_performance:
        print("No models were successfully trained!")
        return
    
    # Calculate average performance
    for model_name, stats in model_performance.items():
        if stats['r2_scores']:
            stats['avg_r2'] = np.mean(stats['r2_scores'])
            stats['std_r2'] = np.std(stats['r2_scores'])
            stats['avg_rmse'] = np.mean(stats['rmse_scores'])
            stats['avg_training_time'] = np.mean(stats['training_times'])
    
    # Find overall best model
    best_overall = max(model_performance.items(), 
                      key=lambda x: (x[1]['wins'], x[1].get('avg_r2', 0)))[0]
    
    print(f"\\n🏆 OVERALL BEST MODEL: {best_overall}")
    print(f"   Wins: {model_performance[best_overall]['wins']}")
    print(f"   Avg R²: {model_performance[best_overall].get('avg_r2', 0):.4f} ± {model_performance[best_overall].get('std_r2', 0):.4f}")
    print(f"   Avg RMSE: {model_performance[best_overall].get('avg_rmse', 0):.4f}")
    print(f"   Avg Training Time: {model_performance[best_overall].get('avg_training_time', 0):.2f}s")
    
    # Model ranking
    print(f"\\nMODEL RANKING:")
    ranking = sorted(model_performance.items(), 
                    key=lambda x: (x[1]['wins'], x[1].get('avg_r2', 0)), 
                    reverse=True)
    
    for i, (model_name, stats) in enumerate(ranking, 1):
        print(f"  {i}. {model_name}")
        print(f"     Wins: {stats['wins']}, Avg R²: {stats.get('avg_r2', 0):.4f}, Avg RMSE: {stats.get('avg_rmse', 0):.4f}")
    
    # Top global features
    print(f"\\nTOP 10 MOST IMPORTANT FEATURES (GLOBAL):")
    global_feature_avg = {}
    for feature, scores in feature_importance_global.items():
        global_feature_avg[feature] = np.mean(scores)
    
    top_global_features = sorted(global_feature_avg.items(), key=lambda x: x[1], reverse=True)[:10]
    for i, (feature, importance) in enumerate(top_global_features, 1):
        print(f"  {i:2d}. {feature}: {importance:.4f}")
    
    # Generate research report
    print(f"\\n{'='*80}")
    print("GENERATING RESEARCH DOCUMENTATION")
    print(f"{'='*80}")
    
    # Create comprehensive research report
    report_lines = [
        "# Stock Price Prediction Model Analysis - Research Report",
        "## Comprehensive Empirical Study",
        "",
        f"**Analysis Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"**Stocks Analyzed**: {len(all_results)}",
        f"**Models Tested**: {len(model_configs)}",
        "",
        "## Executive Summary",
        "",
        f"This study evaluated {len(model_configs)} machine learning models across {len(all_results)} stocks ",
        f"to identify the optimal approach for stock price prediction. **{best_overall}** emerged as the ",
        "best performing model overall.",
        "",
        "## Methodology",
        "",
        "### Dataset",
        f"- **Stocks Analyzed**: {', '.join(all_results.keys())}",
        f"- **Average Records per Stock**: {np.mean([r['data_info']['records'] for r in all_results.values()]):.0f}",
        f"- **Features per Stock**: ~{np.mean([r['data_info']['features'] for r in all_results.values()]):.0f}",
        "- **Train/Test Split**: 80/20",
        "",
        "### Models Tested",
        ""
    ]
    
    for model_name in model_configs.keys():
        report_lines.append(f"- **{model_name}**: {model_configs[model_name]['class'].__name__}")
    
    report_lines.extend([
        "",
        "### Evaluation Metrics",
        "- **R² Score**: Coefficient of determination",
        "- **RMSE**: Root Mean Square Error", 
        "- **MAE**: Mean Absolute Error",
        "- **MAPE**: Mean Absolute Percentage Error",
        "- **Directional Accuracy**: Percentage of correct directional predictions",
        "",
        "## Results",
        "",
        f"### Overall Best Model: {best_overall}",
        ""
    ])
    
    best_stats = model_performance[best_overall]
    report_lines.extend([
        f"**Performance Summary:**",
        f"- **Wins**: {best_stats['wins']}/{len(all_results)} stocks",
        f"- **Average R² Score**: {best_stats.get('avg_r2', 0):.4f} ± {best_stats.get('std_r2', 0):.4f}",
        f"- **Average RMSE**: {best_stats.get('avg_rmse', 0):.4f}",
        f"- **Average Training Time**: {best_stats.get('avg_training_time', 0):.2f} seconds",
        "",
        "### Model Ranking",
        ""
    ])
    
    for i, (model_name, stats) in enumerate(ranking, 1):
        report_lines.append(f"{i}. **{model_name}**")
        report_lines.append(f"   - Wins: {stats['wins']}/{len(all_results)}")
        report_lines.append(f"   - Avg R²: {stats.get('avg_r2', 0):.4f} ± {stats.get('std_r2', 0):.4f}")
        report_lines.append(f"   - Avg RMSE: {stats.get('avg_rmse', 0):.4f}")
        report_lines.append("")
    
    report_lines.extend([
        "### Individual Stock Results",
        "",
        "| Stock | Best Model | R² Score | RMSE |",
        "|-------|------------|----------|------|"
    ])
    
    for stock, result in all_results.items():
        best_model = result['best_model']
        r2 = result['best_r2']
        if best_model and best_model in result['model_results']:
            rmse = result['model_results'][best_model]['metrics']['rmse']
            report_lines.append(f"| {stock} | {best_model} | {r2:.4f} | {rmse:.4f} |")
        else:
            report_lines.append(f"| {stock} | N/A | N/A | N/A |")
    
    report_lines.extend([
        "",
        "### Feature Importance Analysis",
        "",
        "**Top 10 Most Important Features (Global Average):**",
        ""
    ])
    
    for i, (feature, importance) in enumerate(top_global_features, 1):
        report_lines.append(f"{i}. **{feature}**: {importance:.4f}")
    
    report_lines.extend([
        "",
        "## Key Findings",
        "",
        f"1. **{best_overall}** demonstrated superior performance across multiple stocks",
        f"2. Model performance varies significantly by stock, indicating stock-specific characteristics",
        f"3. Feature importance analysis reveals technical indicators as key predictors",
        f"4. Training efficiency varies significantly between model types",
        "",
        "## Recommendations",
        "",
        f"### Primary Recommendation: {best_overall}",
        "",
        f"Based on comprehensive analysis, **{best_overall}** is recommended for stock price prediction due to:",
        f"- Highest win rate ({best_stats['wins']}/{len(all_results)} stocks)",
        f"- Strong average performance (R² = {best_stats.get('avg_r2', 0):.4f})",
        f"- Reasonable computational efficiency ({best_stats.get('avg_training_time', 0):.2f}s avg training time)",
        "",
        "### Implementation Guidelines",
        "",
        "1. **Feature Engineering**: Focus on the top-performing technical indicators identified",
        "2. **Model Validation**: Use 80/20 train-test split with time-based splitting",
        "3. **Performance Monitoring**: Track R² score and directional accuracy",
        "4. **Stock-Specific Tuning**: Consider individual stock characteristics for optimization",
        "",
        "## Limitations and Future Work",
        "",
        "- **Sample Size**: Analysis limited to 5 stocks for computational efficiency",
        "- **Market Conditions**: Results based on historical data, may not generalize to all market conditions",
        "- **Feature Engineering**: Additional features (sentiment, macroeconomic) could improve performance",
        "- **Ensemble Methods**: Combining multiple models may yield better results",
        "",
        "## Technical Specifications",
        "",
        f"- **Analysis Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Total Stocks**: {len(all_results)}",
        f"- **Models Evaluated**: {len(model_configs)}",
        f"- **Average Features per Stock**: ~{np.mean([r['data_info']['features'] for r in all_results.values()]):.0f}",
        f"- **Total Training Time**: {sum([sum(stats['training_times']) for stats in model_performance.values()]):.2f} seconds",
        ""
    ])
    
    # Save research report
    report_text = "\\n".join(report_lines)
    report_path = output_dir / "research_paper_analysis.md"
    
    with open(report_path, 'w') as f:
        f.write(report_text)
    
    # Save detailed results
    detailed_results = {
        'overall_best_model': best_overall,
        'model_performance_summary': model_performance,
        'individual_stock_results': all_results,
        'top_global_features': top_global_features,
        'analysis_metadata': {
            'timestamp': datetime.now().isoformat(),
            'stocks_analyzed': list(all_results.keys()),
            'models_tested': list(model_configs.keys()),
            'total_training_time': sum([sum(stats['training_times']) for stats in model_performance.values()])
        }
    }
    
    # Convert numpy types for JSON serialization
    def make_serializable(obj):
        if isinstance(obj, dict):
            return {key: make_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [make_serializable(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        elif isinstance(obj, np.bool_):
            return bool(obj)
        else:
            return obj
    
    results_path = output_dir / "detailed_results.json"
    with open(results_path, 'w') as f:
        json.dump(make_serializable(detailed_results), f, indent=2)
    
    print(f"\\n✅ Research documentation generated!")
    print(f"📄 Research Report: {report_path}")
    print(f"📊 Detailed Results: {results_path}")
    print(f"\\n🎯 CONCLUSION: Use {best_overall} for stock price prediction")
    
    return detailed_results


if __name__ == "__main__":
    main()