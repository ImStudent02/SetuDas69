"""
Complete example of XAI Stock Forecasting system using local dataset.
This script demonstrates the full pipeline using the Dataset/Stocks folder.
"""

import sys
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append('src')

from data.csv_loader import CSVDataLoader
from data.feature_engineering import FeatureEngineer
from models.xgboost_trainer import XGBoostTrainer
from utils.logging import setup_logging
from utils.exceptions import DataLoadingError, ModelTrainingError

# Set up logging
logger = setup_logging(level="INFO")


def main():
    """Main execution function."""
    try:
        print("🚀 Starting XAI Stock Forecasting with Local Dataset")
        print("=" * 60)
        
        # Step 1: Initialize data loader and explore available data
        loader = CSVDataLoader()
        
        # Get list of available symbols
        available_symbols = loader.list_available_symbols()
        print(f"📊 Found {len(available_symbols)} stocks in dataset")
        print(f"🔍 Sample symbols: {available_symbols[:10]}")
        
        # Choose a symbol to analyze
        SYMBOL = "AAPL"  # Apple Inc.
        if SYMBOL not in available_symbols:
            SYMBOL = available_symbols[0]  # Use first available symbol
        
        print(f"\n📈 Analyzing {SYMBOL}")
        
        # Get data info
        data_info = loader.get_data_info(SYMBOL)
        print(f"📅 Data available from {data_info['start_date']} to {data_info['end_date']}")
        print(f"📊 Total records: {data_info['total_records']}")
        
        # Step 2: Load data
        print(f"\n📊 Loading data for {SYMBOL}...")
        
        # Use the last 2 years of available data
        end_date = data_info['end_date']
        start_date_obj = datetime.strptime(end_date, '%Y-%m-%d') - timedelta(days=730)  # 2 years
        start_date = start_date_obj.strftime('%Y-%m-%d')
        
        try:
            data = loader.load_data_with_validation(SYMBOL, start_date, end_date)
            print(f"✅ Successfully loaded {len(data)} records")
            print(f"📈 Data range: {data.index.min().strftime('%Y-%m-%d')} to {data.index.max().strftime('%Y-%m-%d')}")
            print(f"💰 Price range: ${data['close'].min():.2f} - ${data['close'].max():.2f}")
        except DataLoadingError as e:
            print(f"❌ Failed to load data: {e}")
            return
        
        # Step 3: Feature Engineering
        print("\n🔧 Creating features...")
        feature_engineer = FeatureEngineer()
        
        # Create all features
        featured_data = feature_engineer.create_all_features(data)
        print(f"✅ Created {len(featured_data.columns)} features from {len(data.columns)} original columns")
        print(f"📊 Final dataset shape: {featured_data.shape}")
        
        # Display some feature names
        new_features = [col for col in featured_data.columns if col not in data.columns]
        print(f"🆕 New features (showing first 10): {new_features[:10]}")
        
        # Step 4: Prepare data for training
        print("\n🎯 Preparing training data...")
        
        # Create target variable (next day's closing price)
        featured_data['target'] = featured_data['close'].shift(-1)
        featured_data = featured_data.dropna()
        
        # Split features and target
        feature_columns = [col for col in featured_data.columns if col not in ['target']]
        X = featured_data[feature_columns]
        y = featured_data['target']
        
        # Train-test split (80-20)
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        print(f"📊 Training set: {len(X_train)} samples")
        print(f"📊 Test set: {len(X_test)} samples")
        print(f"📊 Features: {len(X.columns)}")
        
        # Step 5: Train model
        print("\n🤖 Training XGBoost model...")
        
        # Configure XGBoost
        config = {
            'hyperparameters': {
                'n_estimators': 100,
                'max_depth': 6,
                'learning_rate': 0.1,
                'random_state': 42
            }
        }
        
        trainer = XGBoostTrainer(config)
        
        try:
            # Train the model
            model = trainer.train_with_validation(X_train, y_train)
            print("✅ Model training completed successfully")
            
            # Get training metrics
            training_time = trainer.training_metrics.get('training_time', 0)
            print(f"⏱️ Training time: {training_time:.2f} seconds")
            
        except ModelTrainingError as e:
            print(f"❌ Model training failed: {e}")
            return
        
        # Step 6: Make predictions
        print("\n🔮 Making predictions...")
        
        try:
            predictions = trainer.predict_with_validation(X_test)
            prediction_time = trainer.training_metrics.get('prediction_time', 0)
            print(f"✅ Generated {len(predictions)} predictions")
            print(f"⏱️ Prediction time: {prediction_time:.4f} seconds")
            
        except ModelTrainingError as e:
            print(f"❌ Prediction failed: {e}")
            return
        
        # Step 7: Evaluate model
        print("\n📊 Evaluating model performance...")
        
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        mae = mean_absolute_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)
        mape = np.mean(np.abs((y_test - predictions) / y_test)) * 100
        
        print(f"📈 Model Performance Metrics:")
        print(f"   RMSE: ${rmse:.2f}")
        print(f"   MAE:  ${mae:.2f}")
        print(f"   R²:   {r2:.4f}")
        print(f"   MAPE: {mape:.2f}%")
        
        # Step 8: Feature Importance
        print("\n🎯 Analyzing feature importance...")
        
        try:
            feature_importance = trainer.get_feature_importance()
            
            print("🔝 Top 15 Most Important Features:")
            for i, (feature, importance) in enumerate(list(feature_importance.items())[:15], 1):
                print(f"   {i:2d}. {feature:<30} {importance:.4f}")
                
        except ModelTrainingError as e:
            print(f"❌ Failed to get feature importance: {e}")
        
        # Step 9: Sample predictions
        print("\n🔍 Sample Predictions vs Actual (Last 10 days):")
        print("Date                Actual    Predicted   Difference   Error%")
        print("-" * 65)
        
        test_dates = X_test.index[-10:]  # Last 10 test dates
        for i, date in enumerate(test_dates):
            actual = y_test.iloc[-(10-i)]
            predicted = predictions[-(10-i)]
            diff = predicted - actual
            error_pct = abs(diff / actual) * 100
            print(f"{date.strftime('%Y-%m-%d')}    ${actual:8.2f}   ${predicted:8.2f}   ${diff:8.2f}   {error_pct:5.2f}%")
        
        # Step 10: Cross-validation (optional)
        print("\n🔄 Performing cross-validation...")
        try:
            cv_results = trainer.cross_validate(X_train, y_train, cv_folds=5)
            print(f"✅ Cross-validation RMSE: ${cv_results['cv_rmse_mean']:.2f} ± ${cv_results['cv_rmse_std']:.2f}")
        except Exception as e:
            print(f"⚠️ Cross-validation failed: {e}")
        
        # Step 11: Save model (optional)
        print("\n💾 Saving model...")
        model_path = f"models/{SYMBOL}_xgboost_model.pkl"
        os.makedirs("models", exist_ok=True)
        
        try:
            trainer.save_model(model_path)
            print(f"✅ Model saved to {model_path}")
        except Exception as e:
            print(f"⚠️ Failed to save model: {e}")
        
        # Step 12: Dataset exploration
        print("\n🔍 Dataset Exploration:")
        print(f"📊 Available symbols: {len(available_symbols)}")
        print(f"🏢 Sample companies: {', '.join(available_symbols[:20])}")
        
        # Show some interesting stocks
        interesting_stocks = ['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'TSLA', 'META', 'NVDA']
        available_interesting = [s for s in interesting_stocks if s in available_symbols]
        if available_interesting:
            print(f"🌟 Popular stocks available: {', '.join(available_interesting)}")
        
        print("\n🎉 Analysis completed successfully!")
        print("=" * 60)
        
        # Summary
        print(f"\n📋 Summary:")
        print(f"   Symbol: {SYMBOL}")
        print(f"   Data points: {len(data)}")
        print(f"   Features created: {len(X.columns)}")
        print(f"   Model: XGBoost")
        print(f"   Training samples: {len(X_train)}")
        print(f"   Test samples: {len(X_test)}")
        print(f"   RMSE: ${rmse:.2f}")
        print(f"   MAE: ${mae:.2f}")
        print(f"   R²: {r2:.4f}")
        print(f"   MAPE: {mape:.2f}%")
        
        # Performance assessment
        if r2 > 0.8:
            print("🎯 Excellent model performance!")
        elif r2 > 0.6:
            print("👍 Good model performance!")
        elif r2 > 0.4:
            print("👌 Decent model performance!")
        else:
            print("⚠️ Model needs improvement!")
        
        print(f"\n💡 Next steps:")
        print(f"   - Try different stocks: {', '.join(available_symbols[:5])}")
        print(f"   - Experiment with hyperparameters")
        print(f"   - Implement SHAP/LIME explanations")
        print(f"   - Create visualizations")
        print(f"   - Compare multiple models")
        
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()