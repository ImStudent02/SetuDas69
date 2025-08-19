"""
Complete example of XAI Stock Forecasting system using real data.
This script demonstrates the full pipeline from data loading to model training and explanation.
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

from data.yfinance_loader import YFinanceLoader
from data.feature_engineering import FeatureEngineer
from models.xgboost_trainer import XGBoostTrainer
from utils.logging import setup_logging
from utils.exceptions import DataLoadingError, ModelTrainingError

# Set up logging
logger = setup_logging(level="INFO")


def main():
    """Main execution function."""
    try:
        print("🚀 Starting XAI Stock Forecasting Example")
        print("=" * 50)
        
        # Configuration
        SYMBOL = "AAPL"  # Apple Inc.
        END_DATE = datetime.now().strftime('%Y-%m-%d')
        START_DATE = (datetime.now() - timedelta(days=365*2)).strftime('%Y-%m-%d')  # 2 years of data
        
        print(f"📊 Loading data for {SYMBOL} from {START_DATE} to {END_DATE}")
        
        # Step 1: Load data
        loader = YFinanceLoader()
        try:
            data = loader.load_data_with_validation(SYMBOL, START_DATE, END_DATE)
            print(f"✅ Successfully loaded {len(data)} records")
            print(f"📈 Data range: {data.index.min()} to {data.index.max()}")
            print(f"💰 Price range: ${data['close'].min():.2f} - ${data['close'].max():.2f}")
        except DataLoadingError as e:
            print(f"❌ Failed to load data: {e}")
            return
        
        # Step 2: Feature Engineering
        print("\n🔧 Creating features...")
        feature_engineer = FeatureEngineer()
        
        # Create all features
        featured_data = feature_engineer.create_all_features(data)
        print(f"✅ Created {len(featured_data.columns)} features from {len(data.columns)} original columns")
        print(f"📊 Final dataset shape: {featured_data.shape}")
        
        # Display some feature names
        new_features = [col for col in featured_data.columns if col not in data.columns]
        print(f"🆕 New features (showing first 10): {new_features[:10]}")
        
        # Step 3: Prepare data for training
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
        
        # Step 4: Train model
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
        
        # Step 5: Make predictions
        print("\n🔮 Making predictions...")
        
        try:
            predictions = trainer.predict_with_validation(X_test)
            prediction_time = trainer.training_metrics.get('prediction_time', 0)
            print(f"✅ Generated {len(predictions)} predictions")
            print(f"⏱️ Prediction time: {prediction_time:.4f} seconds")
            
        except ModelTrainingError as e:
            print(f"❌ Prediction failed: {e}")
            return
        
        # Step 6: Evaluate model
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
        
        # Step 7: Feature Importance
        print("\n🎯 Analyzing feature importance...")
        
        try:
            feature_importance = trainer.get_feature_importance()
            
            print("🔝 Top 10 Most Important Features:")
            for i, (feature, importance) in enumerate(list(feature_importance.items())[:10], 1):
                print(f"   {i:2d}. {feature:<25} {importance:.4f}")
                
        except ModelTrainingError as e:
            print(f"❌ Failed to get feature importance: {e}")
        
        # Step 8: Sample predictions
        print("\n🔍 Sample Predictions vs Actual:")
        print("Date                Actual    Predicted   Difference")
        print("-" * 55)
        
        test_dates = X_test.index[-10:]  # Last 10 test dates
        for i, date in enumerate(test_dates):
            actual = y_test.iloc[-(10-i)]
            predicted = predictions[-(10-i)]
            diff = predicted - actual
            print(f"{date.strftime('%Y-%m-%d')}    ${actual:8.2f}   ${predicted:8.2f}   ${diff:8.2f}")
        
        # Step 9: Save model (optional)
        print("\n💾 Saving model...")
        model_path = f"models/{SYMBOL}_xgboost_model.pkl"
        os.makedirs("models", exist_ok=True)
        
        try:
            trainer.save_model(model_path)
            print(f"✅ Model saved to {model_path}")
        except Exception as e:
            print(f"⚠️ Failed to save model: {e}")
        
        print("\n🎉 Example completed successfully!")
        print("=" * 50)
        
        # Summary
        print(f"\n📋 Summary:")
        print(f"   Symbol: {SYMBOL}")
        print(f"   Data points: {len(data)}")
        print(f"   Features: {len(X.columns)}")
        print(f"   Model: XGBoost")
        print(f"   RMSE: ${rmse:.2f}")
        print(f"   R²: {r2:.4f}")
        
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()