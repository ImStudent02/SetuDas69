"""
Demo of XAI Stock Forecasting system using mock data.
This demonstrates the complete pipeline without relying on external APIs.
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

from data.feature_engineering import FeatureEngineer
from models.xgboost_trainer import XGBoostTrainer
from utils.logging import setup_logging
from utils.exceptions import ModelTrainingError

# Set up logging
logger = setup_logging(level="INFO")


def generate_mock_stock_data(symbol: str, days: int = 500) -> pd.DataFrame:
    """Generate realistic mock stock data.
    
    Args:
        symbol: Stock symbol
        days: Number of days of data to generate
        
    Returns:
        DataFrame with mock stock data
    """
    print(f"📊 Generating {days} days of mock data for {symbol}")
    
    # Set random seed for reproducible results
    np.random.seed(42)
    
    # Generate dates
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    
    # Generate realistic stock price movements
    base_price = 150.0  # Starting price
    volatility = 0.02   # Daily volatility
    trend = 0.0005      # Slight upward trend
    
    # Generate returns using geometric Brownian motion
    returns = np.random.normal(trend, volatility, len(dates))
    
    # Calculate prices
    prices = [base_price]
    for ret in returns[1:]:
        prices.append(prices[-1] * (1 + ret))
    
    # Generate OHLC data
    data = []
    for i, (date, close_price) in enumerate(zip(dates, prices)):
        # Generate realistic OHLC relationships
        daily_range = abs(np.random.normal(0, 0.01)) * close_price
        
        # Open price (close to previous close with some gap)
        if i == 0:
            open_price = close_price * (1 + np.random.normal(0, 0.005))
        else:
            open_price = prices[i-1] * (1 + np.random.normal(0, 0.005))
        
        # High and low prices
        high_price = max(open_price, close_price) + daily_range * np.random.uniform(0, 1)
        low_price = min(open_price, close_price) - daily_range * np.random.uniform(0, 1)
        
        # Volume (realistic trading volume)
        volume = int(np.random.lognormal(15, 0.5))  # Log-normal distribution for volume
        
        data.append({
            'open': open_price,
            'high': high_price,
            'low': low_price,
            'close': close_price,
            'volume': volume,
            'adjusted_close': close_price
        })
    
    df = pd.DataFrame(data, index=dates)
    
    # Ensure price relationships are valid
    df['high'] = np.maximum(df['high'], df[['open', 'close']].max(axis=1))
    df['low'] = np.minimum(df['low'], df[['open', 'close']].min(axis=1))
    
    print(f"✅ Generated mock data: {len(df)} records")
    print(f"📈 Price range: ${df['close'].min():.2f} - ${df['close'].max():.2f}")
    
    return df


def main():
    """Main execution function."""
    try:
        print("🚀 Starting XAI Stock Forecasting Demo with Mock Data")
        print("=" * 60)
        
        # Configuration
        SYMBOL = "MOCK_AAPL"
        
        # Step 1: Generate mock data
        data = generate_mock_stock_data(SYMBOL, days=500)
        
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
        print(f"📊 Features: {len(X.columns)}")
        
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
            
            print("🔝 Top 15 Most Important Features:")
            for i, (feature, importance) in enumerate(list(feature_importance.items())[:15], 1):
                print(f"   {i:2d}. {feature:<30} {importance:.4f}")
                
        except ModelTrainingError as e:
            print(f"❌ Failed to get feature importance: {e}")
        
        # Step 8: Sample predictions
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
        
        # Step 9: Cross-validation (optional)
        print("\n🔄 Performing cross-validation...")
        try:
            cv_results = trainer.cross_validate(X_train, y_train, cv_folds=5)
            print(f"✅ Cross-validation RMSE: ${cv_results['cv_rmse_mean']:.2f} ± ${cv_results['cv_rmse_std']:.2f}")
        except Exception as e:
            print(f"⚠️ Cross-validation failed: {e}")
        
        # Step 10: Save model (optional)
        print("\n💾 Saving model...")
        model_path = f"models/{SYMBOL}_xgboost_model.pkl"
        os.makedirs("models", exist_ok=True)
        
        try:
            trainer.save_model(model_path)
            print(f"✅ Model saved to {model_path}")
        except Exception as e:
            print(f"⚠️ Failed to save model: {e}")
        
        print("\n🎉 Demo completed successfully!")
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
        print(f"   - Try different hyperparameters")
        print(f"   - Add more features")
        print(f"   - Implement SHAP/LIME explanations")
        print(f"   - Create visualizations")
        
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()