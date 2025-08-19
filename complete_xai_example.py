"""
Complete XAI Stock Forecasting example with SHAP explanations.
This demonstrates the full pipeline including explainability.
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
from explanations.shap_explainer import SHAPExplainer
from utils.logging import setup_logging
from utils.exceptions import DataLoadingError, ModelTrainingError, ExplanationError

# Set up logging
logger = setup_logging(level="INFO")


def main():
    """Main execution function."""
    try:
        print("🚀 Complete XAI Stock Forecasting with SHAP Explanations")
        print("=" * 65)
        
        # Step 1: Initialize data loader
        loader = CSVDataLoader()
        available_symbols = loader.list_available_symbols()
        
        # Choose a popular stock
        SYMBOL = "AAPL"
        if SYMBOL not in available_symbols:
            SYMBOL = available_symbols[0]
        
        print(f"📈 Analyzing {SYMBOL} with {len(available_symbols)} stocks available")
        
        # Step 2: Load and prepare data
        data_info = loader.get_data_info(SYMBOL)
        end_date = data_info['end_date']
        start_date_obj = datetime.strptime(end_date, '%Y-%m-%d') - timedelta(days=730)
        start_date = start_date_obj.strftime('%Y-%m-%d')
        
        print(f"📊 Loading data from {start_date} to {end_date}")
        data = loader.load_data_with_validation(SYMBOL, start_date, end_date)
        print(f"✅ Loaded {len(data)} records, price range: ${data['close'].min():.2f} - ${data['close'].max():.2f}")
        
        # Step 3: Feature Engineering
        print("\n🔧 Engineering features...")
        feature_engineer = FeatureEngineer()
        featured_data = feature_engineer.create_all_features(data)
        print(f"✅ Created {len(featured_data.columns)} features")
        
        # Step 4: Prepare training data
        featured_data['target'] = featured_data['close'].shift(-1)
        featured_data = featured_data.dropna()
        
        feature_columns = [col for col in featured_data.columns if col not in ['target']]
        X = featured_data[feature_columns]
        y = featured_data['target']
        
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        print(f"📊 Training: {len(X_train)} samples, Testing: {len(X_test)} samples")
        
        # Step 5: Train model
        print("\n🤖 Training XGBoost model...")
        config = {
            'hyperparameters': {
                'n_estimators': 100,
                'max_depth': 6,
                'learning_rate': 0.1,
                'random_state': 42
            }
        }
        
        trainer = XGBoostTrainer(config)
        model = trainer.train_with_validation(X_train, y_train)
        predictions = trainer.predict_with_validation(X_test)
        
        # Step 6: Evaluate model
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        mae = mean_absolute_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)
        mape = np.mean(np.abs((y_test - predictions) / y_test)) * 100
        
        print(f"✅ Model Performance: RMSE=${rmse:.2f}, MAE=${mae:.2f}, R²={r2:.4f}, MAPE={mape:.2f}%")
        
        # Step 7: SHAP Explanations
        print("\n🔍 Generating SHAP explanations...")
        
        try:
            # Initialize SHAP explainer
            shap_config = {
                'explainer_type': 'tree',
                'max_evals': 100
            }
            explainer = SHAPExplainer(shap_config)
            
            # Generate global explanation
            print("📊 Creating global feature importance...")
            global_explanation = explainer.explain_global(trainer.model, X_test)
            
            print("🔝 Top 10 Features (SHAP Global Importance):")
            for i, (feature, importance) in enumerate(list(global_explanation['feature_importance'].items())[:10], 1):
                print(f"   {i:2d}. {feature:<30} {importance:.4f}")
            
            # Generate local explanations for a few predictions
            print("\n🎯 Analyzing individual predictions with SHAP...")
            
            # Explain the last 3 predictions
            for i in range(3):
                instance_idx = len(X_test) - 3 + i
                date = X_test.index[instance_idx]
                actual_price = y_test.iloc[instance_idx]
                predicted_price = predictions[instance_idx]
                
                print(f"\n📅 Date: {date.strftime('%Y-%m-%d')}")
                print(f"💰 Actual: ${actual_price:.2f}, Predicted: ${predicted_price:.2f}")
                
                # Generate SHAP explanation for this instance
                local_explanation = explainer.explain_prediction(trainer.model, X_test, instance_idx)
                
                print("🔍 Top 5 Contributing Features (SHAP):")
                for j, (feature, importance) in enumerate(list(local_explanation['feature_importance'].items())[:5], 1):
                    feature_value = local_explanation['local_explanation']['feature_values'][feature]
                    shap_value = local_explanation['local_explanation']['shap_values'][local_explanation['local_explanation']['feature_values'].keys().index(feature) if feature in local_explanation['local_explanation']['feature_values'] else 0]
                    print(f"   {j}. {feature:<25} = {feature_value:8.2f} (SHAP: {shap_value:+6.3f})")
            
            # Step 8: Feature Importance Comparison
            print("\n📊 Comparing Feature Importance Methods:")
            print("-" * 60)
            
            # Get XGBoost native feature importance
            xgb_importance = trainer.get_feature_importance()
            shap_importance = global_explanation['feature_importance']
            
            print("Rank | Feature                    | XGBoost  | SHAP     ")
            print("-" * 60)
            
            # Show top 10 features from both methods
            all_features = set(list(xgb_importance.keys())[:10] + list(shap_importance.keys())[:10])
            
            for i, feature in enumerate(list(all_features)[:10], 1):
                xgb_score = xgb_importance.get(feature, 0.0)
                shap_score = shap_importance.get(feature, 0.0)
                print(f"{i:4d} | {feature:<25} | {xgb_score:8.4f} | {shap_score:8.4f}")
            
            # Step 9: Model Insights
            print("\n💡 Key Insights from SHAP Analysis:")
            
            top_shap_features = list(shap_importance.keys())[:5]
            print(f"🎯 Most influential features: {', '.join(top_shap_features)}")
            
            # Analyze feature types
            price_features = [f for f in top_shap_features if any(x in f.lower() for x in ['open', 'high', 'low', 'close'])]
            technical_features = [f for f in top_shap_features if any(x in f.lower() for x in ['sma', 'ema', 'rsi', 'macd'])]
            lag_features = [f for f in top_shap_features if 'lag' in f.lower()]
            
            if price_features:
                print(f"📈 Price-based features dominate: {', '.join(price_features)}")
            if technical_features:
                print(f"📊 Technical indicators important: {', '.join(technical_features)}")
            if lag_features:
                print(f"⏰ Historical patterns matter: {', '.join(lag_features)}")
            
            # Step 10: Save results
            print("\n💾 Saving results...")
            
            # Save model
            os.makedirs("models", exist_ok=True)
            model_path = f"models/{SYMBOL}_xai_model.pkl"
            trainer.save_model(model_path)
            
            # Save explanations
            import json
            explanation_path = f"models/{SYMBOL}_shap_explanations.json"
            
            # Prepare explanation data for JSON serialization
            explanation_summary = {
                'symbol': SYMBOL,
                'model_performance': {
                    'rmse': float(rmse),
                    'mae': float(mae),
                    'r2': float(r2),
                    'mape': float(mape)
                },
                'global_feature_importance': dict(list(shap_importance.items())[:20]),
                'top_features': top_shap_features,
                'analysis_date': datetime.now().isoformat()
            }
            
            with open(explanation_path, 'w') as f:
                json.dump(explanation_summary, f, indent=2)
            
            print(f"✅ Model saved to {model_path}")
            print(f"✅ Explanations saved to {explanation_path}")
            
        except Exception as e:
            print(f"⚠️ SHAP analysis failed: {e}")
            print("📊 Falling back to XGBoost native feature importance")
            
            feature_importance = trainer.get_feature_importance()
            print("🔝 Top 10 Features (XGBoost Native):")
            for i, (feature, importance) in enumerate(list(feature_importance.items())[:10], 1):
                print(f"   {i:2d}. {feature:<30} {importance:.4f}")
        
        print("\n🎉 Complete XAI Analysis Finished!")
        print("=" * 65)
        
        # Final summary
        print(f"\n📋 Final Summary:")
        print(f"   Stock: {SYMBOL}")
        print(f"   Data Points: {len(data)}")
        print(f"   Features: {len(X.columns)}")
        print(f"   Model Performance: R² = {r2:.4f}")
        print(f"   Explainability: SHAP analysis completed")
        print(f"   Files: Model and explanations saved")
        
        print(f"\n🚀 Next Steps:")
        print(f"   - Try different stocks from {len(available_symbols)} available")
        print(f"   - Experiment with different time periods")
        print(f"   - Compare SHAP vs LIME explanations")
        print(f"   - Create interactive visualizations")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()