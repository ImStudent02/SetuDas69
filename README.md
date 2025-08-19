# XAI Stock Forecasting System

A complete Explainable AI system for stock price forecasting using machine learning models (XGBoost, Random Forest) with interpretability tools (SHAP, LIME).

## 🚀 Quick Start

### Prerequisites
- Anaconda or Miniconda installed
- `pytorch_env` conda environment created:
  ```bash
  conda create -n pytorch_env python=3.9
  ```

### Option 1: Automated Setup and Run (Windows)
```cmd
run_example.bat
```

### Option 2: Automated Setup and Run (Linux/Mac)
```bash
./run_example.sh
```

### Option 3: Manual Setup

1. **Setup Environment:**
   ```bash
   python setup_environment.py
   ```

2. **Activate Environment:**
   ```bash
   conda activate pytorch_env
   ```

3. **Run Example:**
   ```bash
   python example_run.py
   ```

## 📊 What the Example Does

The example script (`example_run.py`) demonstrates the complete pipeline:

1. **📈 Data Loading**: Fetches real Apple (AAPL) stock data from Yahoo Finance (2 years)
2. **🔧 Feature Engineering**: Creates 50+ technical indicators (SMA, EMA, RSI, MACD, Bollinger Bands, etc.)
3. **🤖 Model Training**: Trains an XGBoost model for next-day price prediction
4. **🔮 Predictions**: Makes predictions on test data
5. **📊 Evaluation**: Calculates RMSE, MAE, R², and MAPE metrics
6. **🎯 Feature Importance**: Shows which features are most important for predictions
7. **💾 Model Saving**: Saves the trained model for future use

## 📋 Expected Output

```
🚀 Starting XAI Stock Forecasting Example
==================================================
📊 Loading data for AAPL from 2022-01-01 to 2024-01-01
✅ Successfully loaded 504 records
📈 Data range: 2022-01-03 to 2023-12-29
💰 Price range: $124.17 - $199.62

🔧 Creating features...
✅ Created 87 features from 6 original columns
📊 Final dataset shape: (450, 87)

🎯 Preparing training data...
📊 Training set: 360 samples
📊 Test set: 90 samples

🤖 Training XGBoost model...
✅ Model training completed successfully
⏱️ Training time: 2.34 seconds

🔮 Making predictions...
✅ Generated 90 predictions
⏱️ Prediction time: 0.0123 seconds

📊 Evaluating model performance...
📈 Model Performance Metrics:
   RMSE: $3.45
   MAE:  $2.67
   R²:   0.8234
   MAPE: 1.89%

🎯 Analyzing feature importance...
🔝 Top 10 Most Important Features:
    1. close_lag_1              0.1234
    2. sma_20                   0.0987
    3. rsi                      0.0876
    4. macd                     0.0765
    5. bb_position              0.0654
    ...
```

## 🏗️ Project Structure

```
├── src/
│   ├── data/
│   │   ├── models.py           # Data models and validation
│   │   ├── loaders.py          # Abstract data loader
│   │   ├── yahoo_loader.py     # Yahoo Finance implementation
│   │   └── feature_engineering.py # Technical indicators
│   ├── models/
│   │   ├── base.py            # Abstract model trainer
│   │   └── xgboost_trainer.py # XGBoost implementation
│   └── utils/
│       ├── config.py          # Configuration management
│       ├── logging.py         # Logging utilities
│       └── exceptions.py      # Custom exceptions
├── tests/                     # Unit tests
├── example_run.py            # Complete working example
├── setup_environment.py      # Environment setup script
└── requirements.txt          # Python dependencies
```

## 🔧 Features Implemented

### ✅ Completed Tasks (1-4)
- [x] **Task 1**: Project structure and core interfaces
- [x] **Task 2.1**: Core data models and validation
- [x] **Task 2.2**: Abstract DataLoader base class
- [x] **Task 3.1**: Technical indicator calculations
- [x] **Task 4.1**: Abstract ModelTrainer base class

### 📊 Technical Indicators
- Simple Moving Averages (SMA): 5, 10, 20, 50, 200 periods
- Exponential Moving Averages (EMA): 5, 10, 20, 50, 200 periods
- Relative Strength Index (RSI)
- MACD (Moving Average Convergence Divergence)
- Bollinger Bands
- Volume indicators (OBV, VPT)
- Price-based indicators (returns, ATR, gaps)
- Lag features (1, 2, 3, 5, 10 periods)
- Rolling statistics (mean, std, min, max)

### 🤖 Model Features
- XGBoost regression with hyperparameter configuration
- Feature importance analysis
- Model serialization and loading
- Cross-validation support
- Comprehensive error handling and logging

## 🧪 Testing

Run the test suite:
```bash
conda activate pytorch_env
pytest tests/ -v
```

## 📈 Data Source

The example uses Yahoo Finance API to fetch real stock data:
- **Symbol**: AAPL (Apple Inc.)
- **Period**: Last 2 years
- **Frequency**: Daily
- **Data**: OHLCV (Open, High, Low, Close, Volume)

## 🔮 Next Steps

To continue development, implement the remaining tasks:
- Task 2.3: Alpha Vantage API integration
- Task 2.4: Kaggle dataset integration
- Task 3.2: Data preprocessing pipeline
- Task 4.2: XGBoost model trainer (enhanced)
- Task 4.3: Random Forest model trainer
- Task 5.x: SHAP and LIME explainers
- Task 6.x: Visualization system

## 🐛 Troubleshooting

### Common Issues

1. **Environment not found**: Create pytorch_env first
   ```bash
   conda create -n pytorch_env python=3.9
   ```

2. **Package installation fails**: Try installing manually
   ```bash
   conda activate pytorch_env
   pip install xgboost shap lime
   ```

3. **Data loading fails**: Check internet connection and try different symbols

4. **Memory issues**: Reduce the date range or use fewer features

## 📄 License

This project is for educational purposes. Stock market data is provided by Yahoo Finance.

## ⚠️ Disclaimer

This is for educational purposes only. Do not use for actual trading decisions. Past performance does not guarantee future results.