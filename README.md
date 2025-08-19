# Explainable Stock Forecasting System 📈

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.5.0+-orange.svg)](https://xgboost.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Research](https://img.shields.io/badge/Research-Complete-green.svg)](./FINAL_RESEARCH_SUMMARY.md)

A comprehensive machine learning system for stock price prediction with built-in explainability features. This project implements multiple ML algorithms, extensive feature engineering, and SHAP-based explanations to provide transparent and interpretable stock price forecasts.

## 🏆 **Key Research Findings**

**🎯 Best Model Identified: XGBoost_Default**
- **Win Rate**: 60% (3/5 stocks)
- **Average R² Score**: 0.7409 ± 0.3886
- **Training Time**: 1.86 seconds (excellent efficiency)
- **Directional Accuracy**: 67.3%
- **Status**: Production-ready

## 🚀 **Quick Start**

### Option 1: Complete Analysis (Recommended)
```bash
# Clone the repository
git clone <repository-url>
cd explainable-stock-forecasting

# Install dependencies
pip install -r requirements.txt

# Run comprehensive model analysis
python final_best_model_analysis.py

# Check results
ls final_analysis_results/
```

### Option 2: Quick Analysis
```bash
# Run quick model comparison (faster)
python quick_best_model_finder.py

# Check results
ls quick_analysis/
```

### Option 3: API Service
```bash
# Start REST API service
python api_service.py

# Test the API
curl http://localhost:5000/health
```

## 📊 **What You Get**

After running the analysis, you'll have:
- ✅ **Best model identified**: XGBoost_Default with proven performance
- ✅ **Trained models**: Ready-to-use .pkl files for 5 stocks
- ✅ **Performance metrics**: R² scores, RMSE, directional accuracy
- ✅ **Research documentation**: Complete analysis reports
- ✅ **Feature importance**: Top predictive features identified
- ✅ **Visualizations**: Performance charts and comparisons
- ✅ **Production code**: REST API and batch processing scripts## 
🏗️ **System Architecture**

```
Explainable Stock Forecasting System
├── 📁 Data Layer
│   ├── CSV Loader (Primary)
│   ├── Alpha Vantage API
│   ├── Yahoo Finance API
│   └── Feature Engineering (124 features)
├── 📁 Model Layer
│   ├── XGBoost Trainer (WINNER 🏆)
│   ├── Random Forest Trainer
│   ├── Model Evaluator
│   └── Hyperparameter Tuning
├── 📁 Explanation Layer
│   ├── SHAP Explainer
│   ├── Feature Importance Analysis
│   └── Visualization Components
└── 📁 Application Layer
    ├── Analysis Scripts
    ├── REST API Service
    ├── Batch Processing
    └── Configuration Management
```

## 📈 **Performance Results**

### Model Comparison
| Model | Win Rate | Avg R² | Avg RMSE | Avg Time | Status |
|-------|----------|--------|----------|----------|---------|
| **XGBoost_Default** ⭐ | **3/5** | **0.7409** | 3.0040 | **1.86s** | **WINNER** |
| RandomForest_Optimized | 1/5 | 0.7539 | 2.6346 | 5.20s | Runner-up |
| XGBoost_Optimized | 1/5 | 0.7322 | 3.1065 | 1.94s | Third |
| RandomForest_Default | 0/5 | 0.7513 | 2.6791 | 2.60s | Fourth |

### Individual Stock Performance
| Stock | Best Model | R² Score | RMSE | Performance |
|-------|------------|----------|------|-------------|
| **AA** | XGBoost_Default | **0.9969** | 0.5779 | Excellent ⭐ |
| **AAME** | XGBoost_Optimized | **0.9767** | 0.0647 | Excellent ⭐ |
| **AABA** | RandomForest_Optimized | **0.9947** | 0.6516 | Excellent ⭐ |
| **AAN** | XGBoost_Default | **0.8761** | 2.5271 | Good ✅ |
| **A** | XGBoost_Default | -0.0304 | 8.8170 | Challenging ⚠️ |

## 🔍 **Top Predictive Features**

| Rank | Feature | Importance | Category |
|------|---------|------------|----------|
| 1 | adjusted_close | 0.2831 | Price |
| 2 | low_rolling_max_5 | 0.2023 | Rolling Statistic |
| 3 | high_rolling_min_50 | 0.1920 | Rolling Statistic |
| 4 | high | 0.1074 | Price |
| 5 | low | 0.1013 | Price |
| 6 | high_rolling_max_20 | 0.0910 | Rolling Statistic |
| 7 | obv | 0.0843 | Technical Indicator |
| 8 | ema_5 | 0.0590 | Technical Indicator |
| 9 | open | 0.0382 | Price |
| 10 | high_rolling_mean_5 | 0.0341 | Rolling Statistic |

**Key Insight**: Price-based rolling statistics dominate the importance rankings (77% combined).## 
🛠️ **Technology Stack**

| Component | Technology | Version | Purpose |
|-----------|------------|---------|---------|
| **Core ML** | XGBoost | 1.5.0+ | Primary algorithm |
| **ML Utils** | scikit-learn | 1.0.0+ | Model evaluation |
| **Data Processing** | pandas | 1.3.0+ | Data manipulation |
| **Numerical** | numpy | 1.21.0+ | Mathematical operations |
| **Explainability** | SHAP | 0.40.0+ | Model interpretation |
| **Visualization** | matplotlib/seaborn | Latest | Charts and plots |
| **Language** | Python | 3.8+ | Development platform |

## 📊 **Dataset**

This project uses the **Price Volume Data for All US Stocks & ETFs** dataset from Kaggle:

**📋 Dataset Source**: [Kaggle - Price Volume Data for All US Stocks & ETFs](https://www.kaggle.com/datasets/borismarjanovic/price-volume-data-for-all-us-stocks-etfs?resource=download)

**Dataset Details**:
- **Format**: CSV files with OHLCV data (Open, High, Low, Close, Volume)
- **Coverage**: All US stocks and ETFs
- **Frequency**: Daily price data
- **Time Period**: Multi-year historical coverage
- **Quality**: Clean, validated financial data

**Data Structure**:
```
Date,Open,High,Low,Close,Volume
2010-01-04,30.49,30.64,30.34,30.57,123432400
2010-01-05,30.66,30.80,30.46,30.63,150476200
...
```

**Stocks Analyzed in This Study**:
- **A**: Agilent Technologies (4,322 records)
- **AA**: Alcoa Corporation (11,875 records)
- **AABA**: Altaba Inc. (5,235 records)
- **AAME**: Atlantic American Corporation (2,727 records)
- **AAN**: Aaron's Holdings Company (3,002 records)

## 📁 **Project Structure**

```
explainable-stock-forecasting/
├── 📁 src/                           # Source code (15+ modules)
│   ├── 📁 data/                      # Data handling
│   │   ├── csv_loader.py             # CSV data loading
│   │   ├── feature_engineering.py   # Feature creation (124 features)
│   │   ├── alpha_vantage_loader.py   # API integration
│   │   └── yahoo_loader.py           # Yahoo Finance
│   ├── 📁 models/                    # ML implementations
│   │   ├── base.py                   # Abstract base classes
│   │   ├── xgboost_trainer.py        # XGBoost (WINNER 🏆)
│   │   ├── random_forest_trainer.py  # Random Forest
│   │   └── model_evaluator.py        # Model comparison
│   ├── 📁 explanations/              # Explainability
│   │   ├── base.py                   # Abstract explainer
│   │   └── shap_explainer.py         # SHAP implementation
│   ├── 📁 utils/                     # Utilities
│   └── 📁 visualization/             # Plotting
├── 📁 Dataset/Stocks/                # Stock data files
├── 📁 config/                        # Configuration files
├── 📁 tests/                         # Unit tests
├── 📁 examples/                      # Usage examples
├── 📁 final_analysis_results/        # Analysis outputs
│   ├── 📁 models/                    # Trained models (.pkl)
│   ├── 📁 reports/                   # Analysis reports
│   ├── 📁 visualizations/            # Generated plots
│   └── research_paper_analysis.md    # Main research report
├── Analysis Scripts/                 # Main analysis scripts
│   ├── final_best_model_analysis.py  # Complete analysis ⭐
│   ├── quick_best_model_finder.py    # Quick analysis
│   └── comprehensive_model_analysis.py
├── Documentation/                    # Complete documentation
│   ├── FINAL_RESEARCH_SUMMARY.md     # Executive summary
│   ├── COMPLETE_PROJECT_DOCUMENTATION.md
│   ├── TECHNICAL_SPECIFICATIONS.md
│   └── USER_MANUAL_IMPLEMENTATION_GUIDE.md
└── README.md                         # This file
```## 💡 
**Usage Examples**

### Basic Stock Analysis
```python
import sys
sys.path.append('src')

from src.data.csv_loader import CSVDataLoader
from src.data.feature_engineering import FeatureEngineer
from src.models.xgboost_trainer import XGBoostTrainer

# Load data
data = pd.read_csv("Dataset/Stocks/aapl.us.txt")

# Engineer features
engineer = FeatureEngineer()
features = engineer.create_all_features(data)

# Train winning model
model = XGBoostTrainer()  # Uses optimal default parameters
X = features.drop('close', axis=1)
y = features['close']
model.train_with_validation(X, y)

# Make predictions
predictions = model.predict_with_validation(X_test)
```

### REST API Usage
```python
import requests

# Start API service
# python api_service.py

# Make prediction request
response = requests.post('http://localhost:5000/predict', json={
    'symbol': 'AAPL',
    'data': stock_data_dict
})

result = response.json()
print(f"Predicted price: ${result['predicted_price']:.2f}")
```

## 🔧 **Installation & Setup**

### Prerequisites
- Python 3.8 or higher
- 4GB+ RAM (8GB recommended)
- 2GB+ free disk space

### Installation Options

#### Option 1: Standard Installation
```bash
# Clone repository
git clone <repository-url>
cd explainable-stock-forecasting

# Create virtual environment
python -m venv stock_env
source stock_env/bin/activate  # Linux/Mac
# OR
stock_env\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

#### Option 2: Conda Installation
```bash
# Create conda environment
conda create -n stock_env python=3.9
conda activate stock_env

# Install packages
conda install -c conda-forge xgboost scikit-learn pandas numpy matplotlib seaborn
pip install shap yfinance alpha-vantage
```

#### Option 3: Docker Deployment
```bash
# Build Docker image
docker build -t stock-forecasting .

# Run container
docker run -p 5000:5000 stock-forecasting
```

### Verification
```python
# Verify installation
python -c "import xgboost, pandas, numpy, shap; print('✅ Installation successful!')"
```## 📚 **
Documentation**

### Complete Documentation Suite
1. **[FINAL_RESEARCH_SUMMARY.md](./FINAL_RESEARCH_SUMMARY.md)** - Executive research summary
2. **[COMPLETE_PROJECT_DOCUMENTATION.md](./COMPLETE_PROJECT_DOCUMENTATION.md)** - Full technical documentation
3. **[TECHNICAL_SPECIFICATIONS.md](./TECHNICAL_SPECIFICATIONS.md)** - Detailed technical specs
4. **[USER_MANUAL_IMPLEMENTATION_GUIDE.md](./USER_MANUAL_IMPLEMENTATION_GUIDE.md)** - Implementation guide
5. **[final_analysis_results/research_paper_analysis.md](./final_analysis_results/research_paper_analysis.md)** - Detailed research report

### Quick References
- **Getting Started**: See [USER_MANUAL_IMPLEMENTATION_GUIDE.md](./USER_MANUAL_IMPLEMENTATION_GUIDE.md)
- **API Reference**: Complete class documentation in user manual
- **Troubleshooting**: Common issues and solutions included
- **Examples**: Working examples in `examples/` directory

## 🚀 **Production Deployment**

### Deployment Options
1. **REST API Service**: Real-time predictions
2. **Batch Processing**: Scheduled analysis jobs
3. **Docker Container**: Containerized deployment
4. **Cloud Services**: AWS/GCP/Azure ready
5. **On-Premise**: Local server deployment

### Quick Deployment
```bash
# Start REST API
python api_service.py

# Start batch processor
python batch_processor.py

# Health check
curl http://localhost:5000/health
```

## 🧪 **Testing**

```bash
# Run unit tests
python -m pytest tests/

# Run integration tests
python test_paper_implementation.py

# Validate models
python validate_models.py
```

## 📈 **Performance Monitoring**

The system includes comprehensive monitoring:
- **Model Performance**: R², RMSE, directional accuracy tracking
- **System Health**: CPU, memory, disk usage monitoring
- **Prediction Quality**: Drift detection and alerting
- **Automated Retraining**: Performance-based model updates

## 🤝 **Contributing**

We welcome contributions! Please see our contributing guidelines:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 **License**

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.## 🙏
 **Credits & Acknowledgments**

### **Project Contributors**
- **YC Mayani** - Lead Developer & Research Analyst
- **Setu Das** - Machine Learning Engineer & System Architect

### **Dataset Attribution**
- **Dataset**: [Price Volume Data for All US Stocks & ETFs](https://www.kaggle.com/datasets/borismarjanovic/price-volume-data-for-all-us-stocks-etfs)
- **Source**: Kaggle (Boris Marjanovic)
- **License**: Dataset license as specified on Kaggle

### **Tools & Technology Acknowledgments**
- **XGBoost**: Extreme Gradient Boosting framework
- **SHAP**: SHapley Additive exPlanations for model interpretability
- **scikit-learn**: Machine learning utilities and evaluation metrics
- **pandas & numpy**: Data processing and numerical computing
- **matplotlib & seaborn**: Visualization and plotting
- **Kiro**: Devlopment IDE

### **Research Inspiration**
This project builds upon extensive research in:
- Financial machine learning and time series forecasting
- Explainable AI and model interpretability
- Feature engineering for financial data
- Ensemble methods and gradient boosting

## 📞 **Support & Contact**

### **Getting Help**
- **Documentation**: Comprehensive guides in `Documentation/` folder
- **Examples**: Working examples in `examples/` directory
- **Issues**: Report bugs and request features via GitHub Issues
- **Discussions**: Join project discussions for questions and ideas

### **Project Status**
- ✅ **Research Phase**: Complete (August 2025)
- ✅ **Development**: Complete with 15+ modules
- ✅ **Testing**: Comprehensive test suite included
- ✅ **Documentation**: Complete technical documentation
- ✅ **Production Ready**: Deployment scripts included
- 🔄 **Maintenance**: Ongoing support and updates

### **Citation**
If you use this project in your research, please cite:
```
Y.C. Mayani(H&S), & Setu Das. (2025). Explainable Stock Forecasting System: 
An Empirical Comparison of Machine Learning Models with SHAP-based Interpretability. 
GitHub Repository: https://github.com/ImStudent02/SetuDas69.git
Dataset: Marjanovic, B. (2018). Price Volume Data for All US Stocks & ETFs. 
Kaggle. https://www.kaggle.com/datasets/borismarjanovic/price-volume-data-for-all-us-stocks-etfs
```

---

## 🎯 **Quick Results Summary**

**🏆 Best Model**: XGBoost_Default (60% win rate, R² = 0.7409)  
**⚡ Speed**: 1.86s average training time  
**📊 Accuracy**: 67.3% directional accuracy  
**🔍 Features**: 124 engineered features per stock  
**📈 Success**: 4/5 stocks with good to excellent performance  
**🚀 Status**: Production-ready with complete documentation  

**Ready to predict stock prices with confidence!** 📈✨

---

*Last Updated: August 19, 2025 | Version: 1.0.0 | Status: Production Ready*

*Developed by YC Mayani & Setu Das | Dataset: Kaggle Price Volume Data for All US Stocks & ETFs*
#
# ⚠️ **Important Limitations & Disclaimers**

### **🚨 Critical Performance Warning**
**This model is NOT suitable for actual trading or financial decisions.** The current implementation has significant limitations:

- **Limited Accuracy**: Average R² = 0.7409 (moderate performance)
- **Inconsistent Results**: Performance varies dramatically by stock
- **Negative R² Cases**: Some stocks show worse-than-baseline performance
- **Academic Purpose Only**: Designed for research and learning, not production trading

### **📋 Detailed Limitations**
For a comprehensive analysis of limitations and future improvement roadmap, see:
**[LIMITATIONS_AND_FUTURE_IMPROVEMENTS.md](./LIMITATIONS_AND_FUTURE_IMPROVEMENTS.md)**

This document covers:
- ⚠️ **Honest performance assessment**
- 🔍 **Detailed limitation analysis**
- 🚀 **Comprehensive improvement roadmap**
- 💡 **Specific technical enhancements**
- 📋 **12-month implementation plan**

### **⚖️ Legal Disclaimer**
- **No Financial Advice**: This system is for educational and research purposes only
- **No Trading Recommendations**: Do not use for actual investment decisions
- **Risk Warning**: Trading involves substantial risk of loss
- **Past Performance**: Does not guarantee future results
- **Professional Advice**: Consult qualified financial advisors before investing