#!/bin/bash

echo "🚀 XAI Stock Forecasting - Complete Setup and Run"
echo "================================================"

echo ""
echo "📦 Step 1: Setting up conda environment..."
python setup_environment.py

if [ $? -ne 0 ]; then
    echo "❌ Environment setup failed!"
    exit 1
fi

echo ""
echo "🏃 Step 2: Running the example..."
conda run -n pytorch_env python example_run.py

if [ $? -ne 0 ]; then
    echo "❌ Example run failed!"
    exit 1
fi

echo ""
echo "🎉 All done! Check the output above for results."