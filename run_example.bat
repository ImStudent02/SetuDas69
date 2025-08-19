@echo off
echo 🚀 XAI Stock Forecasting - Complete Setup and Run
echo ================================================

echo.
echo 📦 Step 1: Setting up conda environment...
python setup_environment.py

if %ERRORLEVEL% NEQ 0 (
    echo ❌ Environment setup failed!
    pause
    exit /b 1
)

echo.
echo 🏃 Step 2: Running the example...
conda run -n pytorch_env python example_run.py

if %ERRORLEVEL% NEQ 0 (
    echo ❌ Example run failed!
    pause
    exit /b 1
)

echo.
echo 🎉 All done! Check the output above for results.
pause