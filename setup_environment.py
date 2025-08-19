"""
Setup script to install required packages in the pytorch_env conda environment.
"""

import subprocess
import sys
import os


def run_command(command, description):
    """Run a command and handle errors."""
    print(f"🔧 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed:")
        print(f"   Command: {command}")
        print(f"   Error: {e.stderr}")
        return False


def main():
    """Main setup function."""
    print("🚀 Setting up XAI Stock Forecasting Environment")
    print("=" * 50)
    
    # Check if conda is available
    try:
        subprocess.run(["conda", "--version"], check=True, capture_output=True)
        print("✅ Conda is available")
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("❌ Conda is not available. Please install Anaconda or Miniconda first.")
        return False
    
    # Check if pytorch_env exists
    result = subprocess.run(["conda", "env", "list"], capture_output=True, text=True)
    if "pytorch_env" not in result.stdout:
        print("❌ pytorch_env environment not found. Please create it first:")
        print("   conda create -n pytorch_env python=3.9")
        return False
    
    print("✅ pytorch_env environment found")
    
    # Required packages
    packages = [
        "pandas>=1.5.0",
        "numpy>=1.21.0",
        "scikit-learn>=1.1.0",
        "xgboost>=1.6.0",
        "requests>=2.28.0",
        "pyyaml>=6.0",
        "matplotlib>=3.5.0",
        "seaborn>=0.11.0",
        "plotly>=5.0.0",
        "shap>=0.41.0",
        "lime>=0.2.0",
        "python-dotenv>=0.19.0",
        "pytest>=7.0.0",
        "pytest-cov>=4.0.0",
        "joblib>=1.1.0"
    ]
    
    # Install packages using conda and pip
    print(f"\n📦 Installing {len(packages)} required packages...")
    
    # Try conda first for common packages
    conda_packages = [
        "pandas", "numpy", "scikit-learn", "matplotlib", "seaborn", 
        "requests", "pyyaml", "pytest", "joblib"
    ]
    
    conda_cmd = f"conda install -n pytorch_env -c conda-forge {' '.join(conda_packages)} -y"
    if not run_command(conda_cmd, "Installing conda packages"):
        print("⚠️ Some conda packages failed to install, continuing with pip...")
    
    # Install remaining packages with pip
    pip_packages = [
        "xgboost>=1.6.0",
        "shap>=0.41.0", 
        "lime>=0.2.0",
        "plotly>=5.0.0",
        "python-dotenv>=0.19.0",
        "pytest-cov>=4.0.0"
    ]
    
    for package in pip_packages:
        pip_cmd = f"conda run -n pytorch_env pip install {package}"
        if not run_command(pip_cmd, f"Installing {package}"):
            print(f"⚠️ Failed to install {package}, you may need to install it manually")
    
    # Verify installation
    print("\n🔍 Verifying installation...")
    
    verification_script = '''
import sys
print(f"Python version: {sys.version}")

packages_to_check = [
    "pandas", "numpy", "sklearn", "xgboost", "requests", 
    "yaml", "matplotlib", "seaborn", "plotly"
]

missing_packages = []
for package in packages_to_check:
    try:
        __import__(package)
        print(f"✅ {package}")
    except ImportError:
        print(f"❌ {package}")
        missing_packages.append(package)

if missing_packages:
    print(f"\\n⚠️ Missing packages: {missing_packages}")
    sys.exit(1)
else:
    print("\\n🎉 All packages installed successfully!")
'''
    
    with open("verify_installation.py", "w") as f:
        f.write(verification_script)
    
    verify_cmd = "conda run -n pytorch_env python verify_installation.py"
    if run_command(verify_cmd, "Verifying package installation"):
        print("\n✅ Environment setup completed successfully!")
        print("\n🚀 To run the example:")
        print("   conda activate pytorch_env")
        print("   python example_run.py")
    else:
        print("\n❌ Some packages are missing. Please install them manually.")
    
    # Clean up
    if os.path.exists("verify_installation.py"):
        os.remove("verify_installation.py")
    
    return True


if __name__ == "__main__":
    main()