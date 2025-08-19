"""
Test Script for Paper Research Implementation
============================================

This script tests the paper research implementation with a small subset of stocks
to verify everything works correctly with your dataset.
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.append('src')

def test_dataset_access():
    """Test if we can access the dataset files."""
    print("🔍 Testing dataset access...")
    
    dataset_path = Path("Dataset/Stocks")
    if not dataset_path.exists():
        print("❌ Dataset directory not found!")
        return False
    
    # Check for some common stock files
    test_stocks = ['aapl.us.txt', 'googl.us.txt', 'msft.us.txt']
    found_stocks = []
    
    for stock_file in test_stocks:
        if (dataset_path / stock_file).exists():
            found_stocks.append(stock_file)
    
    print(f"✅ Found {len(found_stocks)} test stock files: {found_stocks}")
    return len(found_stocks) > 0

def test_basic_functionality():
    """Test basic functionality with one stock."""
    print("\n🧪 Testing basic functionality...")
    
    try:
        from paper_research_implementation import PaperResearchSystem
        
        # Initialize system
        research = PaperResearchSystem(output_dir="test_results")
        
        # Test loading one stock
        print("📊 Testing data loading...")
        data = research.load_stock_data('aapl')
        print(f"✅ Loaded {len(data)} records for AAPL")
        print(f"📅 Date range: {data.index.min().date()} to {data.index.max().date()}")
        print(f"💰 Price range: ${data['close'].min():.2f} - ${data['close'].max():.2f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Basic functionality test failed: {e}")
        return False

def test_single_stock_analysis():
    """Test complete analysis of a single stock."""
    print("\n🔬 Testing single stock analysis...")
    
    try:
        from paper_research_implementation import PaperResearchSystem
        
        # Initialize system
        research = PaperResearchSystem(output_dir="test_results")
        
        # Analyze one stock
        print("📈 Analyzing AAPL...")
        results = research.analyze_stock('aapl', train_years=3)  # Use 3 years for faster testing
        
        if results is None:
            print("❌ Analysis returned None")
            return False
        
        # Check results structure
        test_metrics = results['model_performance']['test_metrics']
        print(f"✅ Analysis completed successfully!")
        print(f"📊 Test RMSE: {test_metrics.get('rmse', 'N/A'):.4f}")
        print(f"📊 Test R²: {test_metrics.get('r2_score', 'N/A'):.4f}")
        print(f"⏱️  Analysis time: {results['analysis_time']:.2f}s")
        print(f"🔧 Features created: {results['data_info']['features_count']}")
        
        return True
        
    except Exception as e:
        print(f"❌ Single stock analysis failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all tests."""
    print("🧪 TESTING PAPER RESEARCH IMPLEMENTATION")
    print("=" * 60)
    
    tests = [
        ("Dataset Access", test_dataset_access),
        ("Basic Functionality", test_basic_functionality),
        ("Single Stock Analysis", test_single_stock_analysis)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n🔬 Running: {test_name}")
        print("-" * 40)
        
        try:
            if test_func():
                print(f"✅ {test_name}: PASSED")
                passed += 1
            else:
                print(f"❌ {test_name}: FAILED")
        except Exception as e:
            print(f"❌ {test_name}: ERROR - {e}")
    
    print(f"\n📊 TEST SUMMARY")
    print("=" * 30)
    print(f"✅ Passed: {passed}/{total}")
    print(f"❌ Failed: {total - passed}/{total}")
    
    if passed == total:
        print(f"\n🎉 All tests passed! The system is ready for research.")
        print(f"🚀 You can now run: python paper_research_implementation.py")
    else:
        print(f"\n⚠️  Some tests failed. Please check the errors above.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)