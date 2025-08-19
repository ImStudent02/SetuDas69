"""Example usage of Alpha Vantage data loader."""

import os
import sys
from datetime import datetime, timedelta

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.data.alpha_vantage_loader import AlphaVantageLoader
from src.utils.exceptions import DataLoadingError


def main():
    """Demonstrate Alpha Vantage loader usage."""
    
    # Configuration for Alpha Vantage
    # Note: You need to get a free API key from https://www.alphavantage.co/support/#api-key
    config = {
        'api_key': 'YOUR_API_KEY_HERE',  # Replace with your actual API key
        'rate_limit': 5,  # Free tier allows 5 requests per minute
        'timeout': 30,
        'retry_attempts': 3
    }
    
    # Check if API key is provided
    if config['api_key'] == 'YOUR_API_KEY_HERE':
        print("Please set your Alpha Vantage API key in the config dictionary")
        print("You can get a free API key from: https://www.alphavantage.co/support/#api-key")
        return
    
    try:
        # Initialize the loader
        print("Initializing Alpha Vantage loader...")
        loader = AlphaVantageLoader(config)
        
        # Validate API key
        print("Validating API key...")
        if not loader.validate_api_key():
            print("Invalid API key. Please check your configuration.")
            return
        print("API key is valid!")
        
        # Define date range (last 30 days for demo)
        end_date = datetime.now().strftime('%Y-%m-%d')
        start_date = (datetime.now() - timedelta(days=30)).strftime('%Y-%m-%d')
        
        # Load data for Apple stock
        symbol = 'AAPL'
        print(f"Loading data for {symbol} from {start_date} to {end_date}...")
        
        data = loader.load_data(symbol, start_date, end_date)
        
        print(f"Successfully loaded {len(data)} records")
        print("\nData summary:")
        print(data.describe())
        
        print(f"\nFirst 5 rows:")
        print(data.head())
        
        print(f"\nLast 5 rows:")
        print(data.tail())
        
        # Get company overview
        print(f"\nGetting company overview for {symbol}...")
        try:
            overview = loader.get_company_overview(symbol)
            print(f"Company: {overview.get('Name', 'N/A')}")
            print(f"Sector: {overview.get('Sector', 'N/A')}")
            print(f"Industry: {overview.get('Industry', 'N/A')}")
            print(f"Market Cap: ${overview.get('MarketCapitalization', 'N/A')}")
        except DataLoadingError as e:
            print(f"Could not get company overview: {e}")
        
        # Demonstrate data validation
        print(f"\nValidating data quality...")
        is_valid = loader.validate_data(data)
        print(f"Data validation result: {'PASSED' if is_valid else 'FAILED'}")
        
        # Show data info
        print(f"\nData information:")
        print(f"Date range: {data.index.min()} to {data.index.max()}")
        print(f"Columns: {list(data.columns)}")
        print(f"Data types:")
        for col, dtype in data.dtypes.items():
            print(f"  {col}: {dtype}")
        
        print(f"\nExample completed successfully!")
        
    except DataLoadingError as e:
        print(f"Data loading error: {e}")
    except Exception as e:
        print(f"Unexpected error: {e}")


if __name__ == "__main__":
    main()