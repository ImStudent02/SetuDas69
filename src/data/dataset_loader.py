"""Dataset loader specifically for the Dataset/Stocks/ directory format."""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Any
from datetime import datetime, timedelta
import os

from src.utils.logging import get_logger
from src.utils.exceptions import DataLoadingError

logger = get_logger(__name__)


class DatasetStockLoader:
    """Loader for the local stock dataset in Dataset/Stocks/ directory."""
    
    def __init__(self, dataset_path: str = "Dataset/Stocks"):
        self.dataset_path = Path(dataset_path)
        
        if not self.dataset_path.exists():
            raise DataLoadingError(f"Dataset directory not found: {dataset_path}")
        
        logger.info(f"Initialized DatasetStockLoader with path: {dataset_path}")
    
    def get_available_symbols(self) -> List[str]:
        """Get list of all available stock symbols in the dataset."""
        try:
            stock_files = list(self.dataset_path.glob("*.us.txt"))
            symbols = [f.stem.replace('.us', '').upper() for f in stock_files]
            symbols.sort()
            
            logger.info(f"Found {len(symbols)} available symbols")
            return symbols
            
        except Exception as e:
            logger.error(f"Failed to get available symbols: {e}")
            raise DataLoadingError(f"Failed to get available symbols: {e}")
    
    def load_stock_data(self, symbol: str, 
                       start_date: Optional[str] = None,
                       end_date: Optional[str] = None) -> pd.DataFrame:
        """Load stock data for a specific symbol.
        
        Args:
            symbol: Stock symbol (e.g., 'AAPL')
            start_date: Start date in YYYY-MM-DD format (optional)
            end_date: End date in YYYY-MM-DD format (optional)
            
        Returns:
            DataFrame with OHLCV data
        """
        try:
            # Construct file path
            file_path = self.dataset_path / f"{symbol.lower()}.us.txt"
            
            if not file_path.exists():
                raise DataLoadingError(f"Stock data file not found: {file_path}")
            
            # Load data
            data = pd.read_csv(file_path)
            
            # Validate required columns
            required_columns = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
            missing_columns = [col for col in required_columns if col not in data.columns]
            
            if missing_columns:
                raise DataLoadingError(f"Missing required columns: {missing_columns}")
            
            # Convert Date column to datetime and set as index
            data['Date'] = pd.to_datetime(data['Date'])
            data.set_index('Date', inplace=True)
            
            # Rename columns to standard format
            data.columns = [col.lower() for col in data.columns]
            
            # Remove OpenInt column if it exists
            if 'openint' in data.columns:
                data = data.drop('openint', axis=1)
            
            # Sort by date
            data = data.sort_index()
            
            # Filter by date range if specified
            if start_date:
                start_date_dt = pd.to_datetime(start_date)
                data = data[data.index >= start_date_dt]
            
            if end_date:
                end_date_dt = pd.to_datetime(end_date)
                data = data[data.index <= end_date_dt]
            
            # Validate data quality
            self._validate_data_quality(data, symbol)
            
            logger.info(f"Loaded {len(data)} records for {symbol} from {data.index.min().date()} to {data.index.max().date()}")
            return data
            
        except Exception as e:
            logger.error(f"Failed to load data for {symbol}: {e}")
            raise DataLoadingError(f"Failed to load data for {symbol}: {e}")
    
    def _validate_data_quality(self, data: pd.DataFrame, symbol: str) -> None:
        """Validate the quality of loaded data."""
        try:
            # Check for minimum data points
            if len(data) < 100:
                logger.warning(f"Limited data for {symbol}: only {len(data)} records")
            
            # Check for missing values
            missing_pct = data.isnull().sum().sum() / (len(data) * len(data.columns)) * 100
            if missing_pct > 5:
                logger.warning(f"High missing data percentage for {symbol}: {missing_pct:.2f}%")
            
            # Check for invalid prices (negative or zero)
            price_columns = ['open', 'high', 'low', 'close']
            for col in price_columns:
                if col in data.columns:
                    invalid_prices = (data[col] <= 0).sum()
                    if invalid_prices > 0:
                        logger.warning(f"Found {invalid_prices} invalid prices in {col} for {symbol}")
            
            # Check for OHLC consistency
            if all(col in data.columns for col in price_columns):
                # High should be >= Open, Close, Low
                high_violations = ((data['high'] < data['open']) | 
                                 (data['high'] < data['close']) | 
                                 (data['high'] < data['low'])).sum()
                
                # Low should be <= Open, Close, High
                low_violations = ((data['low'] > data['open']) | 
                                (data['low'] > data['close']) | 
                                (data['low'] > data['high'])).sum()
                
                if high_violations > 0:
                    logger.warning(f"Found {high_violations} OHLC high violations for {symbol}")
                
                if low_violations > 0:
                    logger.warning(f"Found {low_violations} OHLC low violations for {symbol}")
            
            # Check for volume consistency
            if 'volume' in data.columns:
                negative_volume = (data['volume'] < 0).sum()
                if negative_volume > 0:
                    logger.warning(f"Found {negative_volume} negative volume entries for {symbol}")
            
            logger.debug(f"Data quality validation completed for {symbol}")
            
        except Exception as e:
            logger.error(f"Data quality validation failed for {symbol}: {e}")
            # Don't raise exception for validation failures, just log warnings
    
    def get_stock_info(self, symbol: str) -> Dict[str, Any]:
        """Get basic information about a stock's data."""
        try:
            data = self.load_stock_data(symbol)
            
            info = {
                'symbol': symbol.upper(),
                'total_records': len(data),
                'date_range': {
                    'start': str(data.index.min().date()),
                    'end': str(data.index.max().date()),
                    'days': (data.index.max() - data.index.min()).days
                },
                'price_statistics': {
                    'min_close': float(data['close'].min()),
                    'max_close': float(data['close'].max()),
                    'mean_close': float(data['close'].mean()),
                    'std_close': float(data['close'].std()),
                    'latest_close': float(data['close'].iloc[-1])
                },
                'volume_statistics': {
                    'min_volume': int(data['volume'].min()) if 'volume' in data.columns else None,
                    'max_volume': int(data['volume'].max()) if 'volume' in data.columns else None,
                    'mean_volume': int(data['volume'].mean()) if 'volume' in data.columns else None
                },
                'data_quality': {
                    'missing_values': int(data.isnull().sum().sum()),
                    'missing_percentage': float(data.isnull().sum().sum() / (len(data) * len(data.columns)) * 100)
                }
            }
            
            return info
            
        except Exception as e:
            logger.error(f"Failed to get stock info for {symbol}: {e}")
            raise DataLoadingError(f"Failed to get stock info for {symbol}: {e}")
    
    def load_multiple_stocks(self, symbols: List[str], 
                           start_date: Optional[str] = None,
                           end_date: Optional[str] = None) -> Dict[str, pd.DataFrame]:
        """Load data for multiple stocks.
        
        Args:
            symbols: List of stock symbols
            start_date: Start date in YYYY-MM-DD format (optional)
            end_date: End date in YYYY-MM-DD format (optional)
            
        Returns:
            Dictionary mapping symbol to DataFrame
        """
        results = {}
        
        for symbol in symbols:
            try:
                data = self.load_stock_data(symbol, start_date, end_date)
                results[symbol.upper()] = data
                logger.info(f"Successfully loaded {symbol}")
            except Exception as e:
                logger.error(f"Failed to load {symbol}: {e}")
                continue
        
        logger.info(f"Loaded data for {len(results)}/{len(symbols)} stocks")
        return results
    
    def get_dataset_summary(self) -> Dict[str, Any]:
        """Get summary statistics for the entire dataset."""
        try:
            available_symbols = self.get_available_symbols()
            
            # Sample a subset for analysis (to avoid loading all files)
            sample_size = min(50, len(available_symbols))
            sample_symbols = available_symbols[:sample_size]
            
            total_records = 0
            date_ranges = []
            price_ranges = []
            
            for symbol in sample_symbols:
                try:
                    info = self.get_stock_info(symbol)
                    total_records += info['total_records']
                    date_ranges.append((info['date_range']['start'], info['date_range']['end']))
                    price_ranges.append((info['price_statistics']['min_close'], 
                                       info['price_statistics']['max_close']))
                except:
                    continue
            
            # Calculate summary statistics
            earliest_date = min(date_ranges, key=lambda x: x[0])[0] if date_ranges else None
            latest_date = max(date_ranges, key=lambda x: x[1])[1] if date_ranges else None
            
            min_price = min(price_ranges, key=lambda x: x[0])[0] if price_ranges else None
            max_price = max(price_ranges, key=lambda x: x[1])[1] if price_ranges else None
            
            summary = {
                'total_symbols': len(available_symbols),
                'sampled_symbols': len(sample_symbols),
                'estimated_total_records': total_records * (len(available_symbols) / len(sample_symbols)),
                'date_range': {
                    'earliest': earliest_date,
                    'latest': latest_date
                },
                'price_range': {
                    'minimum': min_price,
                    'maximum': max_price
                },
                'sample_symbols': sample_symbols[:10]  # First 10 as examples
            }
            
            return summary
            
        except Exception as e:
            logger.error(f"Failed to get dataset summary: {e}")
            raise DataLoadingError(f"Failed to get dataset summary: {e}")


def main():
    """Test the dataset loader."""
    print("🧪 Testing Dataset Stock Loader")
    print("=" * 40)
    
    try:
        # Initialize loader
        loader = DatasetStockLoader()
        
        # Get dataset summary
        print("📊 Getting dataset summary...")
        summary = loader.get_dataset_summary()
        
        print(f"✅ Dataset Summary:")
        print(f"   Total symbols: {summary['total_symbols']}")
        print(f"   Estimated records: {summary['estimated_total_records']:,.0f}")
        print(f"   Date range: {summary['date_range']['earliest']} to {summary['date_range']['latest']}")
        print(f"   Price range: ${summary['price_range']['minimum']:.2f} to ${summary['price_range']['maximum']:.2f}")
        print(f"   Sample symbols: {', '.join(summary['sample_symbols'])}")
        
        # Test loading a specific stock
        print(f"\n📈 Testing AAPL data loading...")
        aapl_data = loader.load_stock_data('aapl')
        print(f"✅ AAPL data loaded: {len(aapl_data)} records")
        print(f"📅 Date range: {aapl_data.index.min().date()} to {aapl_data.index.max().date()}")
        print(f"💰 Latest price: ${aapl_data['close'].iloc[-1]:.2f}")
        
        print(f"\n🎉 Dataset loader test completed successfully!")
        
    except Exception as e:
        print(f"❌ Dataset loader test failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()