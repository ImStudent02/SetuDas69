"""Unit tests for Alpha Vantage data loader."""

import unittest
from unittest.mock import Mock, patch, MagicMock
import pandas as pd
import numpy as np
from datetime import datetime
import requests
import json

from src.data.alpha_vantage_loader import AlphaVantageLoader
from src.utils.exceptions import DataLoadingError


class TestAlphaVantageLoader(unittest.TestCase):
    """Test cases for AlphaVantageLoader."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = {
            'api_key': 'test_api_key',
            'rate_limit': 5,
            'timeout': 30,
            'retry_attempts': 3
        }
        self.loader = AlphaVantageLoader(self.config)
    
    def test_init_without_api_key(self):
        """Test initialization without API key raises error."""
        with self.assertRaises(DataLoadingError):
            AlphaVantageLoader({})
    
    def test_init_with_config(self):
        """Test initialization with configuration."""
        loader = AlphaVantageLoader(self.config)
        self.assertEqual(loader.api_key, 'test_api_key')
        self.assertEqual(loader.rate_limit, 5)
        self.assertEqual(loader.timeout, 30)
        self.assertEqual(loader.retry_attempts, 3)
    
    @patch('src.data.alpha_vantage_loader.requests.get')
    def test_fetch_daily_data_success(self, mock_get):
        """Test successful daily data fetching."""
        # Mock API response
        mock_response = Mock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {
            'Time Series (Daily)': {
                '2023-01-03': {
                    '1. open': '100.00',
                    '2. high': '105.00',
                    '3. low': '99.00',
                    '4. close': '104.00',
                    '5. adjusted close': '104.00',
                    '6. volume': '1000000'
                },
                '2023-01-02': {
                    '1. open': '98.00',
                    '2. high': '102.00',
                    '3. low': '97.00',
                    '4. close': '100.00',
                    '5. adjusted close': '100.00',
                    '6. volume': '800000'
                }
            }
        }
        mock_get.return_value = mock_response
        
        # Test the method
        result = self.loader._fetch_daily_data('AAPL', '2023-01-01', '2023-01-03')
        
        # Verify results
        self.assertIsInstance(result, pd.DataFrame)
        self.assertEqual(len(result), 2)
        self.assertIn('open', result.columns)
        self.assertIn('high', result.columns)
        self.assertIn('low', result.columns)
        self.assertIn('close', result.columns)
        self.assertIn('volume', result.columns)
        self.assertIn('adjusted_close', result.columns)
        
        # Check data types
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(result.index))
        self.assertTrue(pd.api.types.is_numeric_dtype(result['open']))
        self.assertTrue(pd.api.types.is_numeric_dtype(result['volume']))
    
    @patch('src.data.alpha_vantage_loader.requests.get')
    def test_fetch_daily_data_api_error(self, mock_get):
        """Test daily data fetching with API error."""
        # Mock API error response
        mock_response = Mock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {
            'Error Message': 'Invalid API call. Please retry or visit the documentation'
        }
        mock_get.return_value = mock_response
        
        # Test the method
        with self.assertRaises(DataLoadingError):
            self.loader._fetch_daily_data('INVALID', '2023-01-01', '2023-01-03')
    
    @patch('src.data.alpha_vantage_loader.requests.get')
    def test_fetch_intraday_data_success(self, mock_get):
        """Test successful intraday data fetching."""
        # Mock API response
        mock_response = Mock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {
            'Time Series (60min)': {
                '2023-01-03 16:00:00': {
                    '1. open': '104.00',
                    '2. high': '105.00',
                    '3. low': '103.50',
                    '4. close': '104.50',
                    '5. volume': '100000'
                },
                '2023-01-03 15:00:00': {
                    '1. open': '103.00',
                    '2. high': '104.50',
                    '3. low': '102.50',
                    '4. close': '104.00',
                    '5. volume': '120000'
                },
                '2023-01-03 14:00:00': {
                    '1. open': '102.00',
                    '2. high': '103.50',
                    '3. low': '101.50',
                    '4. close': '103.00',
                    '5. volume': '90000'
                }
            }
        }
        mock_get.return_value = mock_response
        
        # Test the method
        result = self.loader._fetch_intraday_data('AAPL', '2023-01-03', '2023-01-03')
        
        # Verify results
        self.assertIsInstance(result, pd.DataFrame)
        self.assertEqual(len(result), 1)  # Should aggregate to 1 day
        self.assertIn('open', result.columns)
        self.assertIn('high', result.columns)
        self.assertIn('low', result.columns)
        self.assertIn('close', result.columns)
        self.assertIn('volume', result.columns)
        
        # Check aggregation logic
        self.assertEqual(result.iloc[0]['open'], 102.00)  # First open
        self.assertEqual(result.iloc[0]['high'], 105.00)  # Max high
        self.assertEqual(result.iloc[0]['low'], 101.50)   # Min low
        self.assertEqual(result.iloc[0]['close'], 104.50) # Last close
        self.assertEqual(result.iloc[0]['volume'], 310000) # Sum volume
    
    @patch('src.data.alpha_vantage_loader.time.sleep')
    @patch('src.data.alpha_vantage_loader.requests.get')
    def test_rate_limiting(self, mock_get, mock_sleep):
        """Test rate limiting functionality."""
        # Mock successful response
        mock_response = Mock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {'test': 'data'}
        mock_get.return_value = mock_response
        
        # Set a low rate limit for testing
        self.loader.rate_limit = 2
        
        # Make requests that should trigger rate limiting
        params = {'test': 'params'}
        
        # First two requests should go through
        self.loader._make_api_request(params)
        self.loader._make_api_request(params)
        
        # Third request should trigger rate limiting
        with patch('src.data.alpha_vantage_loader.time.time') as mock_time:
            mock_time.side_effect = [0, 0, 30, 30, 30]  # Simulate time progression
            self.loader._make_api_request(params)
            
            # Should have called sleep due to rate limiting
            mock_sleep.assert_called()
    
    @patch('src.data.alpha_vantage_loader.requests.get')
    def test_retry_logic(self, mock_get):
        """Test retry logic on request failures."""
        # Mock failed requests followed by success
        mock_response_fail = Mock()
        mock_response_fail.raise_for_status.side_effect = requests.exceptions.RequestException("Network error")
        
        mock_response_success = Mock()
        mock_response_success.raise_for_status.return_value = None
        mock_response_success.json.return_value = {'test': 'data'}
        
        mock_get.side_effect = [mock_response_fail, mock_response_fail, mock_response_success]
        
        # Test retry logic
        with patch('src.data.alpha_vantage_loader.time.sleep'):
            result = self.loader._make_api_request({'test': 'params'})
            self.assertEqual(result, {'test': 'data'})
            self.assertEqual(mock_get.call_count, 3)
    
    @patch('src.data.alpha_vantage_loader.requests.get')
    def test_retry_exhaustion(self, mock_get):
        """Test behavior when all retry attempts are exhausted."""
        # Mock all requests to fail
        mock_response = Mock()
        mock_response.raise_for_status.side_effect = requests.exceptions.RequestException("Network error")
        mock_get.return_value = mock_response
        
        # Test that DataLoadingError is raised after exhausting retries
        with patch('src.data.alpha_vantage_loader.time.sleep'):
            with self.assertRaises(DataLoadingError):
                self.loader._make_api_request({'test': 'params'})
            
            self.assertEqual(mock_get.call_count, 3)  # Should retry 3 times
    
    def test_filter_by_date_range(self):
        """Test date range filtering."""
        # Create test data
        dates = pd.date_range('2023-01-01', '2023-01-10', freq='D')
        data = pd.DataFrame({
            'open': range(len(dates)),
            'close': range(len(dates))
        }, index=dates)
        
        # Test filtering
        filtered = self.loader._filter_by_date_range(data, '2023-01-03', '2023-01-07')
        
        # Verify results
        self.assertEqual(len(filtered), 5)
        self.assertEqual(filtered.index.min(), pd.to_datetime('2023-01-03'))
        self.assertEqual(filtered.index.max(), pd.to_datetime('2023-01-07'))
    
    def test_process_alpha_vantage_data(self):
        """Test data processing and validation."""
        # Create test data with some invalid entries
        data = pd.DataFrame({
            'open': [100.0, 'invalid', 102.0, 103.0],
            'high': [105.0, 101.0, 107.0, 104.0],  # Second row has high < open (invalid)
            'low': [99.0, 98.0, 101.0, 102.0],
            'close': [104.0, 100.0, 106.0, 103.5],
            'volume': [1000, 2000, -500, 1500],  # Third row has negative volume
            'adjusted_close': [104.0, 100.0, 106.0, 103.5]
        }, index=pd.date_range('2023-01-01', periods=4))
        
        # Process the data
        processed = self.loader._process_alpha_vantage_data(data)
        
        # Verify that invalid data was handled
        self.assertTrue(len(processed) <= len(data))  # Some rows may be removed
        self.assertTrue(all(processed['volume'] >= 0))  # No negative volumes
        self.assertTrue(all(processed['high'] >= processed['low']))  # Valid OHLC
        self.assertTrue(all(processed['high'] >= processed['open']))
        self.assertTrue(all(processed['high'] >= processed['close']))
    
    @patch('src.data.alpha_vantage_loader.requests.get')
    def test_validate_api_key_valid(self, mock_get):
        """Test API key validation with valid key."""
        # Mock successful response
        mock_response = Mock()
        mock_response.json.return_value = {
            'Time Series (1min)': {'test': 'data'}
        }
        mock_get.return_value = mock_response
        
        result = self.loader.validate_api_key()
        self.assertTrue(result)
    
    @patch('src.data.alpha_vantage_loader.requests.get')
    def test_validate_api_key_invalid(self, mock_get):
        """Test API key validation with invalid key."""
        # Mock error response
        mock_response = Mock()
        mock_response.json.return_value = {
            'Error Message': 'Invalid API call. Please retry or visit the documentation'
        }
        mock_get.return_value = mock_response
        
        result = self.loader.validate_api_key()
        self.assertFalse(result)
    
    @patch.object(AlphaVantageLoader, '_fetch_daily_data')
    @patch.object(AlphaVantageLoader, '_fetch_intraday_data')
    def test_load_data_short_period(self, mock_intraday, mock_daily):
        """Test load_data chooses intraday for short periods."""
        # Mock return data
        mock_data = pd.DataFrame({
            'open': [100.0], 'high': [105.0], 'low': [99.0],
            'close': [104.0], 'volume': [1000], 'adjusted_close': [104.0]
        }, index=pd.date_range('2023-01-01', periods=1))
        
        mock_intraday.return_value = mock_data
        
        # Test with short date range (should use intraday)
        result = self.loader.load_data('AAPL', '2023-01-01', '2023-01-05')
        
        mock_intraday.assert_called_once()
        mock_daily.assert_not_called()
    
    @patch.object(AlphaVantageLoader, '_fetch_daily_data')
    @patch.object(AlphaVantageLoader, '_fetch_intraday_data')
    def test_load_data_long_period(self, mock_intraday, mock_daily):
        """Test load_data chooses daily for long periods."""
        # Mock return data
        mock_data = pd.DataFrame({
            'open': [100.0], 'high': [105.0], 'low': [99.0],
            'close': [104.0], 'volume': [1000], 'adjusted_close': [104.0]
        }, index=pd.date_range('2023-01-01', periods=1))
        
        mock_daily.return_value = mock_data
        
        # Test with long date range (should use daily)
        result = self.loader.load_data('AAPL', '2023-01-01', '2023-06-01')
        
        mock_daily.assert_called_once()
        mock_intraday.assert_not_called()
    
    @patch('src.data.alpha_vantage_loader.requests.get')
    def test_get_company_overview(self, mock_get):
        """Test company overview retrieval."""
        # Mock API response
        mock_response = Mock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {
            'Symbol': 'AAPL',
            'Name': 'Apple Inc.',
            'Description': 'Apple Inc. designs, manufactures, and markets smartphones...',
            'Exchange': 'NASDAQ',
            'Currency': 'USD',
            'Country': 'USA',
            'Sector': 'Technology',
            'Industry': 'Consumer Electronics',
            'MarketCapitalization': '2800000000000'
        }
        mock_get.return_value = mock_response
        
        result = self.loader.get_company_overview('AAPL')
        
        self.assertEqual(result['Symbol'], 'AAPL')
        self.assertEqual(result['Name'], 'Apple Inc.')
        self.assertEqual(result['Sector'], 'Technology')
    
    def test_data_validation_inheritance(self):
        """Test that Alpha Vantage loader inherits validation from base class."""
        # Create test data with sufficient records (30+ required)
        dates = pd.date_range('2023-01-01', periods=35)
        test_data = pd.DataFrame({
            'open': np.random.uniform(100, 110, len(dates)),
            'high': np.random.uniform(105, 115, len(dates)),
            'low': np.random.uniform(95, 105, len(dates)),
            'close': np.random.uniform(100, 110, len(dates)),
            'volume': np.random.randint(1000, 5000, len(dates)),
            'adjusted_close': np.random.uniform(100, 110, len(dates))
        }, index=dates)
        
        # Ensure OHLC relationships are valid
        test_data['high'] = np.maximum.reduce([test_data['open'], test_data['high'], 
                                              test_data['low'], test_data['close']])
        test_data['low'] = np.minimum.reduce([test_data['open'], test_data['high'], 
                                             test_data['low'], test_data['close']])
        
        # Test validation
        result = self.loader.validate_data(test_data)
        self.assertTrue(result)
        
        # Test with insufficient data
        small_data = test_data.iloc[:5]  # Only 5 rows (less than 30)
        with self.assertRaises(Exception):  # Should raise ValidationError
            self.loader.validate_data(small_data)


if __name__ == '__main__':
    unittest.main()