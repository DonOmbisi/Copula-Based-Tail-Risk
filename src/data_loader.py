"""
Data Loading Module
Handles data loading, preprocessing, and basic data utilities
"""
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from typing import Optional, List, Tuple, Dict, Union
import warnings

class DataLoader:
    """
    Data loading and preprocessing utilities for financial data.
    
    Features:
    - Download market data from Yahoo Finance
    - Calculate returns and basic statistics
    - Data cleaning and validation
    - Resampling and frequency conversion
    """
    
    def __init__(self, cache_dir: Optional[str] = None):
        """
        Initialize data loader.
        
        Parameters:
        -----------
        cache_dir : str, optional
            Directory to cache downloaded data
        """
        self.cache_dir = cache_dir
        self.data = None
        self.returns = None
        
    def download_data(self, tickers: List[str], 
                     start_date: Optional[datetime] = None,
                     end_date: Optional[datetime] = None,
                     period: str = "5y") -> pd.DataFrame:
        """
        Download historical price data from Yahoo Finance.
        
        Parameters:
        -----------
        tickers : list
            List of ticker symbols
        start_date : datetime, optional
            Start date for data download
        end_date : datetime, optional
            End date for data download
        period : str
            Period if start/end dates not provided (e.g., "1y", "5y", "max")
            
        Returns:
        --------
        pd.DataFrame with adjusted close prices
        """
        if end_date is None:
            end_date = datetime.now()
        if start_date is None:
            start_date = end_date - timedelta(days=5*365)  # Default 5 years
        
        print(f"Downloading data for {len(tickers)} assets...")
        print(f"Period: {start_date.date()} to {end_date.date()}")
        
        try:
            # Download data
            data = yf.download(tickers, start=start_date, end=end_date)
            
            # Extract adjusted close prices - handle different data structures
            if 'Adj Close' in data.columns:
                data = data['Adj Close']
            elif 'Close' in data.columns:
                data = data['Close']
            else:
                # For single ticker, data might be a Series
                if len(tickers) == 1:
                    data = data['Close'].to_frame()
                else:
                    raise ValueError("Could not find price data in downloaded data")
            
            # Check for missing data
            missing_tickers = []
            for ticker in tickers:
                if ticker not in data.columns or data[ticker].isna().all():
                    missing_tickers.append(ticker)
            
            if missing_tickers:
                warnings.warn(f"Could not download data for: {missing_tickers}")
                # Remove missing tickers
                data = data.drop(columns=missing_tickers, errors='ignore')
            
            self.data = data
            print(f"Successfully downloaded data for {len(data.columns)} assets")
            print(f"Date range: {data.index[0].date()} to {data.index[-1].date()}")
            print(f"Total observations: {len(data)}")
            
            return data
            
        except Exception as e:
            raise RuntimeError(f"Failed to download data: {e}")
    
    def calculate_returns(self, data: Optional[pd.DataFrame] = None,
                         method: str = "simple",
                         drop_na: bool = True) -> pd.DataFrame:
        """
        Calculate returns from price data.
        
        Parameters:
        -----------
        data : pd.DataFrame, optional
            Price data (uses self.data if not provided)
        method : str
            "simple" for simple returns, "log" for log returns
        drop_na : bool
            Whether to drop NaN values
            
        Returns:
        --------
        pd.DataFrame with returns
        """
        if data is None:
            data = self.data
        
        if data is None:
            raise ValueError("No price data available. Please download data first.")
        
        if method == "simple":
            returns = data.pct_change()
        elif method == "log":
            returns = np.log(data / data.shift(1))
        else:
            raise ValueError("method must be 'simple' or 'log'")
        
        if drop_na:
            returns = returns.dropna()
        
        self.returns = returns
        return returns
    
    def get_summary_statistics(self, data: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Calculate summary statistics for returns or prices.
        
        Parameters:
        -----------
        data : pd.DataFrame, optional
            Data to analyze (uses self.returns if not provided)
            
        Returns:
        --------
        pd.DataFrame with summary statistics
        """
        if data is None:
            data = self.returns
        
        if data is None:
            raise ValueError("No data available. Please load data first.")
        
        stats_dict = {}
        
        for column in data.columns:
            series = data[column].dropna()
            
            stats_dict[column] = {
                'count': len(series),
                'mean': series.mean(),
                'std': series.std(),
                'min': series.min(),
                'max': series.max(),
                'skewness': series.skew(),
                'kurtosis': series.kurtosis(),
                'q1%': series.quantile(0.01),
                'q5%': series.quantile(0.05),
                'q95%': series.quantile(0.95),
                'q99%': series.quantile(0.99)
            }
        
        return pd.DataFrame(stats_dict).T
    
    def clean_data(self, data: pd.DataFrame, 
                   max_missing_pct: float = 0.1,
                   fill_method: str = "forward") -> pd.DataFrame:
        """
        Clean data by handling missing values and outliers.
        
        Parameters:
        -----------
        data : pd.DataFrame
            Data to clean
        max_missing_pct : float
            Maximum percentage of missing values allowed per column
        fill_method : str
            Method to fill missing values ("forward", "backward", "mean")
            
        Returns:
        --------
        pd.DataFrame with cleaned data
        """
        # Check missing values
        missing_pct = data.isna().sum() / len(data)
        columns_to_drop = missing_pct[missing_pct > max_missing_pct].index.tolist()
        
        if columns_to_drop:
            print(f"Dropping columns with >{max_missing_pct*100:.0f}% missing data: {columns_to_drop}")
            data = data.drop(columns=columns_to_drop)
        
        # Fill missing values
        if fill_method == "forward":
            data = data.fillna(method='ffill')
        elif fill_method == "backward":
            data = data.fillna(method='bfill')
        elif fill_method == "mean":
            data = data.fillna(data.mean())
        
        # Remove any remaining NaN values
        data = data.dropna()
        
        return data
    
    def resample_data(self, data: pd.DataFrame, 
                     frequency: str = "M",
                     method: str = "last") -> pd.DataFrame:
        """
        Resample data to different frequency.
        
        Parameters:
        -----------
        data : pd.DataFrame
            Data to resample
        frequency : str
            Target frequency ("D", "W", "M", "Q", "Y")
        method : str
            Aggregation method ("last", "first", "mean", "sum")
            
        Returns:
        --------
        pd.DataFrame with resampled data
        """
        if method == "last":
            return data.resample(frequency).last()
        elif method == "first":
            return data.resample(frequency).first()
        elif method == "mean":
            return data.resample(frequency).mean()
        elif method == "sum":
            return data.resample(frequency).sum()
        else:
            raise ValueError("method must be 'last', 'first', 'mean', or 'sum'")
    
    def detect_outliers(self, data: pd.DataFrame, 
                       method: str = "iqr",
                       threshold: float = 3.0) -> Dict[str, pd.Series]:
        """
        Detect outliers in the data.
        
        Parameters:
        -----------
        data : pd.DataFrame
            Data to check for outliers
        method : str
            Detection method ("iqr", "zscore", "modified_zscore")
        threshold : float
            Threshold for outlier detection
            
        Returns:
        --------
        dict with outlier indicators for each column
        """
        outliers = {}
        
        for column in data.columns:
            series = data[column].dropna()
            
            if method == "iqr":
                Q1 = series.quantile(0.25)
                Q3 = series.quantile(0.75)
                IQR = Q3 - Q1
                outliers[column] = (series < (Q1 - 1.5 * IQR)) | (series > (Q3 + 1.5 * IQR))
            
            elif method == "zscore":
                z_scores = np.abs((series - series.mean()) / series.std())
                outliers[column] = z_scores > threshold
            
            elif method == "modified_zscore":
                median = series.median()
                mad = np.median(np.abs(series - median))
                modified_z_scores = 0.6745 * (series - median) / mad
                outliers[column] = np.abs(modified_z_scores) > threshold
        
        return outliers
    
    def split_data(self, data: pd.DataFrame, 
                   train_ratio: float = 0.7,
                   val_ratio: float = 0.15) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data into train, validation, and test sets.
        
        Parameters:
        -----------
        data : pd.DataFrame
            Data to split
        train_ratio : float
            Ratio for training set
        val_ratio : float
            Ratio for validation set
            
        Returns:
        --------
        tuple of (train_data, val_data, test_data)
        """
        n = len(data)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))
        
        train_data = data.iloc[:train_end]
        val_data = data.iloc[train_end:val_end]
        test_data = data.iloc[val_end:]
        
        print(f"Train set: {len(train_data)} observations ({train_end/data.index[0].date()} to {train_data.index[-1].date()})")
        print(f"Val set: {len(val_data)} observations ({val_data.index[0].date()} to {val_data.index[-1].date()})")
        print(f"Test set: {len(test_data)} observations ({test_data.index[0].date()} to {test_data.index[-1].date()})")
        
        return train_data, val_data, test_data
    
    def save_data(self, data: pd.DataFrame, filepath: str):
        """
        Save data to file.
        
        Parameters:
        -----------
        data : pd.DataFrame
            Data to save
        filepath : str
            File path
        """
        if filepath.endswith('.csv'):
            data.to_csv(filepath)
        elif filepath.endswith('.parquet'):
            data.to_parquet(filepath)
        elif filepath.endswith('.pkl'):
            data.to_pickle(filepath)
        else:
            raise ValueError("Unsupported file format. Use .csv, .parquet, or .pkl")
        
        print(f"Data saved to {filepath}")
    
    def load_data(self, filepath: str) -> pd.DataFrame:
        """
        Load data from file.
        
        Parameters:
        -----------
        filepath : str
            File path
            
        Returns:
        --------
        pd.DataFrame with loaded data
        """
        if filepath.endswith('.csv'):
            data = pd.read_csv(filepath, index_col=0, parse_dates=True)
        elif filepath.endswith('.parquet'):
            data = pd.read_parquet(filepath)
        elif filepath.endswith('.pkl'):
            data = pd.read_pickle(filepath)
        else:
            raise ValueError("Unsupported file format. Use .csv, .parquet, or .pkl")
        
        print(f"Data loaded from {filepath}")
        return data