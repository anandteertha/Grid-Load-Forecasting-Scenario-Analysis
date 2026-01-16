"""Feature engineering pipeline for time series data."""
import pandas as pd
import numpy as np
from typing import List, Optional
import holidays
from src.config import CONFIG


class FeatureEngineer:
    """Feature engineering for grid load forecasting."""
    
    def __init__(self, version: str = "v1.0"):
        self.version = version
        self.config = CONFIG.get('feature_engineering', {})
        self.lag_features = self.config.get('lag_features', [1, 2, 3, 6, 12, 24, 48])
        self.rolling_windows = self.config.get('rolling_windows', [6, 12, 24, 168])
        self.include_seasonality = self.config.get('include_seasonality', True)
        self.include_holidays = self.config.get('include_holidays', True)
    
    def create_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create time-based features."""
        df = df.copy()
        
        df['hour'] = df.index.hour
        df['day_of_week'] = df.index.dayofweek
        df['month'] = df.index.month
        df['day_of_year'] = df.index.dayofyear
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        # Cyclical encoding for periodic features
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['day_of_week_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_of_week_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        return df
    
    def create_lag_features(self, df: pd.DataFrame, target_col: str = 'load_mw') -> pd.DataFrame:
        """Create lagged features."""
        df = df.copy()
        
        for lag in self.lag_features:
            df[f'lag_{lag}h'] = df[target_col].shift(lag)
        
        return df
    
    def create_rolling_features(self, df: pd.DataFrame, target_col: str = 'load_mw') -> pd.DataFrame:
        """Create rolling window statistics."""
        df = df.copy()
        
        for window in self.rolling_windows:
            df[f'rolling_mean_{window}h'] = df[target_col].rolling(window=window, min_periods=1).mean()
            df[f'rolling_std_{window}h'] = df[target_col].rolling(window=window, min_periods=1).std().fillna(0)
            df[f'rolling_min_{window}h'] = df[target_col].rolling(window=window, min_periods=1).min()
            df[f'rolling_max_{window}h'] = df[target_col].rolling(window=window, min_periods=1).max()
        
        return df
    
    def add_holiday_features(self, df: pd.DataFrame, country: str = 'US') -> pd.DataFrame:
        """Add holiday indicators."""
        if not self.include_holidays:
            df['is_holiday'] = False
            return df
        
        df = df.copy()
        years = range(df.index.year.min(), df.index.year.max() + 1)
        
        if country == 'US':
            holiday_list = holidays.UnitedStates(years=years)
        else:
            holiday_list = holidays.country_holidays(country, years=years)
        
        df['is_holiday'] = df.index.date.astype(str).isin(
            [d.strftime('%Y-%m-%d') for d in holiday_list.keys()]
        )
        
        return df
    
    def create_seasonal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create seasonal decomposition features."""
        if not self.include_seasonality:
            return df
        
        df = df.copy()
        
        # Quarter
        df['quarter'] = df.index.quarter
        
        # Season (1=Spring, 2=Summer, 3=Fall, 4=Winter)
        month = df.index.month
        df['season'] = ((month % 12 + 3) // 3).astype(int)
        
        return df
    
    def transform(self, df: pd.DataFrame, target_col: str = 'load_mw') -> pd.DataFrame:
        """
        Apply full feature engineering pipeline.
        
        Args:
            df: DataFrame with datetime index and target column
            target_col: Name of the target variable column
        
        Returns:
            DataFrame with engineered features
        """
        df = df.copy()
        
        # Ensure datetime index
        if not isinstance(df.index, pd.DatetimeIndex):
            if 'timestamp' in df.columns:
                df.set_index('timestamp', inplace=True)
            else:
                raise ValueError("DataFrame must have datetime index or 'timestamp' column")
        
        # Time features
        df = self.create_time_features(df)
        
        # Lag features
        df = self.create_lag_features(df, target_col)
        
        # Rolling features
        df = self.create_rolling_features(df, target_col)
        
        # Holiday features
        if 'is_holiday' not in df.columns:
            df = self.add_holiday_features(df)
        
        # Seasonal features
        df = self.create_seasonal_features(df)
        
        return df
    
    def save_to_database(self, df: pd.DataFrame, session, batch_size: int = 1000):
        """Save processed data to database."""
        from src.database.models import ProcessedData
        
        # Select columns that match the database model
        feature_cols = [
            'load_mw', 'hour', 'day_of_week', 'month', 'day_of_year', 'is_weekend',
            'is_holiday', 'lag_1h', 'lag_2h', 'lag_3h', 'lag_6h', 'lag_12h', 
            'lag_24h', 'lag_48h', 'rolling_mean_6h', 'rolling_mean_12h', 
            'rolling_mean_24h', 'rolling_mean_168h', 'rolling_std_24h',
            'temperature_c', 'humidity'
        ]
        
        # Only include columns that exist
        available_cols = [col for col in feature_cols if col in df.columns]
        df_export = df[available_cols].reset_index()
        
        total_rows = len(df_export)
        for i in range(0, total_rows, batch_size):
            batch = df_export.iloc[i:i+batch_size]
            records = []
            
            for _, row in batch.iterrows():
                record_dict = {
                    'timestamp': row['timestamp'],
                    'load_mw': row.get('load_mw'),
                    'hour': int(row.get('hour', 0)) if pd.notna(row.get('hour')) else None,
                    'day_of_week': int(row.get('day_of_week', 0)) if pd.notna(row.get('day_of_week')) else None,
                    'month': int(row.get('month', 0)) if pd.notna(row.get('month')) else None,
                    'day_of_year': int(row.get('day_of_year', 0)) if pd.notna(row.get('day_of_year')) else None,
                    'is_weekend': bool(row.get('is_weekend', False)) if pd.notna(row.get('is_weekend')) else False,
                    'is_holiday': bool(row.get('is_holiday', False)) if pd.notna(row.get('is_holiday')) else False,
                    'lag_1h': float(row.get('lag_1h')) if pd.notna(row.get('lag_1h')) else None,
                    'lag_2h': float(row.get('lag_2h')) if pd.notna(row.get('lag_2h')) else None,
                    'lag_3h': float(row.get('lag_3h')) if pd.notna(row.get('lag_3h')) else None,
                    'lag_6h': float(row.get('lag_6h')) if pd.notna(row.get('lag_6h')) else None,
                    'lag_12h': float(row.get('lag_12h')) if pd.notna(row.get('lag_12h')) else None,
                    'lag_24h': float(row.get('lag_24h')) if pd.notna(row.get('lag_24h')) else None,
                    'lag_48h': float(row.get('lag_48h')) if pd.notna(row.get('lag_48h')) else None,
                    'rolling_mean_6h': float(row.get('rolling_mean_6h')) if pd.notna(row.get('rolling_mean_6h')) else None,
                    'rolling_mean_12h': float(row.get('rolling_mean_12h')) if pd.notna(row.get('rolling_mean_12h')) else None,
                    'rolling_mean_24h': float(row.get('rolling_mean_24h')) if pd.notna(row.get('rolling_mean_24h')) else None,
                    'rolling_mean_168h': float(row.get('rolling_mean_168h')) if pd.notna(row.get('rolling_mean_168h')) else None,
                    'rolling_std_24h': float(row.get('rolling_std_24h')) if pd.notna(row.get('rolling_std_24h')) else None,
                    'temperature_c': float(row.get('temperature_c')) if pd.notna(row.get('temperature_c')) else None,
                    'humidity': float(row.get('humidity')) if pd.notna(row.get('humidity')) else None,
                    'version': self.version
                }
                records.append(ProcessedData(**record_dict))
            
            session.bulk_save_objects(records)
            session.commit()
            print(f"Saved {min(i+batch_size, total_rows)}/{total_rows} processed records")

