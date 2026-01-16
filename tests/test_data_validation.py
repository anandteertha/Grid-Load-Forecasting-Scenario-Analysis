"""Tests for data validation."""
import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from src.data.generator import generate_synthetic_load_data
from src.data.loader import train_test_split


def test_data_generation():
    """Test synthetic data generation."""
    df = generate_synthetic_load_data("2023-01-01", "2023-12-31", seed=42)
    
    assert len(df) > 0
    assert 'load_mw' in df.columns
    assert 'timestamp' in df.columns or isinstance(df.index, pd.DatetimeIndex)
    assert df['load_mw'].min() > 0
    assert df['load_mw'].max() < 200000  # Reasonable upper bound


def test_data_validation():
    """Test data validation checks."""
    df = generate_synthetic_load_data("2023-01-01", "2023-01-31", seed=42)
    
    # Check for missing values in critical columns
    assert df['load_mw'].notna().all()
    
    # Check data types
    assert pd.api.types.is_numeric_dtype(df['load_mw'])
    
    # Check for reasonable values
    assert (df['load_mw'] > 0).all()
    assert (df['load_mw'] < 200000).all()


def test_train_test_split():
    """Test train/test split functionality."""
    dates = pd.date_range("2023-01-01", periods=1000, freq='1H')
    df = pd.DataFrame({
        'load_mw': np.random.randn(1000) + 50000,
        'temperature_c': np.random.randn(1000) + 15
    }, index=dates)
    
    train, test = train_test_split(df, test_size=0.2)
    
    assert len(train) > 0
    assert len(test) > 0
    assert len(train) + len(test) == len(df)
    assert train.index.max() <= test.index.min()


def test_train_test_split_with_date():
    """Test train/test split with specific date."""
    dates = pd.date_range("2023-01-01", periods=1000, freq='1H')
    df = pd.DataFrame({
        'load_mw': np.random.randn(1000) + 50000
    }, index=dates)
    
    split_date = datetime(2023, 1, 15)
    train, test = train_test_split(df, test_start_date=split_date)
    
    assert train.index.max() < split_date
    assert test.index.min() >= split_date

