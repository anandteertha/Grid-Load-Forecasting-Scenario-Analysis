"""Tests for feature engineering."""
import pytest
import pandas as pd
import numpy as np
from datetime import datetime
from src.features.engineering import FeatureEngineer


@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    dates = pd.date_range("2023-01-01", periods=1000, freq='1H')
    return pd.DataFrame({
        'load_mw': 50000 + np.random.randn(1000) * 5000,
        'temperature_c': 15 + np.random.randn(1000) * 5,
        'humidity': 50 + np.random.randn(1000) * 10
    }, index=dates)


def test_time_features(sample_data):
    """Test time feature creation."""
    engineer = FeatureEngineer()
    df = engineer.create_time_features(sample_data)
    
    assert 'hour' in df.columns
    assert 'day_of_week' in df.columns
    assert 'month' in df.columns
    assert 'is_weekend' in df.columns
    
    # Check values are in correct ranges
    assert (df['hour'] >= 0).all() and (df['hour'] <= 23).all()
    assert (df['day_of_week'] >= 0).all() and (df['day_of_week'] <= 6).all()
    assert (df['month'] >= 1).all() and (df['month'] <= 12).all()


def test_lag_features(sample_data):
    """Test lag feature creation."""
    engineer = FeatureEngineer()
    df = engineer.create_lag_features(sample_data, 'load_mw')
    
    assert 'lag_1h' in df.columns
    assert 'lag_24h' in df.columns
    
    # Check lag_1h is shifted by 1
    assert pd.isna(df['lag_1h'].iloc[0])
    assert df['lag_1h'].iloc[1] == sample_data['load_mw'].iloc[0]


def test_rolling_features(sample_data):
    """Test rolling window features."""
    engineer = FeatureEngineer()
    df = engineer.create_rolling_features(sample_data, 'load_mw')
    
    assert 'rolling_mean_24h' in df.columns
    assert 'rolling_std_24h' in df.columns
    
    # Check rolling mean is calculated
    assert not pd.isna(df['rolling_mean_24h'].iloc[24])


def test_full_pipeline(sample_data):
    """Test full feature engineering pipeline."""
    engineer = FeatureEngineer()
    df = engineer.transform(sample_data)
    
    # Check all expected features are present
    assert 'hour' in df.columns
    assert 'lag_1h' in df.columns
    assert 'rolling_mean_24h' in df.columns
    assert 'is_holiday' in df.columns
    
    # Check no data is lost
    assert len(df) == len(sample_data)

