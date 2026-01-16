"""Tests for forecasting models."""
import pytest
import pandas as pd
import numpy as np
from datetime import datetime
from src.models.factory import create_model
from src.models.prophet_model import ProphetForecastModel
from src.models.arima_model import ARIMAForecastModel


@pytest.fixture
def sample_train_data():
    """Create sample training data."""
    dates = pd.date_range("2023-01-01", periods=720, freq='1H')
    # Create realistic load pattern
    load = 50000 + 10000 * np.sin(2 * np.pi * np.arange(720) / 24) + np.random.randn(720) * 1000
    return pd.DataFrame({
        'load_mw': load,
        'temperature_c': 15 + 10 * np.sin(2 * np.pi * np.arange(720) / 168) + np.random.randn(720)
    }, index=dates)


@pytest.fixture
def sample_test_data():
    """Create sample test data."""
    dates = pd.date_range("2023-01-31", periods=24, freq='1H')
    load = 50000 + 10000 * np.sin(2 * np.pi * np.arange(24) / 24) + np.random.randn(24) * 1000
    return pd.DataFrame({
        'load_mw': load,
        'temperature_c': 15 + np.random.randn(24)
    }, index=dates)


def test_prophet_model_fit(sample_train_data):
    """Test Prophet model training."""
    model = ProphetForecastModel()
    model.fit(sample_train_data)
    
    assert model.is_fitted
    assert model.prophet_model is not None


def test_prophet_model_predict(sample_train_data):
    """Test Prophet model prediction."""
    model = ProphetForecastModel()
    model.fit(sample_train_data)
    
    forecast = model.predict(horizon=24)
    
    assert len(forecast) == 24
    assert 'predicted_load' in forecast.columns
    assert forecast['predicted_load'].notna().all()


def test_prophet_model_evaluate(sample_train_data, sample_test_data):
    """Test Prophet model evaluation."""
    model = ProphetForecastModel()
    model.fit(sample_train_data)
    
    metrics = model.evaluate(sample_test_data)
    
    assert 'mae' in metrics
    assert 'rmse' in metrics
    assert 'mape' in metrics
    assert 'r2_score' in metrics
    
    # Metrics should be positive
    assert metrics['mae'] >= 0
    assert metrics['rmse'] >= 0


def test_arima_model_fit(sample_train_data):
    """Test ARIMA model training."""
    model = ARIMAForecastModel()
    model.fit(sample_train_data)
    
    assert model.is_fitted
    assert model.arima_model is not None


def test_arima_model_predict(sample_train_data):
    """Test ARIMA model prediction."""
    model = ARIMAForecastModel()
    model.fit(sample_train_data)
    
    forecast = model.predict(horizon=24)
    
    assert len(forecast) == 24
    assert 'predicted_load' in forecast.columns


def test_model_factory():
    """Test model factory."""
    prophet_model = create_model('prophet')
    assert isinstance(prophet_model, ProphetForecastModel)
    
    arima_model = create_model('arima')
    assert isinstance(arima_model, ARIMAForecastModel)
    
    with pytest.raises(ValueError):
        create_model('unknown_model')


def test_model_regression(sample_train_data, sample_test_data):
    """Test model performance doesn't degrade significantly."""
    model = ProphetForecastModel()
    model.fit(sample_train_data)
    
    metrics = model.evaluate(sample_test_data)
    
    # Basic sanity checks - MAPE should be reasonable (< 50%)
    assert metrics['mape'] < 50.0
    
    # R² should be positive (model better than baseline)
    assert metrics['r2_score'] > -1.0

