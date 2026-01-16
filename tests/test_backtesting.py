"""Tests for backtesting framework."""
import pytest
import pandas as pd
import numpy as np
from datetime import datetime
from src.forecasting.backtest import BacktestRunner
from src.models.factory import create_model


@pytest.fixture
def sample_data():
    """Create sample data for backtesting."""
    dates = pd.date_range("2023-01-01", periods=1000, freq='1H')
    load = 50000 + 10000 * np.sin(2 * np.pi * np.arange(1000) / 24) + np.random.randn(1000) * 1000
    return pd.DataFrame({
        'load_mw': load,
        'is_holiday': False
    }, index=dates)


def test_backtest_runner_init():
    """Test backtest runner initialization."""
    runner = BacktestRunner()
    assert runner.initial_train_size > 0
    assert runner.step_size > 0


def test_calculate_metrics():
    """Test metrics calculation."""
    runner = BacktestRunner()
    
    actual = pd.Series([100, 200, 300, 400, 500])
    predicted = pd.Series([105, 195, 310, 390, 510])
    
    metrics = runner.calculate_metrics(actual, predicted)
    
    assert 'mae' in metrics
    assert 'rmse' in metrics
    assert 'mape' in metrics
    assert 'r2_score' in metrics
    
    assert metrics['mae'] >= 0
    assert metrics['rmse'] >= 0


def test_backtest_run(sample_data):
    """Test backtest execution."""
    # Split data
    train_size = 500
    train_data = sample_data.iloc[:train_size].copy()
    test_data = sample_data.iloc[train_size:].copy()
    
    # Create model
    model = create_model('prophet')
    
    # Run backtest
    runner = BacktestRunner(
        config={
            'initial_train_size': 200,
            'step_size': 48,
            'min_train_size': 100
        }
    )
    
    results = runner.run(model, train_data, test_data)
    
    assert len(results) > 0
    
    # Check result structure
    for result in results:
        assert 'window_start' in result
        assert 'window_end' in result
        assert 'metrics' in result
        assert 'metrics_by_season' in result
        assert 'metrics_by_day_type' in result


def test_breakdown_by_season():
    """Test seasonal breakdown."""
    runner = BacktestRunner()
    
    dates = pd.date_range("2023-01-01", periods=365*24, freq='1H')
    df = pd.DataFrame({
        'actual': np.random.randn(365*24) + 50000,
        'predicted': np.random.randn(365*24) + 50000
    }, index=dates)
    
    breakdown = runner.breakdown_by_season(df, 'actual', 'predicted')
    
    assert len(breakdown) > 0
    assert 'spring' in breakdown or 'summer' in breakdown or 'fall' in breakdown or 'winter' in breakdown

