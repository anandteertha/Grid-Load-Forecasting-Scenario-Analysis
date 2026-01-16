"""SQLAlchemy models for the database schema."""
from sqlalchemy import (
    Column, Integer, Float, String, DateTime, Boolean, 
    Text, ForeignKey, Index
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship
from datetime import datetime

Base = declarative_base()


class RawData(Base):
    """Raw grid load data."""
    __tablename__ = "raw_data"
    
    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    load_mw = Column(Float, nullable=False)
    temperature_c = Column(Float, nullable=True)
    humidity = Column(Float, nullable=True)
    is_holiday = Column(Boolean, default=False)
    holiday_name = Column(String(100), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    __table_args__ = (
        Index('idx_raw_data_timestamp', 'timestamp'),
    )


class ProcessedData(Base):
    """Processed/feature-engineered data."""
    __tablename__ = "processed_data"
    
    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    load_mw = Column(Float, nullable=False)
    
    # Time features
    hour = Column(Integer)
    day_of_week = Column(Integer)
    month = Column(Integer)
    day_of_year = Column(Integer)
    is_weekend = Column(Boolean)
    is_holiday = Column(Boolean)
    
    # Lag features
    lag_1h = Column(Float)
    lag_2h = Column(Float)
    lag_3h = Column(Float)
    lag_6h = Column(Float)
    lag_12h = Column(Float)
    lag_24h = Column(Float)
    lag_48h = Column(Float)
    
    # Rolling statistics
    rolling_mean_6h = Column(Float)
    rolling_mean_12h = Column(Float)
    rolling_mean_24h = Column(Float)
    rolling_mean_168h = Column(Float)
    rolling_std_24h = Column(Float)
    
    # External features
    temperature_c = Column(Float)
    humidity = Column(Float)
    
    # Version tracking
    version = Column(String(50), default="v1.0")
    created_at = Column(DateTime, default=datetime.utcnow)
    
    __table_args__ = (
        Index('idx_processed_data_timestamp', 'timestamp'),
        Index('idx_processed_data_version', 'version'),
    )


class Experiment(Base):
    """Experiment tracking for reproducible runs."""
    __tablename__ = "experiments"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(200), nullable=False)
    description = Column(Text, nullable=True)
    model_type = Column(String(50), nullable=False)  # arima, prophet, lstm
    hyperparameters = Column(Text, nullable=True)  # JSON string
    train_start = Column(DateTime, nullable=False)
    train_end = Column(DateTime, nullable=False)
    test_start = Column(DateTime, nullable=False)
    test_end = Column(DateTime, nullable=False)
    
    # Metrics
    mae = Column(Float)
    mse = Column(Float)
    rmse = Column(Float)
    mape = Column(Float)
    r2_score = Column(Float)
    
    # Metadata
    feature_version = Column(String(50))
    created_by = Column(String(100), default="system")
    created_at = Column(DateTime, default=datetime.utcnow)
    status = Column(String(50), default="completed")  # running, completed, failed
    
    # Relationships
    forecasts = relationship("Forecast", back_populates="experiment")
    backtest_runs = relationship("BacktestRun", back_populates="experiment")
    
    __table_args__ = (
        Index('idx_experiments_created_at', 'created_at'),
        Index('idx_experiments_model_type', 'model_type'),
    )


class Forecast(Base):
    """Forecast predictions."""
    __tablename__ = "forecasts"
    
    id = Column(Integer, primary_key=True, index=True)
    experiment_id = Column(Integer, ForeignKey("experiments.id"), nullable=False)
    timestamp = Column(DateTime, nullable=False, index=True)
    actual_load = Column(Float, nullable=True)  # NULL if future forecast
    predicted_load = Column(Float, nullable=False)
    confidence_lower = Column(Float, nullable=True)
    confidence_upper = Column(Float, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationship
    experiment = relationship("Experiment", back_populates="forecasts")
    
    __table_args__ = (
        Index('idx_forecasts_timestamp', 'timestamp'),
        Index('idx_forecasts_experiment', 'experiment_id'),
    )


class BacktestRun(Base):
    """Backtesting run results."""
    __tablename__ = "backtest_runs"
    
    id = Column(Integer, primary_key=True, index=True)
    experiment_id = Column(Integer, ForeignKey("experiments.id"), nullable=False)
    window_start = Column(DateTime, nullable=False)
    window_end = Column(DateTime, nullable=False)
    
    # Overall metrics
    mae = Column(Float)
    mse = Column(Float)
    rmse = Column(Float)
    mape = Column(Float)
    r2_score = Column(Float)
    
    # Breakdown metrics (JSON strings)
    metrics_by_season = Column(Text)  # JSON: {spring: {...}, summer: {...}, ...}
    metrics_by_day_type = Column(Text)  # JSON: {weekday: {...}, weekend: {...}, holiday: {...}}
    metrics_by_hour = Column(Text)  # JSON: {0: {...}, 1: {...}, ...}
    
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationship
    experiment = relationship("Experiment", back_populates="backtest_runs")
    
    __table_args__ = (
        Index('idx_backtest_runs_experiment', 'experiment_id'),
        Index('idx_backtest_runs_window', 'window_start', 'window_end'),
    )


class Scenario(Base):
    """What-if scenario runs."""
    __tablename__ = "scenarios"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(200), nullable=False)
    description = Column(Text, nullable=True)
    
    # Scenario parameters (JSON string)
    parameters = Column(Text, nullable=False)  # JSON: {load_multiplier: 1.2, ...}
    
    # Base experiment used
    base_experiment_id = Column(Integer, ForeignKey("experiments.id"), nullable=True)
    
    # Results
    forecast_start = Column(DateTime, nullable=False)
    forecast_end = Column(DateTime, nullable=False)
    
    # Metadata
    created_by = Column(String(100), default="system")
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    scenario_forecasts = relationship("ScenarioForecast", back_populates="scenario")


class ScenarioForecast(Base):
    """Forecast results for scenarios."""
    __tablename__ = "scenario_forecasts"
    
    id = Column(Integer, primary_key=True, index=True)
    scenario_id = Column(Integer, ForeignKey("scenarios.id"), nullable=False)
    timestamp = Column(DateTime, nullable=False, index=True)
    predicted_load = Column(Float, nullable=False)
    base_load = Column(Float, nullable=True)  # Baseline for comparison
    difference_mw = Column(Float, nullable=True)  # Difference from baseline
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationship
    scenario = relationship("Scenario", back_populates="scenario_forecasts")
    
    __table_args__ = (
        Index('idx_scenario_forecasts_timestamp', 'timestamp'),
        Index('idx_scenario_forecasts_scenario', 'scenario_id'),
    )

