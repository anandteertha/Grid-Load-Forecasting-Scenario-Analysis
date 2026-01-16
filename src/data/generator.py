"""Generate synthetic grid load data for testing and demonstration."""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional
import holidays


def generate_synthetic_load_data(
    start_date: str = "2020-01-01",
    end_date: str = "2024-12-31",
    freq: str = "1H",
    seed: int = 42
) -> pd.DataFrame:
    """
    Generate synthetic grid load data with realistic patterns.
    
    Args:
        start_date: Start date for data generation
        end_date: End date for data generation
        freq: Frequency (e.g., '1H' for hourly)
        seed: Random seed for reproducibility
    
    Returns:
        DataFrame with columns: timestamp, load_mw, temperature_c, humidity, is_holiday, holiday_name
    """
    np.random.seed(seed)
    
    # Create datetime index
    dates = pd.date_range(start=start_date, end=end_date, freq=freq)
    n_points = len(dates)
    
    # Base load (varies by season)
    base_load = 50000  # MW
    
    # Seasonal component (higher in summer/winter due to HVAC)
    day_of_year = dates.dayofyear
    seasonal = 10000 * np.sin(2 * np.pi * day_of_year / 365.25) + \
               5000 * np.sin(4 * np.pi * day_of_year / 365.25)
    
    # Weekly pattern (lower on weekends)
    day_of_week = dates.dayofweek
    weekly = -5000 * (day_of_week >= 5).astype(int)  # Weekend reduction
    
    # Daily pattern (peaks in morning and evening)
    hour = dates.hour
    daily = 8000 * (
        np.sin(2 * np.pi * (hour - 6) / 24) * (hour >= 6).astype(int) * (hour < 22).astype(int) +
        0.5 * np.sin(2 * np.pi * (hour + 6) / 24)
    )
    
    # Random noise
    noise = np.random.normal(0, 2000, n_points)
    
    # Trend (slight increase over time)
    trend = np.linspace(0, 5000, n_points)
    
    # Calculate load
    load_mw = base_load + seasonal + weekly + daily + trend + noise
    load_mw = np.maximum(load_mw, 10000)  # Minimum load floor
    
    # Generate temperature (correlated with load)
    base_temp = 15 + 10 * np.sin(2 * np.pi * day_of_year / 365.25)
    temp_noise = np.random.normal(0, 3, n_points)
    temperature_c = base_temp + temp_noise
    temperature_c = np.clip(temperature_c, -10, 40)
    
    # Generate humidity
    humidity = 50 + 30 * np.sin(2 * np.pi * day_of_year / 365.25 + np.pi/4)
    humidity = np.clip(humidity + np.random.normal(0, 10, n_points), 0, 100)
    
    # Holiday detection (US holidays)
    us_holidays = holidays.UnitedStates(years=range(int(start_date[:4]), int(end_date[:4]) + 1))
    is_holiday = dates.date.astype(str).isin([d.strftime('%Y-%m-%d') for d in us_holidays.keys()])
    holiday_names = dates.date.map(lambda d: us_holidays.get(d, None))
    
    df = pd.DataFrame({
        'timestamp': dates,
        'load_mw': load_mw.round(2),
        'temperature_c': temperature_c.round(1),
        'humidity': humidity.round(1),
        'is_holiday': is_holiday,
        'holiday_name': holiday_names
    })
    
    return df


def save_to_database(df: pd.DataFrame, session, batch_size: int = 1000):
    """Save DataFrame to database."""
    from src.database.models import RawData
    
    total_rows = len(df)
    for i in range(0, total_rows, batch_size):
        batch = df.iloc[i:i+batch_size]
        records = [
            RawData(
                timestamp=row['timestamp'],
                load_mw=row['load_mw'],
                temperature_c=row.get('temperature_c'),
                humidity=row.get('humidity'),
                is_holiday=row.get('is_holiday', False),
                holiday_name=row.get('holiday_name')
            )
            for _, row in batch.iterrows()
        ]
        session.bulk_save_objects(records)
        session.commit()
        print(f"Saved {min(i+batch_size, total_rows)}/{total_rows} records")


if __name__ == "__main__":
    # Example usage
    df = generate_synthetic_load_data("2023-01-01", "2024-12-31")
    print(f"Generated {len(df)} records")
    print(df.head())
    print(df.describe())

