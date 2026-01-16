"""Data loading utilities from database."""
import pandas as pd
from datetime import datetime
from typing import Optional, Tuple
from sqlalchemy.orm import Session
from sqlalchemy import and_
from src.database.models import RawData, ProcessedData


def load_raw_data(
    session: Session,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None
) -> pd.DataFrame:
    """Load raw data from database."""
    query = session.query(RawData)
    
    if start_date:
        query = query.filter(RawData.timestamp >= start_date)
    if end_date:
        query = query.filter(RawData.timestamp <= end_date)
    
    query = query.order_by(RawData.timestamp)
    
    df = pd.read_sql(query.statement, session.bind, parse_dates=['timestamp'])
    df.set_index('timestamp', inplace=True)
    return df


def load_processed_data(
    session: Session,
    version: str = "v1.0",
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None
) -> pd.DataFrame:
    """Load processed/feature-engineered data from database."""
    query = session.query(ProcessedData).filter(ProcessedData.version == version)
    
    if start_date:
        query = query.filter(ProcessedData.timestamp >= start_date)
    if end_date:
        query = query.filter(ProcessedData.timestamp <= end_date)
    
    query = query.order_by(ProcessedData.timestamp)
    
    df = pd.read_sql(query.statement, session.bind, parse_dates=['timestamp'])
    df.set_index('timestamp', inplace=True)
    return df


def train_test_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    test_start_date: Optional[datetime] = None
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split time series data into train and test sets.
    
    Args:
        df: DataFrame with datetime index
        test_size: Proportion of data for testing (ignored if test_start_date provided)
        test_start_date: If provided, use this as the split point
    
    Returns:
        train_df, test_df
    """
    if test_start_date:
        train_df = df[df.index < test_start_date].copy()
        test_df = df[df.index >= test_start_date].copy()
    else:
        split_idx = int(len(df) * (1 - test_size))
        train_df = df.iloc[:split_idx].copy()
        test_df = df.iloc[split_idx:].copy()
    
    return train_df, test_df

