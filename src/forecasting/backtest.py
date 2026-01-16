"""Backtesting framework for time series models."""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import json
from src.models.base import BaseForecastModel
from src.config import CONFIG


class BacktestRunner:
    """Backtesting framework with walk-forward validation."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or CONFIG.get('backtesting', {})
        self.initial_train_size = self.config.get('initial_train_size', 720)  # hours
        self.step_size = self.config.get('step_size', 24)  # hours
        self.min_train_size = self.config.get('min_train_size', 336)  # hours
    
    def calculate_metrics(self, actual: pd.Series, predicted: pd.Series) -> Dict[str, float]:
        """Calculate evaluation metrics."""
        # Align series
        aligned = pd.DataFrame({'actual': actual, 'predicted': predicted}).dropna()
        
        if len(aligned) == 0:
            return {
                'mae': np.nan,
                'mse': np.nan,
                'rmse': np.nan,
                'mape': np.nan,
                'r2_score': np.nan
            }
        
        actual_vals = aligned['actual'].values
        pred_vals = aligned['predicted'].values
        
        mae = np.mean(np.abs(actual_vals - pred_vals))
        mse = np.mean((actual_vals - pred_vals) ** 2)
        rmse = np.sqrt(mse)
        mape = np.mean(np.abs((actual_vals - pred_vals) / actual_vals)) * 100
        
        ss_res = np.sum((actual_vals - pred_vals) ** 2)
        ss_tot = np.sum((actual_vals - np.mean(actual_vals)) ** 2)
        r2_score = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        return {
            'mae': float(mae),
            'mse': float(mse),
            'rmse': float(rmse),
            'mape': float(mape),
            'r2_score': float(r2_score)
        }
    
    def breakdown_by_season(self, df: pd.DataFrame, actual_col: str, pred_col: str) -> Dict[str, Dict[str, float]]:
        """Break down metrics by season."""
        df = df.copy()
        
        # Add season column
        month = df.index.month
        df['season'] = ((month % 12 + 3) // 3).astype(int)
        season_map = {1: 'spring', 2: 'summer', 3: 'fall', 4: 'winter'}
        df['season_name'] = df['season'].map(season_map)
        
        breakdown = {}
        for season_name in season_map.values():
            season_data = df[df['season_name'] == season_name]
            if len(season_data) > 0:
                metrics = self.calculate_metrics(
                    season_data[actual_col],
                    season_data[pred_col]
                )
                breakdown[season_name] = metrics
        
        return breakdown
    
    def breakdown_by_day_type(self, df: pd.DataFrame, actual_col: str, pred_col: str) -> Dict[str, Dict[str, float]]:
        """Break down metrics by day type (weekday, weekend, holiday)."""
        df = df.copy()
        
        df['day_type'] = 'weekday'
        df.loc[df.index.weekday >= 5, 'day_type'] = 'weekend'
        if 'is_holiday' in df.columns:
            df.loc[df['is_holiday'], 'day_type'] = 'holiday'
        
        breakdown = {}
        for day_type in ['weekday', 'weekend', 'holiday']:
            day_data = df[df['day_type'] == day_type]
            if len(day_data) > 0:
                metrics = self.calculate_metrics(
                    day_data[actual_col],
                    day_data[pred_col]
                )
                breakdown[day_type] = metrics
        
        return breakdown
    
    def breakdown_by_hour(self, df: pd.DataFrame, actual_col: str, pred_col: str) -> Dict[str, Dict[str, float]]:
        """Break down metrics by hour of day."""
        df = df.copy()
        df['hour'] = df.index.hour
        
        breakdown = {}
        for hour in range(24):
            hour_data = df[df['hour'] == hour]
            if len(hour_data) > 0:
                metrics = self.calculate_metrics(
                    hour_data[actual_col],
                    hour_data[pred_col]
                )
                breakdown[str(hour)] = metrics
        
        return breakdown
    
    def run(
        self,
        model: BaseForecastModel,
        train_data: pd.DataFrame,
        test_data: pd.DataFrame,
        target_col: str = 'load_mw',
        save_to_db: bool = False,
        session=None,
        experiment_id: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Run walk-forward backtesting.
        
        Args:
            model: Model instance to backtest
            train_data: Training data
            test_data: Test data
            target_col: Target column name
            save_to_db: Whether to save results to database
            session: Database session
            experiment_id: Experiment ID for database
        
        Returns:
            List of backtest results
        """
        all_results = []
        all_predictions = []
        
        # Combine data for walk-forward
        full_data = pd.concat([train_data, test_data])
        
        # Starting point
        train_start_idx = 0
        train_end_idx = min(self.initial_train_size, len(train_data))
        
        # Walk-forward validation
        while train_end_idx < len(full_data) and (train_end_idx - train_start_idx) >= self.min_train_size:
            # Get training window
            train_window = full_data.iloc[train_start_idx:train_end_idx].copy()
            test_window_start = train_end_idx
            test_window_end = min(test_window_start + self.step_size, len(full_data))
            test_window = full_data.iloc[test_window_start:test_window_end].copy()
            
            if len(test_window) == 0:
                break
            
            # Train model
            model.fit(train_window, target_col)
            
            # Predict
            horizon = len(test_window)
            forecast = model.predict(horizon, future_data=test_window)
            
            # Align predictions with actual
            forecast_aligned = forecast.reindex(test_window.index)
            
            # Calculate metrics
            metrics = self.calculate_metrics(
                test_window[target_col],
                forecast_aligned['predicted_load']
            )
            
            # Create prediction dataframe for breakdowns
            pred_df = pd.DataFrame({
                'actual': test_window[target_col],
                'predicted': forecast_aligned['predicted_load']
            })
            if 'is_holiday' in test_window.columns:
                pred_df['is_holiday'] = test_window['is_holiday'].values
            
            # Breakdown metrics
            metrics_by_season = self.breakdown_by_season(pred_df, 'actual', 'predicted')
            metrics_by_day_type = self.breakdown_by_day_type(pred_df, 'actual', 'predicted')
            metrics_by_hour = self.breakdown_by_hour(pred_df, 'actual', 'predicted')
            
            # Store results
            result = {
                'window_start': test_window.index[0],
                'window_end': test_window.index[-1],
                'metrics': metrics,
                'metrics_by_season': metrics_by_season,
                'metrics_by_day_type': metrics_by_day_type,
                'metrics_by_hour': metrics_by_hour
            }
            
            all_results.append(result)
            all_predictions.append(pred_df)
            
            # Save to database if requested
            if save_to_db and session and experiment_id:
                from src.database.models import BacktestRun
                backtest_run = BacktestRun(
                    experiment_id=experiment_id,
                    window_start=result['window_start'],
                    window_end=result['window_end'],
                    mae=metrics['mae'],
                    mse=metrics['mse'],
                    rmse=metrics['rmse'],
                    mape=metrics['mape'],
                    r2_score=metrics['r2_score'],
                    metrics_by_season=json.dumps(metrics_by_season),
                    metrics_by_day_type=json.dumps(metrics_by_day_type),
                    metrics_by_hour=json.dumps(metrics_by_hour)
                )
                session.add(backtest_run)
                session.commit()
            
            # Move window forward
            train_start_idx += self.step_size
            train_end_idx = min(train_end_idx + self.step_size, len(full_data))
        
        return all_results
    
    def aggregate_results(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Aggregate results across all backtest windows."""
        if not results:
            return {}
        
        # Aggregate overall metrics
        all_mae = [r['metrics']['mae'] for r in results if not np.isnan(r['metrics']['mae'])]
        all_rmse = [r['metrics']['rmse'] for r in results if not np.isnan(r['metrics']['rmse'])]
        all_mape = [r['metrics']['mape'] for r in results if not np.isnan(r['metrics']['mape'])]
        all_r2 = [r['metrics']['r2_score'] for r in results if not np.isnan(r['metrics']['r2_score'])]
        
        aggregated = {
            'mean_mae': np.mean(all_mae) if all_mae else np.nan,
            'mean_rmse': np.mean(all_rmse) if all_rmse else np.nan,
            'mean_mape': np.mean(all_mape) if all_mape else np.nan,
            'mean_r2': np.mean(all_r2) if all_r2 else np.nan,
            'std_mae': np.std(all_mae) if all_mae else np.nan,
            'std_rmse': np.std(all_rmse) if all_rmse else np.nan,
            'num_windows': len(results)
        }
        
        return aggregated

