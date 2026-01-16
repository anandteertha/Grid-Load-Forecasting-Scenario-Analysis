"""Prophet forecasting model."""
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
from prophet import Prophet
from src.models.base import BaseForecastModel


class ProphetForecastModel(BaseForecastModel):
    """Prophet-based forecasting model."""
    
    def __init__(self, hyperparameters: Optional[Dict[str, Any]] = None):
        default_params = {
            'yearly_seasonality': True,
            'weekly_seasonality': True,
            'daily_seasonality': True,
            'seasonality_mode': 'multiplicative',
            'changepoint_prior_scale': 0.05,
            'seasonality_prior_scale': 10.0
        }
        
        if hyperparameters:
            default_params.update(hyperparameters)
        
        super().__init__('prophet', default_params)
        self.prophet_model = None
    
    def fit(self, train_data: pd.DataFrame, target_col: str = 'load_mw'):
        """Train the Prophet model."""
        # Prophet requires 'ds' and 'y' columns
        df_train = pd.DataFrame({
            'ds': train_data.index,
            'y': train_data[target_col]
        })
        
        # Add holidays if available
        if 'is_holiday' in train_data.columns and train_data['is_holiday'].any():
            holidays_df = train_data[train_data['is_holiday']].reset_index()
            holidays_df = holidays_df[['timestamp']].rename(columns={'timestamp': 'ds'})
            holidays_df['holiday'] = 'holiday'
        else:
            holidays_df = None
        
        # Add external regressors if available
        regressors = []
        if 'temperature_c' in train_data.columns:
            regressors.append('temperature_c')
        
        self.prophet_model = Prophet(
            yearly_seasonality=self.hyperparameters.get('yearly_seasonality', True),
            weekly_seasonality=self.hyperparameters.get('weekly_seasonality', True),
            daily_seasonality=self.hyperparameters.get('daily_seasonality', True),
            seasonality_mode=self.hyperparameters.get('seasonality_mode', 'multiplicative'),
            changepoint_prior_scale=self.hyperparameters.get('changepoint_prior_scale', 0.05),
            seasonality_prior_scale=self.hyperparameters.get('seasonality_prior_scale', 10.0),
            holidays=holidays_df,
            interval_width=0.95
        )
        
        # Add regressors
        for reg in regressors:
            self.prophet_model.add_regressor(reg)
            df_train[reg] = train_data[reg].values
        
        self.prophet_model.fit(df_train)
        self.is_fitted = True
    
    def predict(self, horizon: int, future_data: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Generate forecasts."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        if future_data is not None:
            # Use provided future data for external regressors
            future = pd.DataFrame({
                'ds': future_data.index[:horizon]
            })
            
            if 'temperature_c' in future_data.columns:
                future['temperature_c'] = future_data['temperature_c'].values[:horizon]
        else:
            # Generate future dates
            last_date = self.prophet_model.history['ds'].max()
            future = self.prophet_model.make_future_dataframe(periods=horizon, freq='H')
            future = future[future['ds'] > last_date].head(horizon)
        
        forecast = self.prophet_model.predict(future)
        
        # Return in standard format
        result = pd.DataFrame({
            'timestamp': forecast['ds'],
            'predicted_load': forecast['yhat'],
            'confidence_lower': forecast['yhat_lower'],
            'confidence_upper': forecast['yhat_upper']
        })
        result.set_index('timestamp', inplace=True)
        
        return result
    
    def evaluate(self, test_data: pd.DataFrame, target_col: str = 'load_mw') -> Dict[str, float]:
        """Evaluate model performance."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before evaluation")
        
        horizon = len(test_data)
        forecast = self.predict(horizon, future_data=test_data)
        
        # Align indices
        aligned_forecast = forecast.reindex(test_data.index)
        actual = test_data[target_col]
        
        # Calculate metrics
        mae = np.mean(np.abs(actual - aligned_forecast['predicted_load']))
        mse = np.mean((actual - aligned_forecast['predicted_load']) ** 2)
        rmse = np.sqrt(mse)
        mape = np.mean(np.abs((actual - aligned_forecast['predicted_load']) / actual)) * 100
        
        # R² score
        ss_res = np.sum((actual - aligned_forecast['predicted_load']) ** 2)
        ss_tot = np.sum((actual - np.mean(actual)) ** 2)
        r2_score = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        return {
            'mae': float(mae),
            'mse': float(mse),
            'rmse': float(rmse),
            'mape': float(mape),
            'r2_score': float(r2_score)
        }

