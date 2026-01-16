"""ARIMA forecasting model."""
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
from pmdarima import auto_arima
from statsmodels.tsa.arima.model import ARIMA
from src.models.base import BaseForecastModel


class ARIMAForecastModel(BaseForecastModel):
    """ARIMA-based forecasting model."""
    
    def __init__(self, hyperparameters: Optional[Dict[str, Any]] = None):
        default_params = {
            'max_p': 5,
            'max_d': 2,
            'max_q': 5,
            'seasonal': True,
            'm': 24,  # Hourly data, daily seasonality
            'stepwise': True,
            'suppress_warnings': True,
            'error_action': 'ignore'
        }
        
        if hyperparameters:
            default_params.update(hyperparameters)
        
        super().__init__('arima', default_params)
        self.arima_model = None
    
    def fit(self, train_data: pd.DataFrame, target_col: str = 'load_mw'):
        """Train the ARIMA model."""
        ts = train_data[target_col].values
        
        # Auto ARIMA
        self.arima_model = auto_arima(
            ts,
            max_p=self.hyperparameters.get('max_p', 5),
            max_d=self.hyperparameters.get('max_d', 2),
            max_q=self.hyperparameters.get('max_q', 5),
            seasonal=self.hyperparameters.get('seasonal', True),
            m=self.hyperparameters.get('m', 24),
            stepwise=self.hyperparameters.get('stepwise', True),
            suppress_warnings=self.hyperparameters.get('suppress_warnings', True),
            error_action=self.hyperparameters.get('error_action', 'ignore'),
            trace=False
        )
        
        self.is_fitted = True
    
    def predict(self, horizon: int, future_data: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Generate forecasts."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        forecast = self.arima_model.predict(n_periods=horizon, return_conf_int=True)
        
        # Generate future timestamps
        last_timestamp = self.arima_model.model_._index[-1] if hasattr(self.arima_model.model_, '_index') else None
        if last_timestamp is None:
            # Fallback: assume hourly frequency
            import datetime
            last_timestamp = datetime.datetime.now()
        
        # Create datetime index
        if isinstance(last_timestamp, pd.Timestamp):
            timestamps = pd.date_range(start=last_timestamp + pd.Timedelta(hours=1), periods=horizon, freq='H')
        else:
            timestamps = pd.date_range(start=pd.Timestamp.now(), periods=horizon, freq='H')
        
        result = pd.DataFrame({
            'timestamp': timestamps,
            'predicted_load': forecast[0],
            'confidence_lower': forecast[1][:, 0],
            'confidence_upper': forecast[1][:, 1]
        })
        result.set_index('timestamp', inplace=True)
        
        return result
    
    def evaluate(self, test_data: pd.DataFrame, target_col: str = 'load_mw') -> Dict[str, float]:
        """Evaluate model performance."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before evaluation")
        
        horizon = len(test_data)
        forecast = self.predict(horizon)
        
        # Align indices (this is approximate for ARIMA)
        actual = test_data[target_col].values
        
        # Calculate metrics
        mae = np.mean(np.abs(actual - forecast['predicted_load'].values[:len(actual)]))
        mse = np.mean((actual - forecast['predicted_load'].values[:len(actual)]) ** 2)
        rmse = np.sqrt(mse)
        mape = np.mean(np.abs((actual - forecast['predicted_load'].values[:len(actual)]) / actual)) * 100
        
        # R² score
        ss_res = np.sum((actual - forecast['predicted_load'].values[:len(actual)]) ** 2)
        ss_tot = np.sum((actual - np.mean(actual)) ** 2)
        r2_score = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        return {
            'mae': float(mae),
            'mse': float(mse),
            'rmse': float(rmse),
            'mape': float(mape),
            'r2_score': float(r2_score)
        }

