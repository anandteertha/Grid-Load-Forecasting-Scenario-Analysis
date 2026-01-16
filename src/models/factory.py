"""Model factory for creating forecasting models."""
from typing import Dict, Any, Optional
from src.models.base import BaseForecastModel
from src.models.prophet_model import ProphetForecastModel
from src.models.arima_model import ARIMAForecastModel
from src.config import CONFIG


def create_model(model_type: Optional[str] = None, hyperparameters: Optional[Dict[str, Any]] = None) -> BaseForecastModel:
    """
    Factory function to create forecasting models.
    
    Args:
        model_type: Type of model ('prophet', 'arima', 'lstm')
        hyperparameters: Model-specific hyperparameters
    
    Returns:
        Instance of BaseForecastModel
    """
    if model_type is None:
        model_type = CONFIG.get('model', {}).get('default_model', 'prophet')
    
    model_type = model_type.lower()
    
    if model_type == 'prophet':
        return ProphetForecastModel(hyperparameters)
    elif model_type == 'arima':
        return ARIMAForecastModel(hyperparameters)
    else:
        raise ValueError(f"Unknown model type: {model_type}. Supported types: prophet, arima")

