"""Base model interface."""
from abc import ABC, abstractmethod
import pandas as pd
from typing import Dict, Any, Optional


class BaseForecastModel(ABC):
    """Base class for forecasting models."""
    
    def __init__(self, model_type: str, hyperparameters: Optional[Dict[str, Any]] = None):
        self.model_type = model_type
        self.hyperparameters = hyperparameters or {}
        self.model = None
        self.is_fitted = False
    
    @abstractmethod
    def fit(self, train_data: pd.DataFrame, target_col: str = 'load_mw'):
        """Train the model."""
        pass
    
    @abstractmethod
    def predict(self, horizon: int, **kwargs) -> pd.DataFrame:
        """Generate forecasts."""
        pass
    
    @abstractmethod
    def evaluate(self, test_data: pd.DataFrame, target_col: str = 'load_mw') -> Dict[str, float]:
        """Evaluate model performance."""
        pass
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        return {
            'model_type': self.model_type,
            'hyperparameters': self.hyperparameters,
            'is_fitted': self.is_fitted
        }

