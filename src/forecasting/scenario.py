"""Scenario analysis for what-if forecasting."""
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, Any, Optional, List
import json
from src.models.base import BaseForecastModel
from src.config import CONFIG


class ScenarioAnalyzer:
    """What-if scenario analysis for load forecasting."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or CONFIG.get('scenario', {})
        self.default_variations = self.config.get('default_variations', [])
    
    def apply_scenario_parameters(
        self,
        base_data: pd.DataFrame,
        parameters: Dict[str, Any]
    ) -> pd.DataFrame:
        """
        Apply scenario parameters to base data.
        
        Args:
            base_data: Base dataset
            parameters: Scenario parameters (load_multiplier, temperature_adjustment, etc.)
        
        Returns:
            Modified dataset
        """
        modified_data = base_data.copy()
        
        # Apply load multiplier if present
        if 'load_multiplier' in parameters:
            if 'load_mw' in modified_data.columns:
                modified_data['load_mw'] *= parameters['load_multiplier']
        
        # Apply temperature adjustment if present
        if 'temperature_adjustment' in parameters:
            if 'temperature_c' in modified_data.columns:
                modified_data['temperature_c'] += parameters['temperature_adjustment']
        
        # Apply other adjustments
        if 'humidity_adjustment' in parameters:
            if 'humidity' in modified_data.columns:
                modified_data['humidity'] += parameters['humidity_adjustment']
                modified_data['humidity'] = np.clip(modified_data['humidity'], 0, 100)
        
        return modified_data
    
    def run_scenario(
        self,
        model: BaseForecastModel,
        base_data: pd.DataFrame,
        scenario_params: Dict[str, Any],
        horizon: int,
        target_col: str = 'load_mw'
    ) -> pd.DataFrame:
        """
        Run a single scenario.
        
        Args:
            model: Trained forecasting model
            base_data: Base dataset for forecasting
            scenario_params: Scenario parameters
            horizon: Forecast horizon (hours)
            target_col: Target column name
        
        Returns:
            DataFrame with scenario forecasts
        """
        # Apply scenario parameters to data
        scenario_data = self.apply_scenario_parameters(base_data, scenario_params)
        
        # Generate forecast
        forecast = model.predict(horizon, future_data=scenario_data.iloc[-horizon:])
        
        # Add scenario metadata
        forecast['scenario_name'] = scenario_params.get('name', 'unknown')
        forecast['load_multiplier'] = scenario_params.get('load_multiplier', 1.0)
        
        return forecast
    
    def run_multiple_scenarios(
        self,
        model: BaseForecastModel,
        base_data: pd.DataFrame,
        scenarios: List[Dict[str, Any]],
        horizon: int,
        target_col: str = 'load_mw'
    ) -> Dict[str, pd.DataFrame]:
        """
        Run multiple scenarios.
        
        Args:
            model: Trained forecasting model
            base_data: Base dataset
            scenarios: List of scenario parameter dicts
            horizon: Forecast horizon
            target_col: Target column name
        
        Returns:
            Dictionary mapping scenario names to forecast DataFrames
        """
        results = {}
        
        for scenario in scenarios:
            scenario_name = scenario.get('name', 'scenario')
            forecast = self.run_scenario(model, base_data, scenario, horizon, target_col)
            results[scenario_name] = forecast
        
        return results
    
    def compare_scenarios(
        self,
        scenario_results: Dict[str, pd.DataFrame],
        baseline_name: str = 'base'
    ) -> pd.DataFrame:
        """
        Compare multiple scenarios against baseline.
        
        Args:
            scenario_results: Dictionary of scenario forecasts
            baseline_name: Name of baseline scenario
        
        Returns:
            Comparison DataFrame
        """
        if baseline_name not in scenario_results:
            raise ValueError(f"Baseline scenario '{baseline_name}' not found")
        
        baseline = scenario_results[baseline_name]['predicted_load']
        
        comparison_data = []
        for scenario_name, forecast_df in scenario_results.items():
            predicted = forecast_df['predicted_load']
            difference = predicted - baseline
            percent_change = (difference / baseline) * 100
            
            comparison = pd.DataFrame({
                'timestamp': predicted.index,
                'scenario': scenario_name,
                'predicted_load': predicted.values,
                'baseline_load': baseline.values,
                'difference_mw': difference.values,
                'percent_change': percent_change.values
            })
            
            comparison_data.append(comparison)
        
        return pd.concat(comparison_data, ignore_index=True)
    
    def save_to_database(
        self,
        scenario_name: str,
        scenario_params: Dict[str, Any],
        forecast_start: datetime,
        forecast_end: datetime,
        forecasts: pd.DataFrame,
        base_experiment_id: Optional[int] = None,
        session=None,
        created_by: str = "system"
    ) -> int:
        """
        Save scenario results to database.
        
        Returns:
            Scenario ID
        """
        from src.database.models import Scenario, ScenarioForecast
        
        # Create scenario record
        scenario = Scenario(
            name=scenario_name,
            description=f"Scenario: {scenario_name}",
            parameters=json.dumps(scenario_params),
            base_experiment_id=base_experiment_id,
            forecast_start=forecast_start,
            forecast_end=forecast_end,
            created_by=created_by
        )
        session.add(scenario)
        session.flush()
        scenario_id = scenario.id
        
        # Save forecasts
        records = []
        for timestamp, row in forecasts.iterrows():
            record = ScenarioForecast(
                scenario_id=scenario_id,
                timestamp=timestamp,
                predicted_load=row['predicted_load'],
                base_load=row.get('baseline_load'),
                difference_mw=row.get('difference_mw')
            )
            records.append(record)
        
        session.bulk_save_objects(records)
        session.commit()
        
        return scenario_id

