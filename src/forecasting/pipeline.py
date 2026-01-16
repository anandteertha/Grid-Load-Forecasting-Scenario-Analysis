"""End-to-end forecasting pipeline."""
import pandas as pd
from datetime import datetime
from typing import Dict, Any, Optional
import json
from src.models.factory import create_model
from src.features.engineering import FeatureEngineer
from src.data.loader import load_raw_data, load_processed_data, train_test_split
from src.forecasting.backtest import BacktestRunner
from src.forecasting.scenario import ScenarioAnalyzer
from src.database.connection import get_db_session
from src.config import CONFIG


class ForecastingPipeline:
    """End-to-end forecasting pipeline."""
    
    def __init__(self):
        self.config = CONFIG
        self.feature_engineer = FeatureEngineer()
        self.backtest_runner = BacktestRunner()
        self.scenario_analyzer = ScenarioAnalyzer()
    
    def run_experiment(
        self,
        experiment_name: str,
        model_type: str = 'prophet',
        train_start: Optional[datetime] = None,
        train_end: Optional[datetime] = None,
        test_start: Optional[datetime] = None,
        test_end: Optional[datetime] = None,
        hyperparameters: Optional[Dict[str, Any]] = None,
        run_backtest: bool = True,
        save_results: bool = True
    ) -> Dict[str, Any]:
        """
        Run a complete forecasting experiment.
        
        Returns:
            Dictionary with experiment results
        """
        with get_db_session() as session:
            # Load data
            raw_data = load_raw_data(session, start_date=train_start, end_date=test_end)
            
            if len(raw_data) == 0:
                raise ValueError("No data found for the specified date range")
            
            # Feature engineering
            print("Engineering features...")
            processed_data = self.feature_engineer.transform(raw_data)
            
            # Train/test split
            if test_start:
                train_data, test_data = train_test_split(processed_data, test_start_date=test_start)
            else:
                train_data, test_data = train_test_split(processed_data)
            
            # Create and train model
            print(f"Training {model_type} model...")
            model = create_model(model_type, hyperparameters)
            model.fit(train_data)
            
            # Evaluate
            print("Evaluating model...")
            metrics = model.evaluate(test_data)
            
            # Generate forecasts
            print("Generating forecasts...")
            horizon = len(test_data)
            forecasts = model.predict(horizon, future_data=test_data)
            
            # Run backtesting if requested
            backtest_results = None
            if run_backtest:
                print("Running backtest...")
                backtest_results = self.backtest_runner.run(
                    model, train_data, test_data, save_to_db=save_results, session=session
                )
            
            # Save to database
            experiment_id = None
            if save_results:
                from src.database.models import Experiment, Forecast
                import json
                
                experiment = Experiment(
                    name=experiment_name,
                    description=f"Experiment: {experiment_name}",
                    model_type=model_type,
                    hyperparameters=json.dumps(hyperparameters or {}),
                    train_start=train_data.index[0],
                    train_end=train_data.index[-1],
                    test_start=test_data.index[0],
                    test_end=test_data.index[-1],
                    mae=metrics['mae'],
                    mse=metrics['mse'],
                    rmse=metrics['rmse'],
                    mape=metrics['mape'],
                    r2_score=metrics['r2_score'],
                    feature_version=self.feature_engineer.version,
                    status='completed'
                )
                session.add(experiment)
                session.flush()
                experiment_id = experiment.id
                
                # Save forecasts
                forecast_records = []
                for timestamp in forecasts.index:
                    actual = test_data.loc[timestamp, 'load_mw'] if timestamp in test_data.index else None
                    forecast_records.append(Forecast(
                        experiment_id=experiment_id,
                        timestamp=timestamp,
                        actual_load=actual,
                        predicted_load=forecasts.loc[timestamp, 'predicted_load'],
                        confidence_lower=forecasts.loc[timestamp, 'confidence_lower'],
                        confidence_upper=forecasts.loc[timestamp, 'confidence_upper']
                    ))
                session.bulk_save_objects(forecast_records)
                session.commit()
            
            return {
                'experiment_id': experiment_id,
                'metrics': metrics,
                'forecasts': forecasts,
                'backtest_results': backtest_results,
                'model_info': model.get_model_info()
            }

