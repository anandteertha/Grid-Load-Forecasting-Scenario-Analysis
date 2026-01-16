"""FastAPI application for forecasting API."""
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
from datetime import datetime
import pandas as pd
import json
from sqlalchemy.orm import Session

from src.database.connection import get_db_session
from src.forecasting.pipeline import ForecastingPipeline
from src.models.factory import create_model
from src.data.loader import load_raw_data, load_processed_data
from src.features.engineering import FeatureEngineer
from src.forecasting.scenario import ScenarioAnalyzer
from src.config import CONFIG

app = FastAPI(title="Grid Load Forecasting API", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Pydantic models
class ForecastRequest(BaseModel):
    model_type: str = "prophet"
    horizon: int = 24
    start_date: Optional[str] = None
    end_date: Optional[str] = None


class ExperimentRequest(BaseModel):
    name: str
    model_type: str = "prophet"
    train_start: Optional[str] = None
    train_end: Optional[str] = None
    test_start: Optional[str] = None
    test_end: Optional[str] = None
    hyperparameters: Optional[Dict[str, Any]] = None
    run_backtest: bool = True


class ScenarioRequest(BaseModel):
    name: str
    parameters: Dict[str, Any]
    base_experiment_id: Optional[int] = None
    horizon: int = 24


# Dependency
def get_session():
    with get_db_session() as session:
        yield session


@app.get("/")
def root():
    """API root endpoint."""
    return {
        "message": "Grid Load Forecasting API",
        "version": "1.0.0",
        "endpoints": {
            "experiments": "/experiments",
            "forecasts": "/forecasts",
            "scenarios": "/scenarios",
            "metrics": "/metrics"
        }
    }


@app.get("/health")
def health_check(session: Session = Depends(get_session)):
    """Health check endpoint."""
    try:
        # Try a simple query
        from src.database.models import RawData
        count = session.query(RawData).count()
        return {"status": "healthy", "database": "connected", "raw_data_records": count}
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}


@app.post("/experiments")
def create_experiment(request: ExperimentRequest, session: Session = Depends(get_session)):
    """Create and run a forecasting experiment."""
    try:
        pipeline = ForecastingPipeline()
        
        result = pipeline.run_experiment(
            experiment_name=request.name,
            model_type=request.model_type,
            train_start=datetime.fromisoformat(request.train_start) if request.train_start else None,
            train_end=datetime.fromisoformat(request.train_end) if request.train_end else None,
            test_start=datetime.fromisoformat(request.test_start) if request.test_start else None,
            test_end=datetime.fromisoformat(request.test_end) if request.test_end else None,
            hyperparameters=request.hyperparameters,
            run_backtest=request.run_backtest,
            save_results=True
        )
        
        return {
            "success": True,
            "experiment_id": result['experiment_id'],
            "metrics": result['metrics'],
            "model_info": result['model_info']
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/experiments")
def list_experiments(session: Session = Depends(get_session), limit: int = 10):
    """List recent experiments."""
    from src.database.models import Experiment
    
    experiments = session.query(Experiment).order_by(Experiment.created_at.desc()).limit(limit).all()
    
    return [
        {
            "id": exp.id,
            "name": exp.name,
            "model_type": exp.model_type,
            "metrics": {
                "mae": exp.mae,
                "rmse": exp.rmse,
                "mape": exp.mape,
                "r2_score": exp.r2_score
            },
            "created_at": exp.created_at.isoformat()
        }
        for exp in experiments
    ]


@app.get("/experiments/{experiment_id}")
def get_experiment(experiment_id: int, session: Session = Depends(get_session)):
    """Get experiment details."""
    from src.database.models import Experiment
    
    experiment = session.query(Experiment).filter(Experiment.id == experiment_id).first()
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found")
    
    return {
        "id": experiment.id,
        "name": experiment.name,
        "description": experiment.description,
        "model_type": experiment.model_type,
        "hyperparameters": experiment.hyperparameters,
        "train_start": experiment.train_start.isoformat(),
        "train_end": experiment.train_end.isoformat(),
        "test_start": experiment.test_start.isoformat(),
        "test_end": experiment.test_end.isoformat(),
        "metrics": {
            "mae": experiment.mae,
            "mse": experiment.mse,
            "rmse": experiment.rmse,
            "mape": experiment.mape,
            "r2_score": experiment.r2_score
        },
        "created_at": experiment.created_at.isoformat()
    }


@app.get("/experiments/{experiment_id}/forecasts")
def get_forecasts(experiment_id: int, session: Session = Depends(get_session), limit: int = 100):
    """Get forecasts for an experiment."""
    from src.database.models import Forecast
    
    forecasts = (
        session.query(Forecast)
        .filter(Forecast.experiment_id == experiment_id)
        .order_by(Forecast.timestamp)
        .limit(limit)
        .all()
    )
    
    return [
        {
            "timestamp": f.timestamp.isoformat(),
            "actual_load": f.actual_load,
            "predicted_load": f.predicted_load,
            "confidence_lower": f.confidence_lower,
            "confidence_upper": f.confidence_upper
        }
        for f in forecasts
    ]


@app.post("/forecasts")
def create_forecast(request: ForecastRequest, session: Session = Depends(get_session)):
    """Generate a new forecast."""
    try:
        # Load data
        start_date = datetime.fromisoformat(request.start_date) if request.start_date else None
        end_date = datetime.fromisoformat(request.end_date) if request.end_date else None
        
        raw_data = load_raw_data(session, start_date=start_date, end_date=end_date)
        
        if len(raw_data) == 0:
            raise ValueError("No data found for the specified date range")
        
        # Feature engineering
        feature_engineer = FeatureEngineer()
        processed_data = feature_engineer.transform(raw_data)
        
        # Create and train model
        model = create_model(request.model_type)
        model.fit(processed_data)
        
        # Generate forecast
        forecast = model.predict(request.horizon)
        
        # Convert to list
        forecasts_list = []
        for timestamp in forecast.index:
            forecasts_list.append({
                "timestamp": timestamp.isoformat(),
                "predicted_load": float(forecast.loc[timestamp, 'predicted_load']),
                "confidence_lower": float(forecast.loc[timestamp, 'confidence_lower']) if 'confidence_lower' in forecast.columns else None,
                "confidence_upper": float(forecast.loc[timestamp, 'confidence_upper']) if 'confidence_upper' in forecast.columns else None
            })
        
        return {
            "success": True,
            "forecasts": forecasts_list,
            "horizon": request.horizon,
            "model_type": request.model_type
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/scenarios")
def create_scenario(request: ScenarioRequest, session: Session = Depends(get_session)):
    """Run a scenario analysis."""
    try:
        # Load base data
        raw_data = load_raw_data(session)
        
        if len(raw_data) == 0:
            raise ValueError("No data available")
        
        # Feature engineering
        feature_engineer = FeatureEngineer()
        processed_data = feature_engineer.transform(raw_data)
        
        # Load or create base model
        if request.base_experiment_id:
            from src.database.models import Experiment
            experiment = session.query(Experiment).filter(Experiment.id == request.base_experiment_id).first()
            if not experiment:
                raise ValueError(f"Experiment {request.base_experiment_id} not found")
            model = create_model(experiment.model_type, json.loads(experiment.hyperparameters or '{}'))
        else:
            model = create_model()
        
        model.fit(processed_data)
        
        # Run scenario
        scenario_analyzer = ScenarioAnalyzer()
        forecast = scenario_analyzer.run_scenario(
            model, processed_data, request.parameters, request.horizon
        )
        
        # Save to database
        scenario_id = scenario_analyzer.save_to_database(
            request.name,
            request.parameters,
            forecast.index[0],
            forecast.index[-1],
            forecast,
            request.base_experiment_id,
            session
        )
        
        # Convert to list
        forecasts_list = []
        for timestamp in forecast.index:
            forecasts_list.append({
                "timestamp": timestamp.isoformat(),
                "predicted_load": float(forecast.loc[timestamp, 'predicted_load']),
                "scenario_name": request.name
            })
        
        return {
            "success": True,
            "scenario_id": scenario_id,
            "forecasts": forecasts_list
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/scenarios")
def list_scenarios(session: Session = Depends(get_session), limit: int = 10):
    """List recent scenarios."""
    from src.database.models import Scenario
    
    scenarios = session.query(Scenario).order_by(Scenario.created_at.desc()).limit(limit).all()
    
    return [
        {
            "id": s.id,
            "name": s.name,
            "description": s.description,
            "parameters": s.parameters,
            "created_at": s.created_at.isoformat()
        }
        for s in scenarios
    ]


@app.get("/metrics/{experiment_id}")
def get_metrics(experiment_id: int, session: Session = Depends(get_session)):
    """Get detailed metrics for an experiment including breakdowns."""
    from src.database.models import BacktestRun
    
    backtest_runs = (
        session.query(BacktestRun)
        .filter(BacktestRun.experiment_id == experiment_id)
        .all()
    )
    
    if not backtest_runs:
        return {"message": "No backtest results found for this experiment"}
    
    # Aggregate metrics
    all_metrics = []
    for run in backtest_runs:
        metrics = {
            "window_start": run.window_start.isoformat(),
            "window_end": run.window_end.isoformat(),
            "metrics": {
                "mae": run.mae,
                "rmse": run.rmse,
                "mape": run.mape,
                "r2_score": run.r2_score
            },
            "breakdowns": {
                "by_season": json.loads(run.metrics_by_season) if run.metrics_by_season else {},
                "by_day_type": json.loads(run.metrics_by_day_type) if run.metrics_by_day_type else {},
                "by_hour": json.loads(run.metrics_by_hour) if run.metrics_by_hour else {}
            }
        }
        all_metrics.append(metrics)
    
    return {
        "experiment_id": experiment_id,
        "backtest_runs": all_metrics
    }


if __name__ == "__main__":
    import uvicorn
    api_config = CONFIG.get('api', {})
    uvicorn.run(app, host=api_config.get('host', '0.0.0.0'), port=api_config.get('port', 8000))

