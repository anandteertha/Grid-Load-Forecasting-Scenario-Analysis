# Grid Load Forecasting & Scenario Analysis

A comprehensive time-series forecasting system for grid load prediction with scenario analysis capabilities, built with Python and PostgreSQL. This project implements a complete forecasting pipeline with feature engineering, model training/evaluation, backtesting, and what-if scenario analysis.

## 📋 Overview

This project provides:
- **Time-series forecasting** using Prophet and ARIMA models
- **Feature engineering pipeline** with lag features, rolling statistics, and seasonality
- **Backtesting framework** with walk-forward validation and error breakdowns
- **Scenario analysis** for what-if forecasting with parameter variations
- **PostgreSQL storage** for raw data, processed features, model outputs, and experiments
- **REST API** (FastAPI) for programmatic access
- **Interactive dashboard** (Streamlit) for visualization and analysis
- **Automated testing** for data validation and model regression

## 🏗️ Architecture

```
┌─────────────────┐
│   Data Source   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐     ┌──────────────────┐
│  Raw Data       │────▶│ Feature Engineer │
│  (PostgreSQL)   │     └────────┬─────────┘
└─────────────────┘              │
                                 ▼
┌─────────────────┐     ┌──────────────────┐
│ Processed Data  │◀────│ Processed Data   │
│  (PostgreSQL)   │     │  (PostgreSQL)    │
└─────────────────┘     └──────────────────┘
                                 │
         ┌───────────────────────┼───────────────────────┐
         │                       │                       │
         ▼                       ▼                       ▼
┌──────────────┐    ┌──────────────────┐    ┌─────────────────┐
│ Forecasting  │    │   Backtesting    │    │   Scenarios     │
│   Models     │    │    Framework     │    │    Analysis     │
└──────┬───────┘    └────────┬─────────┘    └────────┬────────┘
       │                     │                       │
       └─────────────────────┼───────────────────────┘
                             │
              ┌──────────────┼──────────────┐
              │              │              │
              ▼              ▼              ▼
    ┌──────────────┐ ┌────────────┐ ┌──────────────┐
    │ Experiments  │ │ Forecasts  │ │  Scenarios   │
    │ (PostgreSQL) │ │(PostgreSQL)│ │ (PostgreSQL) │
    └──────┬───────┘ └──────┬─────┘ └──────┬───────┘
           │                │               │
           └────────────────┼───────────────┘
                            │
              ┌─────────────┼─────────────┐
              │             │             │
              ▼             ▼             ▼
       ┌──────────┐  ┌──────────┐  ┌──────────┐
       │ FastAPI  │  │Streamlit │  │  Tests   │
       │   API    │  │Dashboard │  │  Suite   │
       └──────────┘  └──────────┘  └──────────┘
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- PostgreSQL 12+
- pip or conda

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd Grid-Load-Forecasting-Scenario-Analysis
   ```

2. **Create and activate virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up PostgreSQL database**
   ```bash
   # Create database
   createdb grid_load_forecasting
   
   # Or use psql:
   psql -U postgres
   CREATE DATABASE grid_load_forecasting;
   ```

5. **Configure database connection**
   
   Edit `config.yaml` or set environment variables:
   ```bash
   export DATABASE_HOST=localhost
   export DATABASE_PORT=5432
   export DATABASE_NAME=grid_load_forecasting
   export DATABASE_USER=postgres
   export DATABASE_PASSWORD=your_password
   ```

6. **Initialize database schema**
   ```bash
   python scripts/setup_database.py
   ```

7. **Load sample data**
   ```bash
   python scripts/load_sample_data.py
   ```

8. **Process features**
   ```bash
   python scripts/process_features.py
   ```

## 📖 Usage

### Running Experiments

Run a forecasting experiment:
```bash
python scripts/run_experiment.py \
    --name "baseline_prophet" \
    --model prophet \
    --train-start "2023-01-01" \
    --train-end "2024-09-30" \
    --test-start "2024-10-01" \
    --test-end "2024-12-31"
```

### Using the API

1. **Start the API server**
   ```bash
   python -m src.api.main
   # Or
   uvicorn src.api.main:app --reload --port 8000
   ```

2. **Access API documentation**
   - Swagger UI: http://localhost:8000/docs
   - ReDoc: http://localhost:8000/redoc

3. **Example API calls**
   ```bash
   # List experiments
   curl http://localhost:8000/experiments
   
   # Create experiment
   curl -X POST http://localhost:8000/experiments \
     -H "Content-Type: application/json" \
     -d '{
       "name": "test_experiment",
       "model_type": "prophet",
       "run_backtest": true
     }'
   
   # Generate forecast
   curl -X POST http://localhost:8000/forecasts \
     -H "Content-Type: application/json" \
     -d '{
       "model_type": "prophet",
       "horizon": 24
     }'
   ```

### Using the Dashboard

1. **Start the Streamlit dashboard**
   ```bash
   streamlit run src/dashboard/app.py
   ```

2. **Access the dashboard**
   - Open http://localhost:8501 in your browser

3. **Dashboard features**
   - **Overview**: High-level statistics and recent data visualization
   - **Data Explorer**: Explore raw and processed data with interactive charts
   - **Forecasts**: Generate and visualize forecasts
   - **Experiments**: View experiment results and metrics
   - **Scenarios**: Run what-if scenario analyses
   - **Metrics**: View detailed error breakdowns by season, day type, and hour

### Python API Usage

```python
from src.forecasting.pipeline import ForecastingPipeline
from datetime import datetime

# Initialize pipeline
pipeline = ForecastingPipeline()

# Run experiment
result = pipeline.run_experiment(
    experiment_name="my_experiment",
    model_type="prophet",
    train_start=datetime(2023, 1, 1),
    train_end=datetime(2024, 9, 30),
    test_start=datetime(2024, 10, 1),
    test_end=datetime(2024, 12, 31),
    run_backtest=True
)

# Access results
print(f"MAE: {result['metrics']['mae']}")
print(f"RMSE: {result['metrics']['rmse']}")
```

## 🔧 Configuration

Configuration is managed through `config.yaml`:

```yaml
database:
  host: localhost
  port: 5432
  database: grid_load_forecasting
  user: postgres
  password: postgres

model:
  default_model: "prophet"
  forecast_horizon: 24
  train_test_split: 0.8

feature_engineering:
  lag_features: [1, 2, 3, 6, 12, 24, 48]
  rolling_windows: [6, 12, 24, 168]
  include_seasonality: true
  include_holidays: true

backtesting:
  initial_train_size: 720
  step_size: 24
  min_train_size: 336
```

## 📊 Database Schema

### Core Tables

- **raw_data**: Raw grid load data with timestamps, load values, temperature, humidity, and holiday flags
- **processed_data**: Feature-engineered data with lag features, rolling statistics, and time features
- **experiments**: Experiment metadata, hyperparameters, and evaluation metrics
- **forecasts**: Forecast predictions with confidence intervals
- **backtest_runs**: Backtesting results with window-based metrics
- **scenarios**: Scenario definitions with parameters
- **scenario_forecasts**: Scenario-specific forecast results

All tables support versioning and include audit timestamps for reproducibility.

## 🧪 Testing

Run the test suite:
```bash
pytest
```

Run with coverage:
```bash
pytest --cov=src --cov-report=html
```

Test categories:
- **Data validation**: Tests for data generation, validation, and train/test splitting
- **Feature engineering**: Tests for feature creation and transformation pipeline
- **Models**: Tests for Prophet and ARIMA models, including regression tests
- **Backtesting**: Tests for backtesting framework and metric calculations
- **API**: Tests for API endpoints

## 📈 Key Features

### 1. Feature Engineering

- **Time features**: Hour, day of week, month, season, cyclical encodings
- **Lag features**: Historical values at 1h, 2h, 3h, 6h, 12h, 24h, 48h intervals
- **Rolling statistics**: Mean, std, min, max over multiple windows
- **Holiday indicators**: Automatic holiday detection and encoding
- **Seasonal decomposition**: Quarterly and seasonal patterns

### 2. Forecasting Models

- **Prophet**: Facebook's Prophet with automatic seasonality detection
- **ARIMA**: Auto-ARIMA with automatic parameter selection
- Extensible architecture for adding new models

### 3. Backtesting

- **Walk-forward validation**: Time-series aware cross-validation
- **Error breakdowns**: Metrics by season, day type (weekday/weekend/holiday), and hour
- **Multiple windows**: Configurable initial size and step size
- **Stored results**: All backtest runs saved to database for analysis

### 4. Scenario Analysis

- **Parameter variations**: Load multipliers, temperature adjustments, etc.
- **Baseline comparison**: Compare scenarios against base case
- **Batch scenarios**: Run multiple scenarios in parallel
- **Stored results**: All scenario forecasts saved for auditability

### 5. Reproducibility

- **Versioned features**: Feature engineering versioning
- **Stored hyperparameters**: All model configurations saved
- **Experiment tracking**: Complete audit trail of all runs
- **Database storage**: All raw data, features, and results persisted

## 🎯 Project Highlights

### Resume-Ready Bullets

- **Built a forecasting pipeline** (feature engineering, train/eval, backtesting) to predict short-term load; tracked metrics and error breakdowns by seasonality and holidays.
- **Stored raw/processed datasets and model outputs** in PostgreSQL with versioned schemas for repeatable experiments and auditability.
- **Exposed results via a lightweight API** and/or dashboard; added automated tests for data validation and model regressions.

### Technical Stack

- **Language**: Python 3.8+
- **Database**: PostgreSQL 12+
- **ML/Stats**: Prophet, pmdarima (ARIMA), statsmodels
- **API**: FastAPI with automatic OpenAPI documentation
- **Dashboard**: Streamlit with Plotly visualizations
- **Testing**: pytest with coverage reporting
- **Data Processing**: pandas, numpy

## 📝 Example Workflow

1. **Data Ingestion**: Load raw grid load data (or generate synthetic data)
   ```bash
   python scripts/load_sample_data.py
   ```

2. **Feature Engineering**: Process raw data into features
   ```bash
   python scripts/process_features.py
   ```

3. **Training & Evaluation**: Run experiments with different models
   ```bash
   python scripts/run_experiment.py --model prophet --name prophet_baseline
   python scripts/run_experiment.py --model arima --name arima_baseline
   ```

4. **Analysis**: View results in dashboard
   ```bash
   streamlit run src/dashboard/app.py
   ```

5. **Scenario Planning**: Run what-if scenarios via API or dashboard

6. **Monitoring**: Use API to programmatically check metrics and generate reports

## 🔍 Troubleshooting

### Database Connection Issues

If you encounter database connection errors:
1. Verify PostgreSQL is running: `pg_isready`
2. Check database credentials in `config.yaml`
3. Ensure database exists: `psql -l | grep grid_load_forecasting`

### Model Training Issues

- **Out of memory**: Reduce training data size or use smaller feature sets
- **Convergence errors**: Adjust hyperparameters in `config.yaml`
- **Missing data**: Ensure data quality with validation scripts

### API/Dashboard Issues

- **Port already in use**: Change ports in `config.yaml`
- **CORS errors**: Check CORS settings in `src/api/main.py`

## 📚 Additional Resources

- [Prophet Documentation](https://facebook.github.io/prophet/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [PostgreSQL Documentation](https://www.postgresql.org/docs/)

## 🤝 Contributing

This is a portfolio project. For improvements:
1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## 📄 License

This project is provided as-is for portfolio and demonstration purposes.

## 👤 Author

Built as a demonstration of:
- Time-series forecasting expertise
- End-to-end ML pipeline development
- Database design and versioning
- API and dashboard development
- Testing and reproducibility practices

---

**Ready to discuss**: This project demonstrates comprehensive skills in ML engineering, data pipelines, and software development. All components are production-ready and well-documented for technical discussions.

