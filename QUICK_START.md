# Quick Start Guide

This guide will get you up and running in 5 minutes.

## Step 1: Setup (2 minutes)

```bash
# Install dependencies
pip install -r requirements.txt

# Create database
createdb grid_load_forecasting

# Setup schema
python scripts/setup_database.py
```

## Step 2: Load Data (1 minute)

```bash
# Generate and load sample data
python scripts/load_sample_data.py

# Process features
python scripts/process_features.py
```

## Step 3: Run Experiment (1 minute)

```bash
# Run a forecasting experiment
python scripts/run_experiment.py \
    --name "quick_test" \
    --model prophet
```

## Step 4: Explore Results (1 minute)

```bash
# Start dashboard
streamlit run src/dashboard/app.py

# Or start API
python -m src.api.main
```

## Verify Installation

Run tests to ensure everything works:
```bash
pytest tests/test_data_validation.py -v
```

## Common Commands

```bash
# View experiment results
python -c "
from src.database.connection import get_db_session
from src.database.models import Experiment
with get_db_session() as session:
    exps = session.query(Experiment).all()
    for exp in exps:
        print(f'{exp.name}: MAE={exp.mae:.2f}, RMSE={exp.rmse:.2f}')
"

# Generate forecast
python -c "
from src.forecasting.pipeline import ForecastingPipeline
pipeline = ForecastingPipeline()
result = pipeline.run_experiment('test', model_type='prophet')
print(f'MAE: {result[\"metrics\"][\"mae\"]:.2f}')
"
```

## Next Steps

1. Explore the dashboard: http://localhost:8501
2. Check API docs: http://localhost:8000/docs
3. Read the full README.md for detailed usage
4. Review ARCHITECTURE.md for system design

## Troubleshooting

**Database connection error?**
- Check PostgreSQL is running: `pg_isready`
- Verify credentials in `config.yaml`

**Import errors?**
- Ensure you're in the project root directory
- Activate virtual environment: `source venv/bin/activate`

**No data in dashboard?**
- Run `python scripts/load_sample_data.py` first
- Check database has records: `psql grid_load_forecasting -c "SELECT COUNT(*) FROM raw_data;"`

