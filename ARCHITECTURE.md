# Architecture Documentation

## System Architecture

### Components Overview

1. **Data Layer**
   - Raw data ingestion and storage
   - Feature engineering pipeline
   - Processed data versioning

2. **Model Layer**
   - Base model interface
   - Multiple forecasting implementations (Prophet, ARIMA)
   - Model factory pattern

3. **Forecasting Layer**
   - Experiment pipeline
   - Backtesting framework
   - Scenario analysis engine

4. **API Layer**
   - RESTful API (FastAPI)
   - Data serialization
   - Error handling

5. **Presentation Layer**
   - Interactive dashboard (Streamlit)
   - Visualizations (Plotly)
   - Real-time updates

6. **Storage Layer**
   - PostgreSQL database
   - Versioned schemas
   - Audit trails

## Data Flow

### Training Pipeline
```
Raw Data → Feature Engineering → Model Training → Evaluation → Storage
```

### Inference Pipeline
```
New Data → Feature Engineering → Model Prediction → Result Storage → API/Dashboard
```

### Backtesting Pipeline
```
Historical Data → Walk-Forward Validation → Metrics Calculation → Breakdown Analysis → Storage
```

## Database Design

### Entity Relationships
- **Experiments** → **Forecasts** (1:N)
- **Experiments** → **BacktestRuns** (1:N)
- **Scenarios** → **ScenarioForecasts** (1:N)
- **Scenarios** → **Experiments** (N:1, optional baseline)

### Key Design Decisions
1. **Versioning**: All processed data includes version tags for reproducibility
2. **Normalization**: Separate tables for raw, processed, and output data
3. **Flexibility**: JSON fields for variable parameters and metrics
4. **Auditability**: Timestamps on all records

## Model Architecture

### Base Model Pattern
All models inherit from `BaseForecastModel` ensuring:
- Consistent interface (fit, predict, evaluate)
- Standardized metrics
- Easy extensibility

### Current Implementations
- **Prophet**: Automatic seasonality detection, handles holidays
- **ARIMA**: Auto-parameter selection, handles trends

## Feature Engineering Strategy

### Temporal Features
- Cyclical encodings for periodic patterns
- Multiple granularities (hour, day, month, year)

### Historical Features
- Multiple lag windows (1h to 48h)
- Captures short-term dependencies

### Statistical Features
- Rolling means and standard deviations
- Multiple window sizes (6h to 168h)
- Captures local patterns

### External Features
- Temperature correlation
- Holiday indicators
- Weekday/weekend patterns

## Testing Strategy

### Unit Tests
- Individual components tested in isolation
- Mock dependencies where appropriate

### Integration Tests
- End-to-end pipeline testing
- Database integration testing

### Regression Tests
- Model performance validation
- Ensures improvements don't degrade existing functionality

## Scalability Considerations

### Current Limitations
- In-memory processing (pandas DataFrames)
- Single-threaded model training
- Synchronous API endpoints

### Future Enhancements
- Distributed processing (Dask/Spark)
- Async API endpoints
- Model serving infrastructure
- Caching layer for frequently accessed data

## Security Considerations

### Current State
- Basic CORS configuration
- No authentication (development only)

### Production Recommendations
- API authentication (JWT/OAuth)
- Database connection encryption
- Input validation and sanitization
- Rate limiting
- Audit logging

## Deployment

### Development
- Local PostgreSQL instance
- Direct script execution
- Hot-reload for API/dashboard

### Production Recommendations
- Docker containerization
- Database connection pooling
- Load balancing for API
- CI/CD pipeline
- Monitoring and alerting

