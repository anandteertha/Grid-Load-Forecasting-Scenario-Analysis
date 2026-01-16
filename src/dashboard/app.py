"""Streamlit dashboard for grid load forecasting."""
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
from sqlalchemy.orm import Session

from src.database.connection import get_db_session
from src.data.loader import load_raw_data, load_processed_data
from src.forecasting.pipeline import ForecastingPipeline
from src.models.factory import create_model
from src.features.engineering import FeatureEngineer
from src.forecasting.scenario import ScenarioAnalyzer
from src.config import CONFIG


st.set_page_config(
    page_title="Grid Load Forecasting Dashboard",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ Grid Load Forecasting & Scenario Analysis")
st.markdown("Time-series forecasting and what-if scenario analysis for grid load data")


@st.cache_data(ttl=300)
def load_data_from_db(start_date=None, end_date=None):
    """Load data from database."""
    with get_db_session() as session:
        return load_raw_data(session, start_date=start_date, end_date=end_date)


def main():
    """Main dashboard application."""
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page",
        ["Overview", "Data Explorer", "Forecasts", "Experiments", "Scenarios", "Metrics"]
    )
    
    if page == "Overview":
        show_overview()
    elif page == "Data Explorer":
        show_data_explorer()
    elif page == "Forecasts":
        show_forecasts()
    elif page == "Experiments":
        show_experiments()
    elif page == "Scenarios":
        show_scenarios()
    elif page == "Metrics":
        show_metrics()


def show_overview():
    """Show overview dashboard."""
    st.header("Overview")
    
    with get_db_session() as session:
        from src.database.models import RawData, Experiment, Scenario
        
        # Stats
        col1, col2, col3, col4 = st.columns(4)
        
        raw_count = session.query(RawData).count()
        exp_count = session.query(Experiment).count()
        scenario_count = session.query(Scenario).count()
        
        col1.metric("Data Points", f"{raw_count:,}")
        col2.metric("Experiments", exp_count)
        col3.metric("Scenarios", scenario_count)
        col4.metric("Status", "🟢 Active")
        
        # Recent data visualization
        st.subheader("Recent Load Data")
        
        # Load recent data
        end_date = datetime.now()
        start_date = end_date - timedelta(days=7)
        df = load_data_from_db(start_date=start_date, end_date=end_date)
        
        if len(df) > 0:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df.index,
                y=df['load_mw'],
                mode='lines',
                name='Load (MW)',
                line=dict(color='blue', width=2)
            ))
            fig.update_layout(
                title="Last 7 Days of Load Data",
                xaxis_title="Time",
                yaxis_title="Load (MW)",
                hovermode='x unified',
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No data available. Please load data first.")


def show_data_explorer():
    """Show data explorer."""
    st.header("Data Explorer")
    
    col1, col2 = st.columns(2)
    
    with col1:
        start_date = st.date_input("Start Date", value=datetime.now() - timedelta(days=30))
    with col2:
        end_date = st.date_input("End Date", value=datetime.now())
    
    if st.button("Load Data"):
        df = load_data_from_db(start_date=start_date, end_date=end_date)
        
        if len(df) > 0:
            st.success(f"Loaded {len(df):,} records")
            
            # Summary statistics
            st.subheader("Summary Statistics")
            st.dataframe(df.describe())
            
            # Visualizations
            st.subheader("Visualizations")
            
            tab1, tab2, tab3 = st.tabs(["Load", "Temperature", "Load vs Temperature"])
            
            with tab1:
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=df.index,
                    y=df['load_mw'],
                    mode='lines',
                    name='Load (MW)'
                ))
                fig.update_layout(title="Load Over Time", xaxis_title="Time", yaxis_title="Load (MW)")
                st.plotly_chart(fig, use_container_width=True)
            
            with tab2:
                if 'temperature_c' in df.columns:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=df.index,
                        y=df['temperature_c'],
                        mode='lines',
                        name='Temperature (°C)'
                    ))
                    fig.update_layout(title="Temperature Over Time", xaxis_title="Time", yaxis_title="Temperature (°C)")
                    st.plotly_chart(fig, use_container_width=True)
            
            with tab3:
                if 'temperature_c' in df.columns:
                    fig = px.scatter(
                        df.reset_index(),
                        x='temperature_c',
                        y='load_mw',
                        title="Load vs Temperature",
                        labels={'temperature_c': 'Temperature (°C)', 'load_mw': 'Load (MW)'}
                    )
                    st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No data found for the selected date range.")


def show_forecasts():
    """Show forecasting interface."""
    st.header("Generate Forecasts")
    
    col1, col2 = st.columns(2)
    
    with col1:
        model_type = st.selectbox("Model Type", ["prophet", "arima"])
        horizon = st.number_input("Forecast Horizon (hours)", min_value=1, max_value=168, value=24)
    
    with col2:
        use_custom_dates = st.checkbox("Use Custom Date Range")
        if use_custom_dates:
            start_date = st.date_input("Start Date")
            end_date = st.date_input("End Date")
    
    if st.button("Generate Forecast"):
        with st.spinner("Generating forecast..."):
            try:
                with get_db_session() as session:
                    # Load data
                    raw_data = load_raw_data(session)
                    
                    if len(raw_data) == 0:
                        st.error("No data available. Please load data first.")
                        return
                    
                    # Feature engineering
                    feature_engineer = FeatureEngineer()
                    processed_data = feature_engineer.transform(raw_data)
                    
                    # Train model
                    model = create_model(model_type)
                    model.fit(processed_data)
                    
                    # Generate forecast
                    forecast = model.predict(horizon)
                    
                    # Visualize
                    st.subheader("Forecast Results")
                    
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=processed_data.index[-168:],  # Last week of actual
                        y=processed_data['load_mw'].values[-168:],
                        mode='lines',
                        name='Historical Load',
                        line=dict(color='blue')
                    ))
                    fig.add_trace(go.Scatter(
                        x=forecast.index,
                        y=forecast['predicted_load'],
                        mode='lines',
                        name='Forecast',
                        line=dict(color='red', dash='dash')
                    ))
                    if 'confidence_lower' in forecast.columns:
                        fig.add_trace(go.Scatter(
                            x=forecast.index,
                            y=forecast['confidence_upper'],
                            mode='lines',
                            name='Upper Confidence',
                            line=dict(color='gray', width=0),
                            showlegend=False
                        ))
                        fig.add_trace(go.Scatter(
                            x=forecast.index,
                            y=forecast['confidence_lower'],
                            mode='lines',
                            name='Confidence Interval',
                            fill='tonexty',
                            fillcolor='rgba(128,128,128,0.2)',
                            line=dict(color='gray', width=0)
                        ))
                    
                    fig.update_layout(
                        title=f"{model_type.upper()} Forecast - {horizon} hours ahead",
                        xaxis_title="Time",
                        yaxis_title="Load (MW)",
                        hovermode='x unified'
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Show forecast table
                    st.subheader("Forecast Values")
                    st.dataframe(forecast.reset_index())
                    
            except Exception as e:
                st.error(f"Error generating forecast: {str(e)}")


def show_experiments():
    """Show experiments interface."""
    st.header("Experiments")
    
    with get_db_session() as session:
        from src.database.models import Experiment
        
        experiments = session.query(Experiment).order_by(Experiment.created_at.desc()).limit(20).all()
        
        if experiments:
            st.subheader("Recent Experiments")
            
            for exp in experiments:
                with st.expander(f"{exp.name} - {exp.model_type.upper()} - {exp.created_at.strftime('%Y-%m-%d %H:%M')}"):
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.write(f"**Model Type:** {exp.model_type}")
                        st.write(f"**Train Period:** {exp.train_start.strftime('%Y-%m-%d')} to {exp.train_end.strftime('%Y-%m-%d')}")
                        st.write(f"**Test Period:** {exp.test_start.strftime('%Y-%m-%d')} to {exp.test_end.strftime('%Y-%m-%d')}")
                    
                    with col2:
                        st.metric("MAE", f"{exp.mae:.2f}")
                        st.metric("RMSE", f"{exp.rmse:.2f}")
                        st.metric("MAPE", f"{exp.mape:.2f}%")
                        st.metric("R² Score", f"{exp.r2_score:.4f}")
        else:
            st.info("No experiments found. Create one using the API or scripts.")


def show_scenarios():
    """Show scenario analysis interface."""
    st.header("Scenario Analysis")
    
    st.subheader("Run New Scenario")
    
    col1, col2 = st.columns(2)
    
    with col1:
        scenario_name = st.text_input("Scenario Name", "high_demand")
        load_multiplier = st.slider("Load Multiplier", 0.5, 2.0, 1.2, 0.1)
        horizon = st.number_input("Forecast Horizon (hours)", min_value=1, max_value=168, value=24)
    
    with col2:
        temperature_adjustment = st.number_input("Temperature Adjustment (°C)", -10.0, 10.0, 0.0, 0.5)
    
    scenario_params = {
        "name": scenario_name,
        "load_multiplier": load_multiplier,
        "temperature_adjustment": temperature_adjustment
    }
    
    if st.button("Run Scenario"):
        with st.spinner("Running scenario..."):
            try:
                with get_db_session() as session:
                    raw_data = load_raw_data(session)
                    
                    if len(raw_data) == 0:
                        st.error("No data available.")
                        return
                    
                    feature_engineer = FeatureEngineer()
                    processed_data = feature_engineer.transform(raw_data)
                    
                    model = create_model()
                    model.fit(processed_data)
                    
                    scenario_analyzer = ScenarioAnalyzer()
                    forecast = scenario_analyzer.run_scenario(
                        model, processed_data, scenario_params, horizon
                    )
                    
                    # Visualize
                    st.subheader("Scenario Results")
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=forecast.index,
                        y=forecast['predicted_load'],
                        mode='lines',
                        name=scenario_name,
                        line=dict(color='red', width=2)
                    ))
                    fig.update_layout(
                        title=f"Scenario: {scenario_name}",
                        xaxis_title="Time",
                        yaxis_title="Load (MW)"
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    st.success("Scenario completed!")
                    
            except Exception as e:
                st.error(f"Error running scenario: {str(e)}")
    
    # Show saved scenarios
    st.subheader("Saved Scenarios")
    with get_db_session() as session:
        from src.database.models import Scenario
        scenarios = session.query(Scenario).order_by(Scenario.created_at.desc()).limit(10).all()
        
        if scenarios:
            for scenario in scenarios:
                st.write(f"**{scenario.name}** - {scenario.created_at.strftime('%Y-%m-%d %H:%M')}")
                st.json(scenario.parameters)
        else:
            st.info("No saved scenarios.")


def show_metrics():
    """Show metrics and breakdowns."""
    st.header("Metrics & Breakdowns")
    
    with get_db_session() as session:
        from src.database.models import Experiment, BacktestRun
        import json
        
        experiments = session.query(Experiment).order_by(Experiment.created_at.desc()).limit(10).all()
        
        if not experiments:
            st.info("No experiments found.")
            return
        
        exp_options = {f"{exp.name} ({exp.model_type})": exp.id for exp in experiments}
        selected_exp_name = st.selectbox("Select Experiment", list(exp_options.keys()))
        selected_exp_id = exp_options[selected_exp_name]
        
        # Get backtest results
        backtest_runs = session.query(BacktestRun).filter(BacktestRun.experiment_id == selected_exp_id).all()
        
        if backtest_runs:
            # Aggregate metrics
            st.subheader("Overall Metrics")
            
            avg_mae = sum(run.mae for run in backtest_runs) / len(backtest_runs)
            avg_rmse = sum(run.rmse for run in backtest_runs) / len(backtest_runs)
            avg_mape = sum(run.mape for run in backtest_runs) / len(backtest_runs)
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Average MAE", f"{avg_mae:.2f}")
            col2.metric("Average RMSE", f"{avg_rmse:.2f}")
            col3.metric("Average MAPE", f"{avg_mape:.2f}%")
            
            # Breakdowns
            if backtest_runs[0].metrics_by_season:
                st.subheader("Breakdown by Season")
                season_data = json.loads(backtest_runs[0].metrics_by_season)
                
                if season_data:
                    season_df = pd.DataFrame(season_data).T
                    st.dataframe(season_df)
            
            if backtest_runs[0].metrics_by_day_type:
                st.subheader("Breakdown by Day Type")
                day_type_data = json.loads(backtest_runs[0].metrics_by_day_type)
                
                if day_type_data:
                    day_type_df = pd.DataFrame(day_type_data).T
                    st.dataframe(day_type_df)
        else:
            st.info("No backtest results available for this experiment.")


if __name__ == "__main__":
    main()

