"""Script to run a forecasting experiment."""
import sys
from pathlib import Path
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.forecasting.pipeline import ForecastingPipeline


def main():
    """Run a forecasting experiment."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Run a forecasting experiment")
    parser.add_argument("--name", type=str, default=f"experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}", help="Experiment name")
    parser.add_argument("--model", type=str, default="prophet", choices=["prophet", "arima"], help="Model type")
    parser.add_argument("--train-start", type=str, default="2023-01-01", help="Training start date")
    parser.add_argument("--train-end", type=str, default="2024-09-30", help="Training end date")
    parser.add_argument("--test-start", type=str, default="2024-10-01", help="Test start date")
    parser.add_argument("--test-end", type=str, default="2024-12-31", help="Test end date")
    parser.add_argument("--no-backtest", action="store_true", help="Skip backtesting")
    
    args = parser.parse_args()
    
    print(f"Running experiment: {args.name}")
    print(f"Model: {args.model}")
    print(f"Train period: {args.train_start} to {args.train_end}")
    print(f"Test period: {args.test_start} to {args.test_end}")
    
    pipeline = ForecastingPipeline()
    
    result = pipeline.run_experiment(
        experiment_name=args.name,
        model_type=args.model,
        train_start=datetime.fromisoformat(args.train_start),
        train_end=datetime.fromisoformat(args.train_end),
        test_start=datetime.fromisoformat(args.test_start),
        test_end=datetime.fromisoformat(args.test_end),
        run_backtest=not args.no_backtest,
        save_results=True
    )
    
    print("\n" + "="*50)
    print("Experiment Results")
    print("="*50)
    print(f"Experiment ID: {result['experiment_id']}")
    print(f"\nMetrics:")
    for metric, value in result['metrics'].items():
        print(f"  {metric.upper()}: {value:.4f}")
    
    if result.get('backtest_results'):
        print(f"\nBacktest: {len(result['backtest_results'])} windows completed")


if __name__ == "__main__":
    main()

