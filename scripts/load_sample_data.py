"""Script to load sample data into the database."""
import sys
from pathlib import Path
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.database.connection import get_db_session
from src.data.generator import generate_synthetic_load_data, save_to_database


def main():
    """Load sample data."""
    print("Generating synthetic load data...")
    
    # Generate 2 years of hourly data
    df = generate_synthetic_load_data(
        start_date="2023-01-01",
        end_date="2024-12-31",
        freq="1H",
        seed=42
    )
    
    print(f"Generated {len(df)} records")
    print(f"Date range: {df.index[0]} to {df.index[-1]}")
    print(f"Load range: {df['load_mw'].min():.2f} - {df['load_mw'].max():.2f} MW")
    
    # Save to database
    print("\nSaving to database...")
    with get_db_session() as session:
        save_to_database(df.reset_index(), session)
    
    print("Data loaded successfully!")


if __name__ == "__main__":
    main()

