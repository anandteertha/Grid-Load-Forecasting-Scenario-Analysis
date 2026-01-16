"""Script to process features and save to database."""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.database.connection import get_db_session
from src.data.loader import load_raw_data
from src.features.engineering import FeatureEngineer


def main():
    """Process features and save to database."""
    print("Loading raw data...")
    
    with get_db_session() as session:
        raw_data = load_raw_data(session)
        
        if len(raw_data) == 0:
            print("No raw data found. Please run load_sample_data.py first.")
            return
        
        print(f"Loaded {len(raw_data)} records")
        
        print("\nEngineering features...")
        feature_engineer = FeatureEngineer(version="v1.0")
        processed_data = feature_engineer.transform(raw_data)
        
        print(f"Created {len(processed_data.columns)} features")
        print(f"Feature columns: {list(processed_data.columns)[:10]}...")
        
        print("\nSaving processed data to database...")
        feature_engineer.save_to_database(processed_data, session)
        
        print("Feature processing completed!")


if __name__ == "__main__":
    main()

