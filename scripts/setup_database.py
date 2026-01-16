"""Script to set up the database."""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.database.connection import init_database, drop_database
from src.config import CONFIG


def main():
    """Initialize database."""
    print("Initializing database...")
    print(f"Database: {CONFIG['database']['database']}")
    
    # Drop existing tables (optional - comment out to keep existing data)
    # drop_database()
    # print("Dropped existing tables")
    
    # Create tables
    init_database()
    print("Database tables created successfully!")


if __name__ == "__main__":
    main()

