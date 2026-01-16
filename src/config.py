"""Configuration management for the application."""
import yaml
import os
from pathlib import Path
from typing import Dict, Any


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file."""
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    
    # Override with environment variables if present
    db_config = config.get('database', {})
    db_config['host'] = os.getenv('DATABASE_HOST', db_config.get('host', 'localhost'))
    db_config['port'] = int(os.getenv('DATABASE_PORT', db_config.get('port', 5432)))
    db_config['database'] = os.getenv('DATABASE_NAME', db_config.get('database', 'grid_load_forecasting'))
    db_config['user'] = os.getenv('DATABASE_USER', db_config.get('user', 'postgres'))
    db_config['password'] = os.getenv('DATABASE_PASSWORD', db_config.get('password', 'postgres'))
    
    return config


# Global config instance
CONFIG = load_config()

