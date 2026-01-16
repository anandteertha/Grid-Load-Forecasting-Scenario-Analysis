"""Database connection and session management."""
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.pool import NullPool
from contextlib import contextmanager
from typing import Generator
from src.config import CONFIG


def get_database_url() -> str:
    """Construct database URL from config."""
    db_config = CONFIG['database']
    return (
        f"postgresql://{db_config['user']}:{db_config['password']}"
        f"@{db_config['host']}:{db_config['port']}/{db_config['database']}"
    )


# Create engine
engine = create_engine(
    get_database_url(),
    poolclass=NullPool,
    echo=False,
    connect_args={"connect_timeout": 10}
)

# Create session factory
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


@contextmanager
def get_db_session() -> Generator[Session, None, None]:
    """Context manager for database sessions."""
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_database():
    """Initialize database tables."""
    from src.database.models import Base
    Base.metadata.create_all(bind=engine)


def drop_database():
    """Drop all database tables."""
    from src.database.models import Base
    Base.metadata.drop_all(bind=engine)

