from collections.abc import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from weight_dynamics.core.config import get_settings

settings = get_settings()

engine: Engine = create_engine(
    settings.database_url.get_secret_value(),
    pool_pre_ping=True,
    pool_recycle=1800,
    connect_args={"connect_timeout": 5},
)

SessionFactory = sessionmaker(
    bind=engine,
    class_=Session,
    autoflush=False,
    expire_on_commit=False,
)


def get_db_session() -> Generator[Session, None, None]:
    """Provide a database session and always close it after use."""

    with SessionFactory() as session:
        yield session


def check_database_connection() -> bool:
    """Run a minimal query to confirm that PostgreSQL is reachable."""

    with engine.connect() as connection:
        return connection.scalar(text("SELECT 1")) == 1