import os
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from weight_dynamics.core.config import get_settings

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TEST_DATABASE_NAME = "weight_dynamics_test"
TEST_DATABASE_USER = "weight_ai_test"

DEFAULT_TEST_DATABASE_URL = (
    "postgresql+psycopg://"
    "weight_ai_test:weight_ai_test_password@127.0.0.1:5433/"
    "weight_dynamics_test"
)

TEST_DATABASE_URL = os.getenv(
    "WEIGHT_AI_TEST_DATABASE_URL",
    DEFAULT_TEST_DATABASE_URL,
)


@contextmanager
def use_test_database_settings() -> Generator[None, None, None]:
    """Temporarily direct application settings to the test database."""

    previous_database_url = os.environ.get("WEIGHT_AI_DATABASE_URL")
    os.environ["WEIGHT_AI_DATABASE_URL"] = TEST_DATABASE_URL
    get_settings.cache_clear()

    try:
        yield
    finally:
        if previous_database_url is None:
            os.environ.pop("WEIGHT_AI_DATABASE_URL", None)
        else:
            os.environ["WEIGHT_AI_DATABASE_URL"] = previous_database_url

        get_settings.cache_clear()


@pytest.fixture(scope="session")
def integration_engine() -> Generator[Engine, None, None]:
    """Prepare the test schema and provide an isolated database engine."""

    with use_test_database_settings():
        alembic_config = Config(str(PROJECT_ROOT / "alembic.ini"))
        command.upgrade(alembic_config, "head")

    test_engine = create_engine(
        TEST_DATABASE_URL,
        pool_pre_ping=True,
        connect_args={"connect_timeout": 5},
    )

    try:
        with test_engine.connect() as connection:
            database_name = connection.scalar(text("SELECT current_database()"))
            database_user = connection.scalar(text("SELECT current_user"))

        if database_name != TEST_DATABASE_NAME or database_user != TEST_DATABASE_USER:
            raise RuntimeError("Integration tests are not connected to the isolated test database.")

        yield test_engine
    finally:
        test_engine.dispose()


@pytest.fixture
def db_session(integration_engine: Engine) -> Generator[Session, None, None]:
    """Provide a transactionally isolated session for one test."""

    connection = integration_engine.connect()
    transaction = connection.begin()

    session = Session(
        bind=connection,
        autoflush=False,
        expire_on_commit=False,
        join_transaction_mode="create_savepoint",
    )

    try:
        yield session
    finally:
        session.close()

        if transaction.is_active:
            transaction.rollback()

        connection.close()
