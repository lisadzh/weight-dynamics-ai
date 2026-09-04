import pytest
from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

pytestmark = pytest.mark.integration

EXPECTED_TABLES = {
    "alembic_version",
    "daily_health_records",
    "user_profiles",
    "users",
    "weight_measurements",
}


def test_integration_session_uses_isolated_database(
    db_session: Session,
) -> None:
    assert db_session.scalar(text("SELECT current_database()")) == "weight_dynamics_test"
    assert db_session.scalar(text("SELECT current_user")) == "weight_ai_test"


def test_migrations_create_expected_tables(
    integration_engine: Engine,
) -> None:
    table_names = set(inspect(integration_engine).get_table_names())

    assert EXPECTED_TABLES <= table_names
