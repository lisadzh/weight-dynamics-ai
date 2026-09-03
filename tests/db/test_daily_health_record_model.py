from sqlalchemy import CheckConstraint, UniqueConstraint, inspect

from weight_dynamics.db.base import Base
from weight_dynamics.db.models import DailyHealthRecord, User


def test_daily_health_record_table_is_registered() -> None:
    assert "daily_health_records" in Base.metadata.tables


def test_user_has_many_daily_health_records() -> None:
    relationship = inspect(User).relationships["daily_health_records"]
    foreign_key = next(iter(DailyHealthRecord.__table__.c.user_id.foreign_keys))

    assert relationship.uselist is True
    assert foreign_key.target_fullname == "users.id"
    assert foreign_key.ondelete == "CASCADE"


def test_daily_observation_fields_are_nullable() -> None:
    table = DailyHealthRecord.__table__

    assert table.c.calories_kcal.nullable is True
    assert table.c.steps.nullable is True
    assert table.c.sleep_minutes.nullable is True
    assert table.c.stress_level.nullable is True
    assert table.c.record_date.nullable is False
    assert table.c.source.nullable is False


def test_daily_health_record_has_data_quality_constraints() -> None:
    constraint_names = {
        constraint.name
        for constraint in DailyHealthRecord.__table__.constraints
        if isinstance(constraint, (CheckConstraint, UniqueConstraint))
    }
    expected_suffixes = {
        "calories_kcal_range",
        "macronutrients_range",
        "water_ml_range",
        "steps_range",
        "active_minutes_range",
        "sleep_minutes_range",
        "stress_level_range",
        "source_values",
        "has_observation",
    }

    assert all(
        any(name is not None and name.endswith(expected_suffix) for name in constraint_names)
        for expected_suffix in expected_suffixes
    )
    assert "uq_daily_health_records_user_record_date" in constraint_names
