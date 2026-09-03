from sqlalchemy import CheckConstraint, UniqueConstraint, inspect

from weight_dynamics.db.base import Base
from weight_dynamics.db.models import User, WeightMeasurement


def test_weight_measurement_table_is_registered() -> None:
    assert "weight_measurements" in Base.metadata.tables


def test_user_has_many_weight_measurements() -> None:
    relationship = inspect(User).relationships["weight_measurements"]
    foreign_key = next(iter(WeightMeasurement.__table__.c.user_id.foreign_keys))

    assert relationship.uselist is True
    assert foreign_key.target_fullname == "users.id"
    assert foreign_key.ondelete == "CASCADE"


def test_weight_measurement_has_data_quality_constraints() -> None:
    constraints = {
        constraint.name
        for constraint in WeightMeasurement.__table__.constraints
        if isinstance(constraint, (CheckConstraint, UniqueConstraint))
    }

    assert any(name is not None and name.endswith("weight_kg_range") for name in constraints)
    assert any(name is not None and name.endswith("source_values") for name in constraints)
    assert "uq_weight_measurements_user_measured_at" in constraints
