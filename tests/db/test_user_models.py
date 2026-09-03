from sqlalchemy import CheckConstraint, inspect

from weight_dynamics.db.base import Base
from weight_dynamics.db.models import User, UserProfile


def test_user_tables_are_registered() -> None:
    expected_tables = {"users", "user_profiles"}

    assert expected_tables.issubset(Base.metadata.tables)


def test_user_and_profile_have_one_to_one_relationship() -> None:
    relationship = inspect(User).relationships["profile"]
    primary_key_columns = [
        column.name for column in UserProfile.__table__.primary_key.columns
    ]
    user_id_foreign_key = next(
        iter(UserProfile.__table__.c.user_id.foreign_keys)
    )

    assert relationship.uselist is False
    assert primary_key_columns == ["user_id"]
    assert user_id_foreign_key.target_fullname == "users.id"


def test_user_profile_has_data_quality_constraints() -> None:
    constraint_names = {
        constraint.name
        for constraint in UserProfile.__table__.constraints
        if isinstance(constraint, CheckConstraint)
    }

    assert any(
        name is not None and name.endswith("height_cm_range")
        for name in constraint_names
    )
    assert any(
        name is not None and name.endswith("biological_sex_values")
        for name in constraint_names
    )