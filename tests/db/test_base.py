from weight_dynamics.db.base import NAMING_CONVENTION, Base


def test_base_uses_stable_constraint_naming_convention() -> None:
    """All database models should use deterministic constraint names."""

    assert dict(Base.metadata.naming_convention) == NAMING_CONVENTION