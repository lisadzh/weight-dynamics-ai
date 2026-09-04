from uuid import UUID, uuid4

import pytest
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from weight_dynamics.db.models import User, UserProfile
from weight_dynamics.repositories import UserRepository

pytestmark = pytest.mark.integration


def build_user(email: str) -> User:
    """Build a valid user for repository integration tests."""

    return User(
        email=email,
        password_hash="integration-test-password-hash",
        profile=UserProfile(
            display_name="Integration User",
            timezone="UTC",
        ),
    )


def test_add_and_get_user_by_email(db_session: Session) -> None:
    repository = UserRepository(db_session)
    user = build_user("repository@example.com")

    saved_user = repository.add(user)

    assert saved_user is user
    assert isinstance(saved_user.id, UUID)
    assert saved_user.created_at is not None

    user_id = saved_user.id
    db_session.expunge_all()

    found_user = repository.get_by_email("repository@example.com")

    assert found_user is not None
    assert found_user.id == user_id
    assert found_user.profile is not None
    assert found_user.profile.display_name == "Integration User"


def test_get_by_email_returns_none_for_unknown_user(
    db_session: Session,
) -> None:
    repository = UserRepository(db_session)

    assert repository.get_by_email("missing@example.com") is None


def test_get_user_by_id(db_session: Session) -> None:
    repository = UserRepository(db_session)
    user = build_user("repository-id@example.com")
    repository.add(user)

    user_id = user.id
    db_session.expunge_all()

    found_user = repository.get_by_id(user_id)

    assert found_user is not None
    assert found_user.email == "repository-id@example.com"


def test_get_by_id_returns_none_for_unknown_user(
    db_session: Session,
) -> None:
    repository = UserRepository(db_session)

    assert repository.get_by_id(uuid4()) is None


def test_add_rejects_duplicate_email(db_session: Session) -> None:
    repository = UserRepository(db_session)
    repository.add(build_user("duplicate@example.com"))

    with pytest.raises(IntegrityError):
        repository.add(build_user("duplicate@example.com"))
