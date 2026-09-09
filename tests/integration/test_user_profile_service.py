from datetime import date
from decimal import Decimal
from uuid import uuid4

import pytest
from sqlalchemy.orm import Session

from weight_dynamics.db.models import User, UserProfile
from weight_dynamics.repositories import UserRepository
from weight_dynamics.schemas import UserProfileUpdate
from weight_dynamics.services import (
    UserNotFoundError,
    UserProfileService,
)

pytestmark = pytest.mark.integration


def create_user(
    session: Session,
    email: str,
    *,
    profile: UserProfile | None = None,
) -> User:
    """Create a user with an optional personal profile."""

    user = User(
        email=email,
        password_hash="test-password-hash",
        profile=profile,
    )
    session.add(user)
    session.flush()

    return user


def test_update_creates_missing_profile(
    db_session: Session,
) -> None:
    user = create_user(
        db_session,
        "profile-service-create@example.com",
    )
    service = UserProfileService(db_session)

    profile = service.update(
        user.id,
        UserProfileUpdate(
            display_name="Lisa",
            height_cm=Decimal("168.50"),
        ),
    )

    assert profile.user_id == user.id
    assert profile.display_name == "Lisa"
    assert profile.height_cm == Decimal("168.50")
    assert profile.timezone == "UTC"

    db_session.expire_all()
    stored_user = UserRepository(db_session).get_by_id(user.id)

    assert stored_user is not None
    assert stored_user.profile is not None
    assert stored_user.profile.display_name == "Lisa"


def test_update_changes_only_provided_fields(
    db_session: Session,
) -> None:
    user = create_user(
        db_session,
        "profile-service-partial@example.com",
        profile=UserProfile(
            display_name="Original Name",
            birth_date=date(1995, 4, 12),
            biological_sex="female",
            height_cm=Decimal("168.50"),
            timezone="Europe/Warsaw",
        ),
    )
    service = UserProfileService(db_session)

    profile = service.update(
        user.id,
        UserProfileUpdate(
            display_name="Updated Name",
            timezone="America/New_York",
        ),
    )

    assert profile.display_name == "Updated Name"
    assert profile.birth_date == date(1995, 4, 12)
    assert profile.biological_sex == "female"
    assert profile.height_cm == Decimal("168.50")
    assert profile.timezone == "America/New_York"


def test_update_clears_optional_profile_fields(
    db_session: Session,
) -> None:
    user = create_user(
        db_session,
        "profile-service-clear@example.com",
        profile=UserProfile(
            display_name="Lisa",
            birth_date=date(1995, 4, 12),
            biological_sex="female",
            height_cm=Decimal("168.50"),
            timezone="Europe/Warsaw",
        ),
    )
    service = UserProfileService(db_session)

    profile = service.update(
        user.id,
        UserProfileUpdate(
            display_name=None,
            birth_date=None,
            biological_sex=None,
            height_cm=None,
        ),
    )

    assert profile.display_name is None
    assert profile.birth_date is None
    assert profile.biological_sex is None
    assert profile.height_cm is None
    assert profile.timezone == "Europe/Warsaw"


def test_update_changes_only_selected_user(
    db_session: Session,
) -> None:
    selected_user = create_user(
        db_session,
        "profile-service-selected@example.com",
    )
    other_user = create_user(
        db_session,
        "profile-service-other@example.com",
    )
    service = UserProfileService(db_session)

    service.update(
        selected_user.id,
        UserProfileUpdate(display_name="Selected User"),
    )

    stored_other_user = UserRepository(db_session).get_by_id(
        other_user.id,
    )

    assert stored_other_user is not None
    assert stored_other_user.profile is None


def test_update_rejects_missing_user(
    db_session: Session,
) -> None:
    service = UserProfileService(db_session)

    with pytest.raises(UserNotFoundError):
        service.update(
            uuid4(),
            UserProfileUpdate(display_name="Missing User"),
        )
