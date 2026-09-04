from datetime import date
from decimal import Decimal

import pytest
from pydantic import SecretStr
from sqlalchemy.orm import Session

from weight_dynamics.core.security import verify_password
from weight_dynamics.repositories import UserRepository
from weight_dynamics.schemas import UserProfileCreate, UserRegisterRequest
from weight_dynamics.services import AuthService, EmailAlreadyRegisteredError

pytestmark = pytest.mark.integration


def test_register_creates_user_with_hashed_password_and_profile(
    db_session: Session,
) -> None:
    plain_password = "safe-registration-password"

    request = UserRegisterRequest(
        email=" New.User@Example.com ",
        password=SecretStr(plain_password),
        profile=UserProfileCreate(
            display_name="New User",
            birth_date=date(1998, 5, 14),
            biological_sex="female",
            height_cm=Decimal("168.50"),
            timezone="Europe/Warsaw",
        ),
    )

    created_user = AuthService(db_session).register(request)

    assert created_user.email == "new.user@example.com"
    assert created_user.password_hash != plain_password
    assert verify_password(plain_password, created_user.password_hash)
    assert created_user.profile is not None
    assert created_user.profile.display_name == "New User"
    assert created_user.profile.height_cm == Decimal("168.50")

    user_id = created_user.id
    db_session.expunge_all()

    stored_user = UserRepository(db_session).get_by_email("new.user@example.com")

    assert stored_user is not None
    assert stored_user.id == user_id
    assert stored_user.profile is not None
    assert stored_user.profile.timezone == "Europe/Warsaw"


def test_register_allows_user_without_profile(
    db_session: Session,
) -> None:
    request = UserRegisterRequest(
        email="without-profile@example.com",
        password=SecretStr("safe-password-without-profile"),
    )

    created_user = AuthService(db_session).register(request)

    assert created_user.profile is None
    assert created_user.email == "without-profile@example.com"


def test_register_rejects_existing_email(
    db_session: Session,
) -> None:
    service = AuthService(db_session)

    first_request = UserRegisterRequest(
        email="duplicate-registration@example.com",
        password=SecretStr("first-secure-password"),
    )
    second_request = UserRegisterRequest(
        email="duplicate-registration@example.com",
        password=SecretStr("second-secure-password"),
    )

    service.register(first_request)

    with pytest.raises(EmailAlreadyRegisteredError):
        service.register(second_request)
