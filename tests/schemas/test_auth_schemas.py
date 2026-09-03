from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from uuid import uuid4

import pytest
from pydantic import ValidationError

from weight_dynamics.schemas import (
    TokenResponse,
    UserProfileCreate,
    UserRegisterRequest,
    UserResponse,
)


def test_registration_normalizes_email_and_hides_password() -> None:
    password = "Secure-Password-42"
    request = UserRegisterRequest(
        email="  LISA@EXAMPLE.COM  ",
        password=password,
    )

    assert str(request.email) == "lisa@example.com"
    assert request.password.get_secret_value() == password
    assert password not in repr(request)


def test_registration_rejects_invalid_email() -> None:
    with pytest.raises(ValidationError):
        UserRegisterRequest(
            email="not-an-email",
            password="Secure-Password-42",
        )


def test_registration_rejects_short_password() -> None:
    with pytest.raises(ValidationError):
        UserRegisterRequest(
            email="lisa@example.com",
            password="short",
        )


def test_profile_rejects_invalid_values() -> None:
    with pytest.raises(ValidationError):
        UserProfileCreate(
            height_cm=Decimal("79.99"),
        )

    with pytest.raises(ValidationError):
        UserProfileCreate(
            timezone="Invalid/Timezone",
        )

    with pytest.raises(ValidationError):
        UserProfileCreate(
            birth_date=date.today() + timedelta(days=1),
        )


def test_user_response_never_contains_password_hash() -> None:
    now = datetime.now(UTC)
    profile = SimpleNamespace(
        display_name="Lisa",
        birth_date=date(2000, 1, 1),
        biological_sex="female",
        height_cm=Decimal("165.50"),
        timezone="Europe/Kyiv",
    )
    user = SimpleNamespace(
        id=uuid4(),
        email="lisa@example.com",
        password_hash="must-never-be-returned",
        is_active=True,
        created_at=now,
        updated_at=now,
        profile=profile,
    )

    response = UserResponse.model_validate(user)
    response_data = response.model_dump(mode="json")

    assert response_data["email"] == "lisa@example.com"
    assert response_data["profile"]["height_cm"] == "165.50"
    assert "password" not in response_data
    assert "password_hash" not in response_data


def test_token_response_uses_bearer_scheme() -> None:
    response = TokenResponse(
        access_token="signed-jwt",
        expires_in=1800,
    )

    assert response.token_type == "bearer"
    assert response.expires_in == 1800
