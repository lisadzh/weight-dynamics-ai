from datetime import date, timedelta
from decimal import Decimal

import pytest
from pydantic import ValidationError

from weight_dynamics.schemas import UserProfileUpdate


def test_update_accepts_partial_profile_fields() -> None:
    request = UserProfileUpdate(
        display_name="  Lisa  ",
        height_cm=Decimal("168.50"),
        timezone="Europe/Warsaw",
    )

    assert request.display_name == "Lisa"
    assert request.height_cm == Decimal("168.50")
    assert request.timezone == "Europe/Warsaw"
    assert request.model_fields_set == {
        "display_name",
        "height_cm",
        "timezone",
    }


def test_update_accepts_explicit_null_for_optional_fields() -> None:
    request = UserProfileUpdate(
        display_name=None,
        birth_date=None,
        biological_sex=None,
        height_cm=None,
    )

    assert request.display_name is None
    assert request.birth_date is None
    assert request.biological_sex is None
    assert request.height_cm is None
    assert "timezone" not in request.model_fields_set


def test_update_rejects_empty_request() -> None:
    with pytest.raises(ValidationError):
        UserProfileUpdate()


def test_update_rejects_future_birth_date() -> None:
    with pytest.raises(ValidationError):
        UserProfileUpdate(
            birth_date=date.today() + timedelta(days=1),
        )


def test_update_rejects_unknown_timezone() -> None:
    with pytest.raises(ValidationError):
        UserProfileUpdate(
            timezone="Europe/UnknownCity",
        )


def test_update_rejects_null_timezone() -> None:
    with pytest.raises(ValidationError):
        UserProfileUpdate.model_validate(
            {
                "timezone": None,
            }
        )


@pytest.mark.parametrize(
    "height_cm",
    [
        Decimal("79.99"),
        Decimal("250.01"),
    ],
)
def test_update_rejects_invalid_height(
    height_cm: Decimal,
) -> None:
    with pytest.raises(ValidationError):
        UserProfileUpdate(
            height_cm=height_cm,
        )


def test_update_rejects_server_controlled_fields() -> None:
    with pytest.raises(ValidationError):
        UserProfileUpdate.model_validate(
            {
                "display_name": "Lisa",
                "user_id": "11111111-1111-4111-8111-111111111111",
            }
        )
