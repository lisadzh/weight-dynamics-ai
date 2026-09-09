from datetime import date, timedelta
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.integration

PROFILE_PATH = "/api/v1/users/me/profile"
CURRENT_USER_PATH = "/api/v1/users/me"


def authentication_headers(
    api_client: TestClient,
    email: str,
    *,
    profile: dict[str, object] | None = None,
) -> dict[str, str]:
    """Register a user and return bearer authentication headers."""

    password = "secure-profile-api-password"
    registration_payload: dict[str, object] = {
        "email": email,
        "password": password,
    }

    if profile is not None:
        registration_payload["profile"] = profile

    register_response = api_client.post(
        "/api/v1/auth/register",
        json=registration_payload,
    )
    assert register_response.status_code == 201

    login_response = api_client.post(
        "/api/v1/auth/login",
        data={
            "username": email,
            "password": password,
        },
    )
    assert login_response.status_code == 200

    access_token = login_response.json()["access_token"]
    assert isinstance(access_token, str)

    return {
        "Authorization": f"Bearer {access_token}",
    }


def test_profile_update_requires_authentication(
    api_client: TestClient,
) -> None:
    response = api_client.patch(
        PROFILE_PATH,
        json={
            "display_name": "Unauthorized User",
        },
    )

    assert response.status_code == 401


def test_profile_update_creates_missing_profile(
    api_client: TestClient,
) -> None:
    headers = authentication_headers(
        api_client,
        "profile-api-create@example.com",
    )

    response = api_client.patch(
        PROFILE_PATH,
        headers=headers,
        json={
            "display_name": "  Lisa  ",
            "height_cm": "168.50",
            "timezone": "Europe/Warsaw",
        },
    )

    assert response.status_code == 200

    profile = response.json()

    assert profile["display_name"] == "Lisa"
    assert Decimal(str(profile["height_cm"])) == Decimal("168.50")
    assert profile["timezone"] == "Europe/Warsaw"

    current_user_response = api_client.get(
        CURRENT_USER_PATH,
        headers=headers,
    )

    assert current_user_response.status_code == 200
    assert current_user_response.json()["profile"] == profile


def test_profile_update_preserves_omitted_fields(
    api_client: TestClient,
) -> None:
    headers = authentication_headers(
        api_client,
        "profile-api-partial@example.com",
        profile={
            "display_name": "Original Name",
            "birth_date": "1995-04-12",
            "biological_sex": "female",
            "height_cm": "168.50",
            "timezone": "Europe/Warsaw",
        },
    )

    response = api_client.patch(
        PROFILE_PATH,
        headers=headers,
        json={
            "display_name": "Updated Name",
        },
    )

    assert response.status_code == 200

    profile = response.json()

    assert profile["display_name"] == "Updated Name"
    assert profile["birth_date"] == "1995-04-12"
    assert profile["biological_sex"] == "female"
    assert Decimal(str(profile["height_cm"])) == Decimal("168.50")
    assert profile["timezone"] == "Europe/Warsaw"


def test_profile_update_clears_optional_fields(
    api_client: TestClient,
) -> None:
    headers = authentication_headers(
        api_client,
        "profile-api-clear@example.com",
        profile={
            "display_name": "Lisa",
            "birth_date": "1995-04-12",
            "biological_sex": "female",
            "height_cm": "168.50",
            "timezone": "Europe/Warsaw",
        },
    )

    response = api_client.patch(
        PROFILE_PATH,
        headers=headers,
        json={
            "display_name": None,
            "birth_date": None,
            "biological_sex": None,
            "height_cm": None,
        },
    )

    assert response.status_code == 200

    profile = response.json()

    assert profile["display_name"] is None
    assert profile["birth_date"] is None
    assert profile["biological_sex"] is None
    assert profile["height_cm"] is None
    assert profile["timezone"] == "Europe/Warsaw"


def test_profile_update_isolates_authenticated_users(
    api_client: TestClient,
) -> None:
    selected_headers = authentication_headers(
        api_client,
        "profile-api-selected@example.com",
    )
    other_headers = authentication_headers(
        api_client,
        "profile-api-other@example.com",
    )

    response = api_client.patch(
        PROFILE_PATH,
        headers=selected_headers,
        json={
            "display_name": "Selected User",
        },
    )

    assert response.status_code == 200

    selected_response = api_client.get(
        CURRENT_USER_PATH,
        headers=selected_headers,
    )
    other_response = api_client.get(
        CURRENT_USER_PATH,
        headers=other_headers,
    )

    assert selected_response.json()["profile"]["display_name"] == "Selected User"
    assert other_response.json()["profile"] is None


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {
            "timezone": None,
        },
        {
            "timezone": "Europe/UnknownCity",
        },
        {
            "birth_date": (date.today() + timedelta(days=1)).isoformat(),
        },
        {
            "display_name": "Invalid Update",
            "user_id": "11111111-1111-4111-8111-111111111111",
        },
    ],
)
def test_profile_update_rejects_invalid_request_without_changes(
    api_client: TestClient,
    payload: dict[str, object],
) -> None:
    headers = authentication_headers(
        api_client,
        "profile-api-invalid@example.com",
        profile={
            "display_name": "Original Profile",
            "timezone": "UTC",
        },
    )

    response = api_client.patch(
        PROFILE_PATH,
        headers=headers,
        json=payload,
    )

    assert response.status_code == 422

    current_user_response = api_client.get(
        CURRENT_USER_PATH,
        headers=headers,
    )

    assert current_user_response.status_code == 200
    assert current_user_response.json()["profile"]["display_name"] == "Original Profile"
    assert current_user_response.json()["profile"]["timezone"] == "UTC"
