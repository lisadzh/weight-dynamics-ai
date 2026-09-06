from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.integration

API_PATH = "/api/v1/weight-measurements"
MEASUREMENT_ID = "11111111-1111-4111-8111-111111111111"


def authentication_headers(
    api_client: TestClient,
    email: str,
) -> dict[str, str]:
    """Register a user and return bearer authentication headers."""

    password = "secure-weight-crud-password"

    register_response = api_client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "password": password,
        },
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


def create_measurement(
    api_client: TestClient,
    headers: dict[str, str],
    measured_at: datetime,
    *,
    weight_kg: Decimal = Decimal("70.00"),
) -> dict[str, object]:
    """Create a valid weight measurement through the API."""

    response = api_client.post(
        API_PATH,
        headers=headers,
        json={
            "measured_at": measured_at.isoformat(),
            "weight_kg": str(weight_kg),
        },
    )
    assert response.status_code == 201

    return response.json()


@pytest.mark.parametrize(
    ("method", "payload"),
    [
        ("GET", None),
        ("PATCH", {"weight_kg": "72.00"}),
        ("DELETE", None),
    ],
)
def test_weight_crud_endpoints_require_authentication(
    api_client: TestClient,
    method: str,
    payload: dict[str, object] | None,
) -> None:
    response = api_client.request(
        method,
        f"{API_PATH}/{MEASUREMENT_ID}",
        json=payload,
    )

    assert response.status_code == 401


def test_get_endpoint_enforces_user_ownership(
    api_client: TestClient,
) -> None:
    owner_headers = authentication_headers(
        api_client,
        "weight-crud-get-owner@example.com",
    )
    other_headers = authentication_headers(
        api_client,
        "weight-crud-get-other@example.com",
    )

    measurement = create_measurement(
        api_client,
        owner_headers,
        datetime.now(UTC) - timedelta(hours=1),
    )
    measurement_path = f"{API_PATH}/{measurement['id']}"

    owner_response = api_client.get(
        measurement_path,
        headers=owner_headers,
    )
    other_response = api_client.get(
        measurement_path,
        headers=other_headers,
    )

    assert owner_response.status_code == 200
    assert owner_response.json()["id"] == measurement["id"]
    assert other_response.status_code == 404
    assert other_response.json() == {
        "detail": "Weight measurement not found.",
    }


def test_update_endpoint_changes_only_provided_fields(
    api_client: TestClient,
) -> None:
    headers = authentication_headers(
        api_client,
        "weight-crud-update@example.com",
    )

    measurement = create_measurement(
        api_client,
        headers,
        datetime.now(UTC) - timedelta(hours=1),
        weight_kg=Decimal("70.25"),
    )

    response = api_client.patch(
        f"{API_PATH}/{measurement['id']}",
        headers=headers,
        json={
            "weight_kg": "72.50",
            "note": "Updated through API",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == measurement["id"]
    assert Decimal(str(data["weight_kg"])) == Decimal("72.50")
    assert data["measured_at"] == measurement["measured_at"]
    assert data["note"] == "Updated through API"
    assert data["source"] == "manual"


def test_update_endpoint_rejects_duplicate_time(
    api_client: TestClient,
) -> None:
    headers = authentication_headers(
        api_client,
        "weight-crud-conflict@example.com",
    )
    current_time = datetime.now(UTC).replace(microsecond=0)

    original = create_measurement(
        api_client,
        headers,
        current_time - timedelta(days=1),
    )
    conflicting = create_measurement(
        api_client,
        headers,
        current_time,
    )

    response = api_client.patch(
        f"{API_PATH}/{original['id']}",
        headers=headers,
        json={
            "measured_at": conflicting["measured_at"],
        },
    )

    assert response.status_code == 409
    assert response.json() == {
        "detail": "A weight measurement already exists at this time.",
    }

    stored_response = api_client.get(
        f"{API_PATH}/{original['id']}",
        headers=headers,
    )

    assert stored_response.status_code == 200
    assert stored_response.json()["measured_at"] == original["measured_at"]


def test_delete_endpoint_enforces_ownership_and_removes_measurement(
    api_client: TestClient,
) -> None:
    owner_headers = authentication_headers(
        api_client,
        "weight-crud-delete-owner@example.com",
    )
    other_headers = authentication_headers(
        api_client,
        "weight-crud-delete-other@example.com",
    )

    measurement = create_measurement(
        api_client,
        owner_headers,
        datetime.now(UTC) - timedelta(hours=1),
    )
    measurement_path = f"{API_PATH}/{measurement['id']}"

    other_response = api_client.delete(
        measurement_path,
        headers=other_headers,
    )
    assert other_response.status_code == 404

    delete_response = api_client.delete(
        measurement_path,
        headers=owner_headers,
    )

    assert delete_response.status_code == 204
    assert delete_response.content == b""

    missing_response = api_client.get(
        measurement_path,
        headers=owner_headers,
    )
    assert missing_response.status_code == 404
