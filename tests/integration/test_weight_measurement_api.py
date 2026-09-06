from datetime import UTC, datetime
from decimal import Decimal
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.integration

PASSWORD = "secure-weight-api-password"


def authenticated_headers(
    api_client: TestClient,
    *,
    email: str,
) -> dict[str, str]:
    """Register a user and return an authorization header."""

    register_response = api_client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "password": PASSWORD,
        },
    )

    assert register_response.status_code == 201

    login_response = api_client.post(
        "/api/v1/auth/login",
        data={
            "username": email,
            "password": PASSWORD,
        },
    )

    assert login_response.status_code == 200

    return {
        "Authorization": (f"Bearer {login_response.json()['access_token']}"),
    }


def create_measurement(
    api_client: TestClient,
    *,
    headers: dict[str, str],
    measured_at: str,
    weight_kg: str,
) -> dict[str, object]:
    """Create a measurement and return its response body."""

    response = api_client.post(
        "/api/v1/weight-measurements",
        headers=headers,
        json={
            "measured_at": measured_at,
            "weight_kg": weight_kg,
        },
    )

    assert response.status_code == 201

    return response.json()


def test_measurement_history_requires_authentication(
    api_client: TestClient,
) -> None:
    response = api_client.get(
        "/api/v1/weight-measurements",
    )

    assert response.status_code == 401
    assert response.json() == {
        "detail": "Not authenticated",
    }


def test_create_measurement_returns_normalized_record(
    api_client: TestClient,
) -> None:
    headers = authenticated_headers(
        api_client,
        email="weight.create@example.com",
    )

    response = api_client.post(
        "/api/v1/weight-measurements",
        headers=headers,
        json={
            "measured_at": "2026-09-01T08:00:00+02:00",
            "weight_kg": "74.35",
            "note": "  Morning measurement  ",
        },
    )

    assert response.status_code == 201

    response_data = response.json()

    UUID(response_data["id"])
    assert Decimal(str(response_data["weight_kg"])) == Decimal("74.35")
    assert response_data["source"] == "manual"
    assert response_data["note"] == "Morning measurement"

    measured_at = datetime.fromisoformat(
        response_data["measured_at"].replace("Z", "+00:00"),
    )
    assert measured_at == datetime(
        2026,
        9,
        1,
        6,
        0,
        tzinfo=UTC,
    )

    assert "user_id" not in response_data


def test_create_rejects_duplicate_measurement_time(
    api_client: TestClient,
) -> None:
    headers = authenticated_headers(
        api_client,
        email="weight.duplicate@example.com",
    )
    payload = {
        "measured_at": "2026-09-01T07:00:00Z",
        "weight_kg": "74.35",
    }

    first_response = api_client.post(
        "/api/v1/weight-measurements",
        headers=headers,
        json=payload,
    )
    second_response = api_client.post(
        "/api/v1/weight-measurements",
        headers=headers,
        json=payload,
    )

    assert first_response.status_code == 201
    assert second_response.status_code == 409
    assert second_response.json() == {
        "detail": ("A weight measurement already exists at this time."),
    }


def test_list_filters_paginates_and_isolates_users(
    api_client: TestClient,
) -> None:
    user_headers = authenticated_headers(
        api_client,
        email="weight.list@example.com",
    )
    other_headers = authenticated_headers(
        api_client,
        email="weight.list.other@example.com",
    )

    create_measurement(
        api_client,
        headers=user_headers,
        measured_at="2026-09-01T07:00:00Z",
        weight_kg="74.30",
    )
    create_measurement(
        api_client,
        headers=user_headers,
        measured_at="2026-09-02T07:00:00Z",
        weight_kg="74.00",
    )
    create_measurement(
        api_client,
        headers=user_headers,
        measured_at="2026-09-03T07:00:00Z",
        weight_kg="73.80",
    )
    create_measurement(
        api_client,
        headers=other_headers,
        measured_at="2026-09-03T07:00:00Z",
        weight_kg="90.00",
    )

    response = api_client.get(
        "/api/v1/weight-measurements",
        headers=user_headers,
        params={
            "measured_from": "2026-09-02T07:00:00Z",
            "measured_to": "2026-09-03T07:00:00Z",
            "limit": 1,
            "offset": 0,
        },
    )

    assert response.status_code == 200

    response_data = response.json()

    assert response_data["total"] == 2
    assert response_data["limit"] == 1
    assert response_data["offset"] == 0
    assert len(response_data["items"]) == 1
    assert Decimal(str(response_data["items"][0]["weight_kg"])) == Decimal("73.80")


def test_latest_returns_404_then_most_recent_record(
    api_client: TestClient,
) -> None:
    headers = authenticated_headers(
        api_client,
        email="weight.latest@example.com",
    )

    empty_response = api_client.get(
        "/api/v1/weight-measurements/latest",
        headers=headers,
    )

    assert empty_response.status_code == 404
    assert empty_response.json() == {
        "detail": "No weight measurements found.",
    }

    create_measurement(
        api_client,
        headers=headers,
        measured_at="2026-09-01T07:00:00Z",
        weight_kg="74.30",
    )
    expected_latest = create_measurement(
        api_client,
        headers=headers,
        measured_at="2026-09-02T07:00:00Z",
        weight_kg="74.00",
    )

    latest_response = api_client.get(
        "/api/v1/weight-measurements/latest",
        headers=headers,
    )

    assert latest_response.status_code == 200
    assert latest_response.json()["id"] == expected_latest["id"]


def test_list_rejects_reversed_date_range(
    api_client: TestClient,
) -> None:
    headers = authenticated_headers(
        api_client,
        email="weight.range@example.com",
    )

    response = api_client.get(
        "/api/v1/weight-measurements",
        headers=headers,
        params={
            "measured_from": "2026-09-03T07:00:00Z",
            "measured_to": "2026-09-01T07:00:00Z",
        },
    )

    assert response.status_code == 422
    assert response.json() == {
        "detail": ("measured_from must not be after measured_to."),
    }
