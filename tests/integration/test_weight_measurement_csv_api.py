from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from weight_dynamics.services.weight_measurement_csv import (
    MAX_CSV_FILE_SIZE_BYTES,
)

pytestmark = pytest.mark.integration

IMPORT_PATH = "/api/v1/weight-measurements/import/csv"
MEASUREMENTS_PATH = "/api/v1/weight-measurements"
PASSWORD = "secure-csv-api-password"


def authentication_headers(
    api_client: TestClient,
    *,
    email: str,
) -> dict[str, str]:
    """Register a user and return bearer authentication headers."""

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


def upload_csv(
    api_client: TestClient,
    *,
    content: bytes,
    headers: dict[str, str] | None = None,
):
    """Upload CSV content through the measurement import endpoint."""

    return api_client.post(
        IMPORT_PATH,
        headers=headers,
        files={
            "file": (
                "measurements.csv",
                content,
                "text/csv",
            ),
        },
    )


def test_csv_import_requires_authentication(
    api_client: TestClient,
) -> None:
    response = upload_csv(
        api_client,
        content=(b"measured_at,weight_kg\n2026-08-01T07:00:00Z,74.30\n"),
    )

    assert response.status_code == 401
    assert response.json() == {
        "detail": "Not authenticated",
    }


def test_csv_import_creates_measurements_and_isolates_users(
    api_client: TestClient,
) -> None:
    headers = authentication_headers(
        api_client,
        email="csv.api@example.com",
    )
    other_headers = authentication_headers(
        api_client,
        email="csv.api.other@example.com",
    )

    response = upload_csv(
        api_client,
        headers=headers,
        content=(
            b"measured_at,weight_kg,note\n"
            b"2026-08-01T07:00:00+02:00,74.30,Morning\n"
            b"2026-08-02T07:00:00Z,74.00,\n"
        ),
    )

    assert response.status_code == 201
    assert response.json() == {
        "imported_count": 2,
    }

    history_response = api_client.get(
        MEASUREMENTS_PATH,
        headers=headers,
    )
    other_history_response = api_client.get(
        MEASUREMENTS_PATH,
        headers=other_headers,
    )

    assert history_response.status_code == 200
    history = history_response.json()

    assert history["total"] == 2
    assert [Decimal(str(item["weight_kg"])) for item in history["items"]] == [
        Decimal("74.00"),
        Decimal("74.30"),
    ]
    assert all(item["source"] == "csv" for item in history["items"])
    assert history["items"][1]["note"] == "Morning"

    assert other_history_response.status_code == 200
    assert other_history_response.json()["total"] == 0


def test_csv_import_rejects_invalid_row_atomically(
    api_client: TestClient,
) -> None:
    headers = authentication_headers(
        api_client,
        email="csv.api.invalid@example.com",
    )

    response = upload_csv(
        api_client,
        headers=headers,
        content=(
            b"measured_at,weight_kg\n2026-08-01T07:00:00Z,74.30\n2026-08-02T07:00:00Z,10.00\n"
        ),
    )

    assert response.status_code == 422
    assert response.json() == {
        "detail": "CSV row 3: Measurement data is invalid.",
    }

    history_response = api_client.get(
        MEASUREMENTS_PATH,
        headers=headers,
    )

    assert history_response.status_code == 200
    assert history_response.json()["total"] == 0


def test_csv_import_rejects_oversized_file(
    api_client: TestClient,
) -> None:
    headers = authentication_headers(
        api_client,
        email="csv.api.size@example.com",
    )

    response = upload_csv(
        api_client,
        headers=headers,
        content=b"x" * (MAX_CSV_FILE_SIZE_BYTES + 1),
    )

    assert response.status_code == 413
    assert response.json() == {
        "detail": (f"CSV file cannot exceed {MAX_CSV_FILE_SIZE_BYTES} bytes."),
    }


def test_csv_import_rolls_back_database_conflict(
    api_client: TestClient,
) -> None:
    headers = authentication_headers(
        api_client,
        email="csv.api.conflict@example.com",
    )

    existing_response = api_client.post(
        MEASUREMENTS_PATH,
        headers=headers,
        json={
            "measured_at": "2026-08-01T07:00:00Z",
            "weight_kg": "74.30",
        },
    )
    assert existing_response.status_code == 201
    existing_id = existing_response.json()["id"]

    response = upload_csv(
        api_client,
        headers=headers,
        content=(
            b"measured_at,weight_kg\n2026-08-02T07:00:00Z,74.00\n2026-08-01T07:00:00Z,73.90\n"
        ),
    )

    assert response.status_code == 409
    assert response.json() == {
        "detail": ("A weight measurement already exists at this time."),
    }

    history_response = api_client.get(
        MEASUREMENTS_PATH,
        headers=headers,
    )
    history = history_response.json()

    assert history["total"] == 1
    assert history["items"][0]["id"] == existing_id


def test_csv_import_rejects_duplicate_time_inside_file(
    api_client: TestClient,
) -> None:
    headers = authentication_headers(
        api_client,
        email="csv.api.internal.conflict@example.com",
    )

    response = upload_csv(
        api_client,
        headers=headers,
        content=(
            b"measured_at,weight_kg\n2026-08-01T07:00:00+02:00,74.30\n2026-08-01T05:00:00Z,74.00\n"
        ),
    )

    assert response.status_code == 409

    history_response = api_client.get(
        MEASUREMENTS_PATH,
        headers=headers,
    )

    assert history_response.status_code == 200
    assert history_response.json()["total"] == 0
