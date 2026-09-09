import csv
from datetime import UTC, datetime, timedelta
from io import StringIO

import pytest
from fastapi.testclient import TestClient

import weight_dynamics.services.weight_measurement_csv as csv_service_module

pytestmark = pytest.mark.integration

API_PATH = "/api/v1/weight-measurements"
EXPORT_PATH = f"{API_PATH}/export/csv"
BASE_TIME = datetime(2026, 8, 1, 8, 0, tzinfo=UTC)
PASSWORD = "secure-export-api-password"


def authentication_headers(
    api_client: TestClient,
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

    access_token = login_response.json()["access_token"]

    return {
        "Authorization": f"Bearer {access_token}",
    }


def create_measurement(
    api_client: TestClient,
    headers: dict[str, str],
    measured_at: datetime,
    *,
    weight_kg: str = "70.00",
    note: str | None = None,
) -> None:
    """Create a measurement through the authenticated API."""

    payload = {
        "measured_at": measured_at.isoformat(),
        "weight_kg": weight_kg,
    }

    if note is not None:
        payload["note"] = note

    response = api_client.post(
        API_PATH,
        headers=headers,
        json=payload,
    )
    assert response.status_code == 201


def parse_csv_rows(content: bytes) -> list[dict[str, str]]:
    """Decode the UTF-8 BOM CSV response into rows."""

    text = content.decode("utf-8-sig")

    return list(csv.DictReader(StringIO(text)))


def test_csv_export_requires_authentication(
    api_client: TestClient,
) -> None:
    response = api_client.get(EXPORT_PATH)

    assert response.status_code == 401


def test_csv_export_returns_downloadable_empty_file(
    api_client: TestClient,
) -> None:
    headers = authentication_headers(
        api_client,
        "export-empty@example.com",
    )

    response = api_client.get(
        EXPORT_PATH,
        headers=headers,
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    assert response.headers["content-disposition"] == (
        'attachment; filename="weight-measurements.csv"'
    )
    assert response.headers["cache-control"] == "no-store"
    assert response.content.startswith(b"\xef\xbb\xbf")
    assert response.content.decode("utf-8-sig") == ("measured_at,weight_kg,source,note\n")


def test_csv_export_filters_orders_and_isolates_users(
    api_client: TestClient,
) -> None:
    owner_headers = authentication_headers(
        api_client,
        "export-owner@example.com",
    )
    other_headers = authentication_headers(
        api_client,
        "export-other@example.com",
    )

    create_measurement(
        api_client,
        owner_headers,
        BASE_TIME,
        weight_kg="74.50",
        note="Excluded",
    )
    create_measurement(
        api_client,
        owner_headers,
        BASE_TIME + timedelta(days=1),
        weight_kg="74.00",
        note="First row",
    )
    create_measurement(
        api_client,
        owner_headers,
        BASE_TIME + timedelta(days=2),
        weight_kg="73.75",
        note="Second row",
    )
    create_measurement(
        api_client,
        other_headers,
        BASE_TIME + timedelta(days=1),
        weight_kg="91.00",
        note="Other user",
    )

    response = api_client.get(
        EXPORT_PATH,
        headers=owner_headers,
        params={
            "measured_from": (BASE_TIME + timedelta(days=1)).isoformat(),
            "measured_to": (BASE_TIME + timedelta(days=2)).isoformat(),
        },
    )

    assert response.status_code == 200
    assert parse_csv_rows(response.content) == [
        {
            "measured_at": "2026-08-02T08:00:00Z",
            "weight_kg": "74.00",
            "source": "manual",
            "note": "First row",
        },
        {
            "measured_at": "2026-08-03T08:00:00Z",
            "weight_kg": "73.75",
            "source": "manual",
            "note": "Second row",
        },
    ]


def test_csv_export_escapes_spreadsheet_formula(
    api_client: TestClient,
) -> None:
    headers = authentication_headers(
        api_client,
        "export-formula@example.com",
    )

    create_measurement(
        api_client,
        headers,
        BASE_TIME,
        note="=SUM(A1:A2)",
    )

    response = api_client.get(
        EXPORT_PATH,
        headers=headers,
    )

    assert response.status_code == 200
    assert parse_csv_rows(response.content)[0]["note"] == ("'=SUM(A1:A2)")


def test_csv_export_rejects_reversed_date_range(
    api_client: TestClient,
) -> None:
    headers = authentication_headers(
        api_client,
        "export-range@example.com",
    )

    response = api_client.get(
        EXPORT_PATH,
        headers=headers,
        params={
            "measured_from": (BASE_TIME + timedelta(days=1)).isoformat(),
            "measured_to": BASE_TIME.isoformat(),
        },
    )

    assert response.status_code == 422
    assert response.json() == {
        "detail": "measured_from must not be after measured_to.",
    }


def test_csv_export_rejects_too_many_rows(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    headers = authentication_headers(
        api_client,
        "export-limit@example.com",
    )

    create_measurement(
        api_client,
        headers,
        BASE_TIME,
    )
    create_measurement(
        api_client,
        headers,
        BASE_TIME + timedelta(days=1),
    )

    monkeypatch.setattr(
        csv_service_module,
        "MAX_CSV_EXPORT_ROWS",
        1,
    )

    response = api_client.get(
        EXPORT_PATH,
        headers=headers,
    )

    assert response.status_code == 422
    assert response.json() == {
        "detail": ("Too many measurements to export. Narrow the date range."),
    }
