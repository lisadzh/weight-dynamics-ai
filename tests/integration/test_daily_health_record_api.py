from datetime import UTC, date, datetime, timedelta
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.integration

API_PATH = "/api/v1/daily-health-records"


def utc_today() -> date:
    """Return the current calendar date in UTC."""

    return datetime.now(UTC).date()


def set_service_time(
    monkeypatch: pytest.MonkeyPatch,
    value: datetime,
) -> None:
    """Set a deterministic current time for the daily record service."""

    monkeypatch.setattr(
        "weight_dynamics.services.daily_health_record.utc_now",
        lambda: value,
    )


def authentication_headers(
    api_client: TestClient,
    email: str,
    *,
    timezone_name: str | None = None,
) -> dict[str, str]:
    """Register a user and return bearer authentication headers."""

    password = "secure-daily-health-password"

    registration_payload: dict[str, object] = {
        "email": email,
        "password": password,
    }

    if timezone_name is not None:
        registration_payload["profile"] = {
            "timezone": timezone_name,
        }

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


def create_record(
    api_client: TestClient,
    headers: dict[str, str],
    record_date: date,
    **values: object,
) -> dict[str, object]:
    """Create a valid daily health record through the API."""

    payload: dict[str, object] = {
        "record_date": record_date.isoformat(),
        "steps": 5000,
    }
    payload.update(values)

    response = api_client.post(
        API_PATH,
        headers=headers,
        json=payload,
    )
    assert response.status_code == 201

    return response.json()


@pytest.mark.parametrize(
    ("method", "path", "payload"),
    [
        (
            "GET",
            API_PATH,
            None,
        ),
        (
            "GET",
            f"{API_PATH}/latest",
            None,
        ),
        (
            "POST",
            API_PATH,
            {
                "record_date": utc_today().isoformat(),
                "steps": 1000,
            },
        ),
    ],
)
def test_daily_health_endpoints_require_authentication(
    api_client: TestClient,
    method: str,
    path: str,
    payload: dict[str, object] | None,
) -> None:
    response = api_client.request(
        method,
        path,
        json=payload,
    )

    assert response.status_code == 401


def test_create_endpoint_creates_manual_record(
    api_client: TestClient,
) -> None:
    headers = authentication_headers(
        api_client,
        "daily-api-create@example.com",
    )

    response = api_client.post(
        API_PATH,
        headers=headers,
        json={
            "record_date": utc_today().isoformat(),
            "calories_kcal": 2150.50,
            "water_ml": 2300,
            "steps": 8500,
            "sleep_minutes": 480,
            "stress_level": 2,
            "note": "API daily record",
        },
    )

    assert response.status_code == 201

    data = response.json()

    UUID(data["id"])
    UUID(data["user_id"])
    assert data["record_date"] == utc_today().isoformat()
    assert data["water_ml"] == 2300
    assert data["steps"] == 8500
    assert data["sleep_minutes"] == 480
    assert data["stress_level"] == 2
    assert data["source"] == "manual"


def test_create_endpoint_rejects_duplicate_date(
    api_client: TestClient,
) -> None:
    headers = authentication_headers(
        api_client,
        "daily-api-duplicate@example.com",
    )
    record_date = utc_today()

    create_record(
        api_client,
        headers,
        record_date,
    )

    response = api_client.post(
        API_PATH,
        headers=headers,
        json={
            "record_date": record_date.isoformat(),
            "water_ml": 2000,
        },
    )

    assert response.status_code == 409
    assert response.json() == {
        "detail": "A daily health record already exists for this date.",
    }


def test_list_endpoint_filters_paginates_and_isolates_users(
    api_client: TestClient,
) -> None:
    owner_headers = authentication_headers(
        api_client,
        "daily-api-list-owner@example.com",
    )
    other_headers = authentication_headers(
        api_client,
        "daily-api-list-other@example.com",
    )
    today = utc_today()

    create_record(
        api_client,
        owner_headers,
        today - timedelta(days=2),
    )
    expected = create_record(
        api_client,
        owner_headers,
        today - timedelta(days=1),
    )
    create_record(
        api_client,
        owner_headers,
        today,
    )
    create_record(
        api_client,
        other_headers,
        today,
    )

    response = api_client.get(
        API_PATH,
        headers=owner_headers,
        params={
            "recorded_from": (today - timedelta(days=2)).isoformat(),
            "recorded_to": today.isoformat(),
            "limit": 1,
            "offset": 1,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 3
    assert data["limit"] == 1
    assert data["offset"] == 1
    assert len(data["items"]) == 1
    assert data["items"][0]["id"] == expected["id"]


def test_latest_endpoint_returns_404_or_latest_record(
    api_client: TestClient,
) -> None:
    headers = authentication_headers(
        api_client,
        "daily-api-latest@example.com",
    )
    today = utc_today()

    empty_response = api_client.get(
        f"{API_PATH}/latest",
        headers=headers,
    )

    assert empty_response.status_code == 404
    assert empty_response.json() == {
        "detail": "No daily health records found.",
    }

    create_record(
        api_client,
        headers,
        today - timedelta(days=1),
    )
    expected = create_record(
        api_client,
        headers,
        today,
    )

    response = api_client.get(
        f"{API_PATH}/latest",
        headers=headers,
    )

    assert response.status_code == 200
    assert response.json()["id"] == expected["id"]


def test_get_endpoint_enforces_user_ownership(
    api_client: TestClient,
) -> None:
    owner_headers = authentication_headers(
        api_client,
        "daily-api-get-owner@example.com",
    )
    other_headers = authentication_headers(
        api_client,
        "daily-api-get-other@example.com",
    )

    record = create_record(
        api_client,
        owner_headers,
        utc_today(),
    )
    record_path = f"{API_PATH}/{record['id']}"

    owner_response = api_client.get(
        record_path,
        headers=owner_headers,
    )
    other_response = api_client.get(
        record_path,
        headers=other_headers,
    )

    assert owner_response.status_code == 200
    assert owner_response.json()["id"] == record["id"]
    assert other_response.status_code == 404


def test_update_endpoint_changes_only_provided_fields(
    api_client: TestClient,
) -> None:
    headers = authentication_headers(
        api_client,
        "daily-api-update@example.com",
    )

    record = create_record(
        api_client,
        headers,
        utc_today(),
    )

    response = api_client.patch(
        f"{API_PATH}/{record['id']}",
        headers=headers,
        json={
            "water_ml": 2500,
            "note": "Updated through API",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == record["id"]
    assert data["steps"] == 5000
    assert data["water_ml"] == 2500
    assert data["note"] == "Updated through API"


def test_update_endpoint_rejects_duplicate_date(
    api_client: TestClient,
) -> None:
    headers = authentication_headers(
        api_client,
        "daily-api-update-conflict@example.com",
    )
    today = utc_today()
    original_date = today - timedelta(days=1)

    original = create_record(
        api_client,
        headers,
        original_date,
    )
    create_record(
        api_client,
        headers,
        today,
    )

    response = api_client.patch(
        f"{API_PATH}/{original['id']}",
        headers=headers,
        json={
            "record_date": today.isoformat(),
        },
    )

    assert response.status_code == 409

    stored_response = api_client.get(
        f"{API_PATH}/{original['id']}",
        headers=headers,
    )
    assert stored_response.status_code == 200
    assert stored_response.json()["record_date"] == original_date.isoformat()


def test_update_endpoint_rejects_removing_last_observation(
    api_client: TestClient,
) -> None:
    headers = authentication_headers(
        api_client,
        "daily-api-observation@example.com",
    )

    record = create_record(
        api_client,
        headers,
        utc_today(),
    )

    response = api_client.patch(
        f"{API_PATH}/{record['id']}",
        headers=headers,
        json={
            "steps": None,
        },
    )

    assert response.status_code == 422
    assert response.json() == {
        "detail": "At least one health observation is required.",
    }

    stored_response = api_client.get(
        f"{API_PATH}/{record['id']}",
        headers=headers,
    )
    assert stored_response.json()["steps"] == 5000


def test_delete_endpoint_enforces_ownership_and_removes_record(
    api_client: TestClient,
) -> None:
    owner_headers = authentication_headers(
        api_client,
        "daily-api-delete-owner@example.com",
    )
    other_headers = authentication_headers(
        api_client,
        "daily-api-delete-other@example.com",
    )

    record = create_record(
        api_client,
        owner_headers,
        utc_today(),
    )
    record_path = f"{API_PATH}/{record['id']}"

    forbidden_response = api_client.delete(
        record_path,
        headers=other_headers,
    )
    assert forbidden_response.status_code == 404

    delete_response = api_client.delete(
        record_path,
        headers=owner_headers,
    )

    assert delete_response.status_code == 204
    assert delete_response.content == b""

    missing_response = api_client.get(
        record_path,
        headers=owner_headers,
    )
    assert missing_response.status_code == 404


def test_list_endpoint_rejects_reversed_date_range(
    api_client: TestClient,
) -> None:
    headers = authentication_headers(
        api_client,
        "daily-api-range@example.com",
    )
    today = utc_today()

    response = api_client.get(
        API_PATH,
        headers=headers,
        params={
            "recorded_from": today.isoformat(),
            "recorded_to": (today - timedelta(days=1)).isoformat(),
        },
    )

    assert response.status_code == 422
    assert response.json() == {
        "detail": "recorded_from must not be after recorded_to.",
    }


def test_create_endpoint_uses_profile_timezone(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    set_service_time(
        monkeypatch,
        datetime(
            2026,
            9,
            10,
            12,
            30,
            tzinfo=UTC,
        ),
    )
    headers = authentication_headers(
        api_client,
        "daily-api-timezone-valid@example.com",
        timezone_name="Pacific/Kiritimati",
    )

    response = api_client.post(
        API_PATH,
        headers=headers,
        json={
            "record_date": "2026-09-11",
            "steps": 5000,
        },
    )

    assert response.status_code == 201
    assert response.json()["record_date"] == "2026-09-11"


def test_create_endpoint_rejects_future_date_in_profile_timezone(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    set_service_time(
        monkeypatch,
        datetime(
            2026,
            9,
            10,
            12,
            30,
            tzinfo=UTC,
        ),
    )
    headers = authentication_headers(
        api_client,
        "daily-api-timezone-future@example.com",
        timezone_name="America/Los_Angeles",
    )

    response = api_client.post(
        API_PATH,
        headers=headers,
        json={
            "record_date": "2026-09-11",
            "steps": 5000,
        },
    )

    assert response.status_code == 422
    assert response.json() == {
        "detail": ("Record date cannot be in the future for the user's timezone."),
    }


def test_update_endpoint_rejects_future_date_in_profile_timezone(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    set_service_time(
        monkeypatch,
        datetime(
            2026,
            9,
            10,
            12,
            30,
            tzinfo=UTC,
        ),
    )
    headers = authentication_headers(
        api_client,
        "daily-api-update-timezone@example.com",
        timezone_name="America/Los_Angeles",
    )
    record = create_record(
        api_client,
        headers,
        date(2026, 9, 10),
    )

    response = api_client.patch(
        f"{API_PATH}/{record['id']}",
        headers=headers,
        json={
            "record_date": "2026-09-11",
        },
    )

    assert response.status_code == 422

    stored_response = api_client.get(
        f"{API_PATH}/{record['id']}",
        headers=headers,
    )
    assert stored_response.status_code == 200
    assert stored_response.json()["record_date"] == "2026-09-10"


def test_update_endpoint_rejects_null_record_date(
    api_client: TestClient,
) -> None:
    headers = authentication_headers(
        api_client,
        "daily-api-null-date@example.com",
    )
    record = create_record(
        api_client,
        headers,
        utc_today(),
    )

    response = api_client.patch(
        f"{API_PATH}/{record['id']}",
        headers=headers,
        json={
            "record_date": None,
        },
    )

    assert response.status_code == 422

    stored_response = api_client.get(
        f"{API_PATH}/{record['id']}",
        headers=headers,
    )
    assert stored_response.status_code == 200
    assert stored_response.json()["record_date"] == record["record_date"]
