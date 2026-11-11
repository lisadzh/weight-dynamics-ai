from datetime import UTC, datetime, timedelta
from hashlib import sha256
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from weight_dynamics.db.models import ActivityImport, ActivityImportDay, User

pytestmark = pytest.mark.integration
IMPORTS = "/api/v1/activity-imports"
CSV_HEADER = (
    "date,lightly_active_minutes,moderately_active_minutes,very_active_minutes,"
    "sedentary_minutes,available_at,source_kind,source_name,availability_basis"
)
PASSWORD = "test-activity-import-password"


def sign_in(client: TestClient, email: str) -> dict[str, str]:
    registered = client.post("/api/v1/auth/register", json={"email": email, "password": PASSWORD})
    assert registered.status_code == 201
    logged_in = client.post("/api/v1/auth/login", data={"username": email, "password": PASSWORD})
    assert logged_in.status_code == 200
    return {"Authorization": f"Bearer {logged_in.json()['access_token']}"}


def csv_for(*days: int, light: str = "", available: str | None = None) -> bytes:
    rows = [
        f"2026-01-{day:02},{light},28,0,640,{available or f'2026-01-{day + 1:02}T00:00:00Z'},"
        "synthetic_demo,activity_test,synthetic"
        for day in days
    ]
    return ("\n".join([CSV_HEADER, *rows]) + "\n").encode()


def upload(client: TestClient, content: bytes, headers: dict[str, str] | None = None):
    return client.post(
        f"{IMPORTS}/csv",
        headers=headers,
        data={"timezone_name": "UTC"},
        files={"file": ("activity.csv", content, "text/csv")},
    )


def test_import_preserves_provenance_and_isolates_accounts(
    api_client: TestClient, integration_engine: Engine
) -> None:
    content = csv_for(5, 6)
    assert upload(api_client, content).status_code == 401
    first = sign_in(api_client, "activity-a@example.com")
    second = sign_in(api_client, "activity-b@example.com")

    before = datetime.now(UTC)
    response = upload(api_client, content, first)
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["source_sha256"] == sha256(content).hexdigest()
    assert body["source_rows"] == 2
    assert body["source_kind"] == "synthetic_demo"
    assert body["source_name"] == "activity_test"
    assert body["availability_basis"] == "synthetic"
    assert body["timezone_name"] == "UTC"
    assert before <= datetime.fromisoformat(body["received_at"]) <= datetime.now(UTC)
    batch_url = f"{IMPORTS}/{body['id']}"
    assert api_client.get(batch_url, headers=first).json() == body
    assert api_client.get(batch_url, headers=second).status_code == 404
    assert upload(api_client, content, second).status_code == 201

    with Session(integration_engine) as session:
        batch = session.get(ActivityImport, UUID(body["id"]))
        assert batch is not None
        owner = session.get(User, batch.user_id)
        assert owner is not None and owner.email == "activity-a@example.com"
        days = session.scalars(
            select(ActivityImportDay).where(ActivityImportDay.import_id == batch.id)
        ).all()
        assert len(days) == 2
        for day in days:
            assert day.user_id == owner.id
            assert day.lightly_active_minutes is None
            assert day.very_active_minutes == 0
            assert day.declared_available_at < batch.received_at


def test_overlap_and_invalid_input_leave_no_partial_batch(
    api_client: TestClient, integration_engine: Engine
) -> None:
    headers = sign_in(api_client, "activity-conflict@example.com")
    assert upload(api_client, csv_for(5), headers).status_code == 201
    assert upload(api_client, csv_for(6, 5), headers).status_code == 409
    assert upload(api_client, csv_for(7, light="not-a-number"), headers).status_code == 422
    owner_column = csv_for(7).replace(b"date,", b"user_id,", 1)
    assert upload(api_client, owner_column, headers).status_code == 422
    assert (
        upload(
            api_client,
            csv_for(8, available=(datetime.now(UTC) + timedelta(days=2)).isoformat()),
            headers,
        ).status_code
        == 422
    )
    assert upload(api_client, b"x" * (2 * 1024 * 1024 + 1), headers).status_code == 413

    with Session(integration_engine) as session:
        assert session.scalar(select(func.count()).select_from(ActivityImport)) == 1
        assert session.scalar(select(func.count()).select_from(ActivityImportDay)) == 1
    assert upload(api_client, csv_for(6, 8), headers).status_code == 201
