from datetime import UTC, date, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from weight_dynamics.api.routers import activity_imports
from weight_dynamics.db.models import ActivityImport, ActivityImportDay, User
from weight_dynamics.repositories.activity_import import ActivityImportRepository

pytestmark = pytest.mark.integration
CUTOFF = datetime(2026, 2, 10, 12, tzinfo=UTC)
PATH = "/api/v1/activity-imports/features/preview"


def login(api, email):
    password = "activity-preview-test-password"
    assert (
        api.post("/api/v1/auth/register", json={"email": email, "password": password}).status_code
        == 201
    )
    response = api.post("/api/v1/auth/login", data={"username": email, "password": password})
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def test_csv_database_and_preview_keep_values_and_owner(
    api_client: TestClient, integration_engine: Engine, monkeypatch
):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return CUTOFF.astimezone(tz or UTC)

    monkeypatch.setattr(activity_imports, "datetime", Clock)
    first = login(api_client, "preview-a@example.com")
    other = login(api_client, "preview-b@example.com")
    header = (
        "date,lightly_active_minutes,moderately_active_minutes,very_active_minutes,"
        "sedentary_minutes,available_at,source_kind,source_name,availability_basis"
    )
    rows = [
        f"2026-02-{day:02},{'' if day == 5 else day},0,2,700,"
        f"2026-02-{day + 1:02}T00:00:00Z,synthetic_demo,preview_fixture,synthetic"
        for day in range(2, 10)
    ]
    response = api_client.post(
        "/api/v1/activity-imports/csv",
        headers=first,
        data={"timezone_name": "UTC"},
        files={"file": ("activity.csv", ("\n".join([header, *rows]) + "\n").encode(), "text/csv")},
    )
    assert response.status_code == 201, response.text
    batch_id = response.json()["id"]
    params = dict(source_name="preview_fixture", timezone_name="UTC")
    assert api_client.get(PATH, params=params).status_code == 401
    for lag in (1, 2):
        response = api_client.get(
            PATH, params={**params, "source_kind": "synthetic_demo", "lag_days": lag}, headers=first
        )
        assert response.status_code == 200, response.text
        body = response.json()
        features = body["features"]
        assert features["activity_lightly_active_minutes_observed_days_7"] == 6
        assert features["activity_moderately_active_minutes_mean_7"] == 0
        assert features["activity_moderately_active_minutes_observed_days_7"] == 7
        expected_days = [
            day for day in range(3 if lag == 1 else 2, 10 if lag == 1 else 9) if day != 5
        ]
        assert features["activity_lightly_active_minutes_mean_7"] == sum(expected_days) / 6
        assert body["used_import_ids"] == [batch_id]
        assert body["observed_calendar_days"] == 7
        assert body["has_complete_means"] is True
    # Default wearable selection cannot reuse a synthetic file.
    assert api_client.get(PATH, params=params, headers=first).json()["observed_calendar_days"] == 0
    params["source_kind"] = "synthetic_demo"
    assert api_client.get(PATH, params=params, headers=other).json()["used_import_ids"] == []
    with Session(integration_engine) as db:
        assert db.scalar(select(func.count()).select_from(ActivityImport)) == 1
        assert db.scalar(select(func.count()).select_from(ActivityImportDay)) == 8


def test_repository_filters_source_timezone_owner_and_receipt(db_session: Session):
    first = User(email="repo-preview-a@example.com", password_hash="test")
    other = User(email="repo-preview-b@example.com", password_hash="test")
    db_session.add_all([first, other])
    db_session.flush()

    def add(day, **changes):
        arguments = dict(
            user_id=first.id,
            source_kind="wearable_export",
            source_name="watch",
            source_sha256="a" * 64,
            availability_basis="recorded",
            timezone_name="UTC",
            received_at=CUTOFF,
            source_rows=1,
        )
        arguments.update(changes)
        batch = ActivityImport(**arguments)
        db_session.add(batch)
        db_session.flush()
        db_session.add(
            ActivityImportDay(
                import_id=batch.id,
                user_id=batch.user_id,
                observation_date=date(2026, 2, day),
                declared_available_at=datetime(2026, 2, day + 1, tzinfo=UTC),
                lightly_active_minutes=10,
                moderately_active_minutes=0,
                very_active_minutes=5,
                sedentary_minutes=600,
            )
        )

    add(3)
    add(4, source_name="another-watch")
    add(5, timezone_name="Etc/UTC")
    add(6, source_kind="synthetic_demo", availability_basis="synthetic")
    add(7, received_at=CUTOFF + timedelta(microseconds=1))
    add(8, user_id=other.id)
    add(2)
    db_session.flush()
    snapshots = ActivityImportRepository(db_session).feature_snapshots(
        first.id,
        cutoff=CUTOFF,
        timezone_name="UTC",
        source_kind="wearable_export",
        source_name="watch",
        lag_days=1,
    )
    assert len(snapshots) == 1
    assert snapshots[0].observation_date == date(2026, 2, 3)
    assert snapshots[0].minutes == (10.0, 0.0, 5.0, 600.0)
    assert snapshots[0].received_at == CUTOFF
