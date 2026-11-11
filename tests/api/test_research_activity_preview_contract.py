from datetime import UTC, date, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from weight_dynamics.api.dependencies import get_current_user
from weight_dynamics.api.routers import activity_imports
from weight_dynamics.data_preparation.application_research_activity import (
    ApplicationActivitySnapshot,
)
from weight_dynamics.db.session import get_db_session
from weight_dynamics.repositories.activity_import import ActivityImportRepository

CUTOFF = datetime(2026, 2, 10, 12, tzinfo=UTC)
PATH = "/api/v1/activity-imports/features/preview"
PARAMS = {"source_name": "watch", "timezone_name": "UTC"}


@pytest.fixture
def client(monkeypatch):
    app = FastAPI()
    app.include_router(activity_imports.router, prefix="/api/v1")
    owner = uuid4()
    calls = []

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return CUTOFF.astimezone(tz or UTC)

    def fake_session():
        yield SimpleNamespace()

    def snapshots(self, user_id, **kwargs):
        calls.append((user_id, kwargs))
        return tuple(
            ApplicationActivitySnapshot(
                uuid4(),
                owner,
                date(2026, 2, day),
                datetime(2026, 2, day + 1, tzinfo=UTC),
                CUTOFF,
                "UTC",
                "wearable_export",
                "watch",
                "recorded",
                (20.0, 0.0, 10.0, 600.0),
            )
            for day in range(2, 10)
        )

    monkeypatch.setattr(activity_imports, "datetime", Clock)
    monkeypatch.setattr(ActivityImportRepository, "feature_snapshots", snapshots)
    app.dependency_overrides[get_db_session] = fake_session
    with TestClient(app) as test_client:
        yield test_client, app, owner, calls


def authenticate(app, owner):
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=owner)


def test_authentication_is_required_and_source_arguments_are_explicit(client):
    api, app, owner, calls = client
    assert api.get(PATH, params=PARAMS).status_code == 401
    assert not calls
    authenticate(app, owner)
    assert api.get(PATH).status_code == 422
    assert not calls


@pytest.mark.parametrize("lag", (1, 2))
def test_public_preview_has_named_features_and_server_cutoff(client, lag):
    api, app, owner, calls = client
    authenticate(app, owner)
    response = api.get(PATH, params={**PARAMS, "lag_days": lag})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["mode"] == "preview_only"
    assert body["feature_schema"] == "pmdata_activity_v1"
    assert body["lag_days"] == lag
    assert datetime.fromisoformat(body["cutoff"]) == CUTOFF
    assert body["observed_calendar_days"] == 7
    assert body["has_complete_means"] is True
    assert len(body["features"]) == 8
    assert body["features"]["activity_moderately_active_minutes_mean_7"] == 0
    assert body["features"]["activity_moderately_active_minutes_observed_days_7"] == 7
    assert body["availability_policy"] == "not_before_import_receipt"
    assert "predicted_weight_kg" not in body
    assert "user_id" not in body
    assert calls[0][0] == owner
    assert calls[0][1]["cutoff"] == CUTOFF
    assert calls[0][1]["source_kind"] == "wearable_export"


@pytest.mark.parametrize(
    "changes",
    (
        {"lag_days": 3},
        {"lag_days": "true"},
        {"source_kind": "manual"},
        {"source_name": " "},
        {"timezone_name": "invalid-zone"},
    ),
)
def test_invalid_preview_parameters_do_not_read_the_repository(client, changes):
    api, app, owner, calls = client
    authenticate(app, owner)
    response = api.get(PATH, params={**PARAMS, **changes})
    assert response.status_code == 422
    assert not calls


def test_synthetic_preview_requires_explicit_selection_and_does_not_mix_sources(client):
    api, app, owner, calls = client
    authenticate(app, owner)
    response = api.get(PATH, params={**PARAMS, "source_kind": "synthetic_demo"})
    assert response.status_code == 200
    body = response.json()
    assert body["source_kind"] == "synthetic_demo"
    assert body["used_import_ids"] == []
    assert body["observed_calendar_days"] == 0
    assert body["has_complete_means"] is False
    assert body["features"]["activity_lightly_active_minutes_mean_7"] is None
    assert body["features"]["activity_lightly_active_minutes_observed_days_7"] == 0
    assert calls[0][1]["source_kind"] == "synthetic_demo"
