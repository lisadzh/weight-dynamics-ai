"""Real API/DB wiring with an explicitly synthetic, locally fitted test artifact."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestRegressor
from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from weight_dynamics.api import research_activity_dependencies as loader
from weight_dynamics.api.main import app
from weight_dynamics.api.routers import activity_imports
from weight_dynamics.db.models import User, WeightMeasurement
from weight_dynamics.modeling.research_artifact import (
    build_research_artifact,
    make_research_pipeline,
)
from weight_dynamics.modeling.research_schema import ResearchForecastContract
from weight_dynamics.services import research_activity_forecast

pytestmark = pytest.mark.integration
NOW = datetime(2026, 11, 11, 12, tzinfo=UTC)
PATH = "/api/v1/weight-forecasts/research-activity"


@pytest.fixture
def configured_api(api_client: TestClient, monkeypatch):
    contract = ResearchForecastContract(
        "pmdata",
        "synthetic_wa_integration_fixture",
        "a" * 64,
        "b" * 64,
        7,
        "WA",
        1,
        "weight_change_from_latest_kg",
        datetime(2019, 12, 21, tzinfo=UTC),
    )
    x = np.asarray(
        [
            [74 + i % 3, 0, 5, 74 + i % 3, 1, -0.2, 100 + i, 20, 5, 600, 7, 7, 7, 7]
            for i in range(12)
        ],
        dtype=float,
    )
    pipe = make_research_pipeline(
        contract, RandomForestRegressor(n_estimators=5, random_state=42, n_jobs=1)
    ).fit(x, np.arange(12) / 20)
    artifact = build_research_artifact(contract, pipe, training_rows=12)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW.astimezone(tz or UTC)

    monkeypatch.setattr(activity_imports, "datetime", Clock)
    monkeypatch.setattr(research_activity_forecast, "datetime", Clock)
    previous = dict(app.dependency_overrides)
    app.dependency_overrides[loader.get_research_activity_artifact] = lambda: artifact
    try:
        yield api_client
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous)


def account(api, engine, email):
    password = "wa-integration-test-password"
    assert (
        api.post("/api/v1/auth/register", json={"email": email, "password": password}).status_code
        == 201
    )
    response = api.post("/api/v1/auth/login", data={"username": email, "password": password})
    assert response.status_code == 200
    with Session(engine) as db:
        user = db.scalar(select(User).where(User.email == email))
        for i in range(5):
            measured = (NOW - timedelta(days=i)).replace(hour=8)
            db.add(
                WeightMeasurement(
                    user_id=user.id,
                    measured_at=measured,
                    weight_kg=Decimal("74.0") + Decimal(i) / 10,
                    created_at=measured,
                    updated_at=measured,
                    source="demo",
                )
            )
        db.commit()
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def upload(api, headers, *, days=7, partial=False):
    fields = (
        "date,lightly_active_minutes,moderately_active_minutes,very_active_minutes,"
        "sedentary_minutes,available_at,source_kind,source_name,availability_basis"
    )
    rows = []
    for i in range(1, days + 1):
        day = NOW.date() - timedelta(days=i)
        available = (NOW - timedelta(days=i - 1)).replace(hour=0)
        values = ",0,," if partial else "100,20,5,600"
        rows.append(
            f"{day.isoformat()},{values},{available.isoformat()},synthetic_demo,wa_fixture,synthetic"
        )
    response = api.post(
        "/api/v1/activity-imports/csv",
        headers=headers,
        data={"timezone_name": "UTC"},
        files={"file": ("activity.csv", ("\n".join([fields, *rows]) + "\n").encode(), "text/csv")},
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]


def test_csv_to_wa_prediction_and_account_isolation(configured_api, integration_engine: Engine):
    api = configured_api
    first = account(api, integration_engine, "wa-first@example.com")
    other = account(api, integration_engine, "wa-other@example.com")
    batch_id = upload(api, first)
    payload = {"source_kind": "synthetic_demo", "source_name": "wa_fixture"}
    response = api.post(PATH, headers=first, json=payload)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model_contract"]["feature_group"] == "WA"
    assert body["model_contract"]["source_kind"] == "pmdata"
    assert body["activity_context"]["source_kind"] == "synthetic_demo"
    assert body["activity_context"]["used_import_ids"] == [batch_id]
    assert body["activity_context"]["has_complete_means"] is True
    assert body["persistence_weight_kg"] == 74
    assert body["predicted_weight_kg"] == pytest.approx(
        74 + body["prediction_change_from_latest_kg"]
    )
    assert body["target_date"] == "2026-11-18"
    assert body["generated_at"] == "2026-11-11T12:00:00Z"
    assert api.post(PATH, json=payload).status_code == 401
    response = api.post(PATH, headers=other, json=payload)
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "research_activity_history_required"
    # No automatic reuse of a synthetic file in the default wearable mode.
    response = api.post(PATH, headers=first, json={"source_name": "wa_fixture"})
    assert response.status_code == 422


def test_partial_csv_is_disclosed_and_four_days_are_insufficient(
    configured_api, integration_engine: Engine
):
    api = configured_api
    first = account(api, integration_engine, "wa-partial@example.com")
    other = account(api, integration_engine, "wa-four-days@example.com")
    upload(api, first, partial=True)
    upload(api, other, days=4)
    payload = {"source_kind": "synthetic_demo", "source_name": "wa_fixture"}
    response = api.post(PATH, headers=first, json=payload)
    assert response.status_code == 200, response.text
    context = response.json()["activity_context"]
    assert context["has_complete_means"] is False
    assert len(context["missing_activity_mean_features"]) == 3
    assert context["features"]["activity_moderately_active_minutes_mean_7"] == 0
    assert context["features"]["activity_lightly_active_minutes_mean_7"] is None
    response = api.post(PATH, headers=other, json=payload)
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "research_activity_history_required"
