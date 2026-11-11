"""Toy model fixtures test serving behavior, not PMData forecast accuracy."""

from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sklearn.ensemble import RandomForestRegressor

from weight_dynamics.api import dependencies
from weight_dynamics.api import research_activity_dependencies as loader
from weight_dynamics.api.main import app
from weight_dynamics.core.config import Settings
from weight_dynamics.data_preparation.application_research_activity import (
    ApplicationActivitySnapshot,
)
from weight_dynamics.data_preparation.application_research_weight import (
    ApplicationWeightSnapshot,
    ResearchWeightSnapshotUnavailableError,
)
from weight_dynamics.data_preparation.research_weight_features import (
    ResearchWeightHistoryRequiredError,
)
from weight_dynamics.db.session import get_db_session
from weight_dynamics.modeling.research_artifact import (
    build_research_artifact,
    make_research_pipeline,
    predict_research_weight,
    save_research_artifact,
)
from weight_dynamics.modeling.research_schema import ResearchForecastContract
from weight_dynamics.modeling.training_contract import UnsupportedWeightForecastHorizonError
from weight_dynamics.schemas.research_activity_forecast import ResearchActivityForecastResponse
from weight_dynamics.services.research_activity_forecast import (
    ResearchActivityForecastService,
    ResearchActivityHistoryRequiredError,
    validate_serving_activity_model,
)

USER = UUID(int=41)
NOW = datetime(2026, 11, 11, 12, tzinfo=UTC)
PATH = "/api/v1/weight-forecasts/research-activity"


def model(group="WA", lag=1):
    contract = ResearchForecastContract(
        "pmdata",
        "synthetic_serving_fixture",
        "a" * 64,
        "b" * 64,
        7,
        group,
        0 if group == "W" else lag,
        "weight_change_from_latest_kg",
        datetime(2019, 12, 21, tzinfo=UTC),
    )
    x = np.asarray(
        [
            [70 + i % 3, 0, 7, 71 + i % 3, 1, -0.2]
            + ([40 + i, 20 + i, 5 + i, 600 - i, 7, 7, 7, 7] if group == "WA" else [])
            for i in range(20)
        ],
        dtype=float,
    )
    y = np.arange(20) / 20
    pipe = make_research_pipeline(
        contract, RandomForestRegressor(n_estimators=5, random_state=42, n_jobs=1)
    ).fit(x, y)
    return build_research_artifact(contract, pipe, training_rows=20)


@pytest.fixture(scope="module")
def artifact():
    return model()


def records():
    return [
        ApplicationWeightSnapshot(
            uuid4(),
            USER,
            (NOW - timedelta(days=i)).replace(hour=8),
            Decimal("70") + Decimal(i) / 10,
            (NOW - timedelta(days=i)).replace(hour=8),
            (NOW - timedelta(days=i)).replace(hour=8),
        )
        for i in range(5)
    ]


def activity_rows(*, minutes=(50.0, 25.0, 5.0, 600.0), received_at=NOW):
    batch = uuid4()
    return [
        ApplicationActivitySnapshot(
            batch,
            USER,
            (NOW - timedelta(days=i)).date(),
            (NOW - timedelta(days=i - 1)).replace(hour=0),
            received_at,
            "UTC",
            "wearable_export",
            "watch",
            "recorded",
            minutes,
        )
        for i in range(1, 9)
    ]


class WeightRepository:
    def __init__(self, rows):
        self.rows, self.calls = rows, []

    def list_all_for_user(self, user):
        self.calls.append(user)
        return self.rows


class ActivityRepository:
    def __init__(self, rows):
        self.rows, self.calls = rows, []

    def feature_snapshots(self, user, **kwargs):
        self.calls.append((user, kwargs))
        return self.rows


def service(artifact, weights=None, activities=None, clock=None):
    weight_repo = WeightRepository(records() if weights is None else weights)
    activity_repo = ActivityRepository(activity_rows() if activities is None else activities)
    result = ResearchActivityForecastService(
        None,
        artifact,
        measurement_repository=weight_repo,
        activity_repository=activity_repo,
        clock=clock or (lambda: NOW),
    )
    return result, weight_repo, activity_repo


def forecast(service, **kwargs):
    return service.forecast(USER, horizon_days=7, source_name="watch", **kwargs)


def test_same_cutoff_named_wa_order_baseline_and_direct_prediction(artifact):
    ticks = []

    def clock():
        ticks.append(NOW)
        return NOW

    value, weights, activity = service(artifact, clock=clock)
    response = forecast(value)
    assert ticks == [NOW]
    assert weights.calls == [USER]
    assert activity.calls[0][0] == USER
    assert activity.calls[0][1]["cutoff"] == NOW
    assert response.generated_at == NOW
    assert response.target_date == NOW.date() + timedelta(days=7)
    assert response.persistence_weight_kg == 70
    assert response.model_contract.feature_group == "WA"
    assert response.activity_context.has_complete_means is True
    values = {
        "latest_weight_kg": 70.0,
        "latest_weight_age_days": 0,
        "observed_weight_days_14": 5,
        "weight_mean_14": 70.2,
        "weight_sd_14": np.std([70, 70.1, 70.2, 70.3, 70.4]),
        "weight_change_first_to_last_14": -0.4,
        **response.activity_context.features.model_dump(),
    }
    direct = predict_research_weight(artifact, values, horizon_days=7, activity_lag_days=1)
    assert response.predicted_weight_kg == pytest.approx(direct.predicted_weight_kg)
    assert response.predicted_weight_kg == pytest.approx(
        70 + response.prediction_change_from_latest_kg
    )


def test_partial_means_are_reported_and_training_imputer_is_used(artifact):
    value, _, _ = service(artifact, activities=activity_rows(minutes=(None, 0.0, None, None)))
    response = forecast(value)
    context = response.activity_context
    assert context.has_complete_means is False
    assert len(context.missing_activity_mean_features) == 3
    assert context.features.activity_moderately_active_minutes_mean_7 == 0
    assert context.features.activity_lightly_active_minutes_mean_7 is None
    assert np.isfinite(response.predicted_weight_kg)


@pytest.mark.parametrize(
    "changes",
    (
        {"activities": []},
        {"activities": activity_rows()[:4]},
        {"activities": activity_rows(received_at=NOW + timedelta(microseconds=1))},
        {"activities": [replace(r, source_name="other") for r in activity_rows()]},
        {"activities": [replace(r, timezone_name="Etc/UTC") for r in activity_rows()]},
    ),
)
def test_no_qualified_activity_never_silently_becomes_weight_only(artifact, changes):
    value, _, _ = service(artifact, **changes)
    with pytest.raises(ResearchActivityHistoryRequiredError):
        forecast(value)


def test_synthetic_activity_must_be_requested_explicitly(artifact):
    demo = [
        replace(r, source_kind="synthetic_demo", availability_basis="synthetic")
        for r in activity_rows()
    ]
    value, _, _ = service(artifact, activities=demo)
    with pytest.raises(ResearchActivityHistoryRequiredError):
        forecast(value)
    assert (
        forecast(value, source_kind="synthetic_demo").activity_context.source_kind
        == "synthetic_demo"
    )


def test_lag_is_taken_from_trained_contract():
    artifact = model(lag=2)
    value, _, activity = service(artifact)
    response = forecast(value)
    assert response.model_contract.activity_lag_days == 2
    assert activity.calls[0][1]["lag_days"] == 2
    assert response.activity_context.window_end == date(2026, 11, 9)


def test_horizon_and_bad_clock_rejected_before_repository_reads(artifact):
    value, weights, activity = service(artifact)
    with pytest.raises(UnsupportedWeightForecastHorizonError):
        value.forecast(USER, horizon_days=14, source_name="watch")
    assert not weights.calls and not activity.calls
    value, weights, activity = service(artifact, clock=lambda: datetime(2026, 11, 11))
    with pytest.raises(ValueError, match="timezone-aware"):
        forecast(value)
    assert not weights.calls and not activity.calls


def test_weight_history_and_concurrent_edit_contracts_are_preserved(artifact):
    value, _, activity = service(artifact, weights=records()[:4])
    with pytest.raises(ResearchWeightHistoryRequiredError):
        forecast(value)
    assert not activity.calls
    rows = records()
    rows[0] = replace(rows[0], updated_at=NOW + timedelta(microseconds=1))
    value, _, _ = service(artifact, weights=rows)
    with pytest.raises(ResearchWeightSnapshotUnavailableError):
        forecast(value)


def test_foreign_activity_owner_is_rejected(artifact):
    value, _, _ = service(artifact, activities=[replace(activity_rows()[0], user_id=uuid4())])
    with pytest.raises(ValueError, match="requested user"):
        forecast(value)


def test_response_rejects_false_completeness_and_wrong_window(artifact):
    value, _, _ = service(artifact)
    payload = forecast(value).model_dump()
    payload["activity_context"]["has_complete_means"] = False
    with pytest.raises(ValidationError):
        ResearchActivityForecastResponse.model_validate(payload)
    payload["activity_context"]["has_complete_means"] = True
    payload["activity_context"]["window_end"] += timedelta(days=1)
    with pytest.raises(ValidationError):
        ResearchActivityForecastResponse.model_validate(payload)


@pytest.mark.parametrize(
    "change",
    (
        {"source_kind": "synthetic"},
        {"target_definition": "absolute_weight_kg"},
        {"feature_group": "W", "activity_lag_days": 0},
    ),
)
def test_serving_gate_rejects_wrong_models(artifact, change):
    wrong = (
        model("W")
        if change.get("feature_group") == "W"
        else replace(artifact, contract=replace(artifact.contract, **change))
    )
    with pytest.raises(ValueError):
        validate_serving_activity_model(wrong)


def test_loader_handles_unconfigured_wrong_path_and_supported_local_file(
    artifact, tmp_path, monkeypatch
):
    loader._load_activity_artifact.cache_clear()
    monkeypatch.delenv("WEIGHT_AI_RESEARCH_ACTIVITY_MODEL_ARTIFACT_PATH", raising=False)
    monkeypatch.setattr(loader, "get_settings", lambda: Settings(_env_file=None))
    with pytest.raises(HTTPException) as info:
        loader.get_research_activity_artifact()
    assert info.value.detail["code"] == "research_activity_model_not_configured"

    settings = Settings(
        _env_file=None, research_activity_model_artifact_path=tmp_path / "missing.joblib"
    )
    monkeypatch.setattr(loader, "get_settings", lambda: settings)
    with pytest.raises(HTTPException) as info:
        loader.get_research_activity_artifact()
    assert info.value.detail["code"] == "research_activity_model_unavailable"

    path = tmp_path / "WA.joblib"
    save_research_artifact(artifact, path)
    settings = Settings(_env_file=None, research_activity_model_artifact_path=path)
    monkeypatch.setattr(loader, "get_settings", lambda: settings)
    assert loader.get_research_activity_artifact().contract.feature_group == "WA"
    assert loader.get_research_activity_artifact() is loader.get_research_activity_artifact()
    loader._load_activity_artifact.cache_clear()


@pytest.fixture
def client(artifact, monkeypatch):
    previous = dict(app.dependency_overrides)
    rows = records()
    activities = activity_rows()

    def session():
        yield None

    app.dependency_overrides[get_db_session] = session
    app.dependency_overrides[dependencies.get_current_user] = lambda: SimpleNamespace(
        id=USER, profile=SimpleNamespace(timezone="UTC")
    )
    app.dependency_overrides[loader.get_research_activity_artifact] = lambda: artifact
    monkeypatch.setattr(
        "weight_dynamics.services.research_activity_forecast.WeightMeasurementRepository",
        lambda _: WeightRepository(rows),
    )
    monkeypatch.setattr(
        "weight_dynamics.services.research_activity_forecast.ActivityImportRepository",
        lambda _: ActivityRepository(activities),
    )
    monkeypatch.setattr(
        "weight_dynamics.services.research_activity_forecast.datetime",
        SimpleNamespace(now=lambda _: NOW),
    )
    try:
        with TestClient(app) as api:
            yield api, rows, activities
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous)


def test_api_success_provenance_and_no_internal_paths_or_invented_effects(client):
    api, _, _ = client
    response = api.post(PATH, json={"source_name": "watch"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model_contract"]["source_kind"] == "pmdata"
    assert body["activity_context"]["source_kind"] == "wearable_export"
    assert body["generated_at"] == NOW.isoformat().replace("+00:00", "Z")
    assert response.headers["cache-control"] == "no-store"
    assert "source_sha256" not in str(body)
    assert "artifact_path" not in str(body)
    assert "feature_impacts" not in body


@pytest.mark.parametrize(
    "payload",
    (
        {"source_name": " "},
        {"source_name": "watch", "horizon_days": True},
        {"source_name": "watch", "user_id": str(uuid4())},
        {"source_name": "watch", "cutoff": NOW.isoformat()},
    ),
)
def test_api_refuses_owner_clock_and_malformed_request_fields(client, payload):
    api, _, _ = client
    assert api.post(PATH, json=payload).status_code == 422


def test_api_errors_preserve_weight_and_activity_requirements(client):
    api, weights, activities = client
    assert (
        api.post(PATH, json={"source_name": "watch", "horizon_days": 14}).json()["detail"]["code"]
        == "unsupported_forecast_horizon"
    )
    activities.clear()
    response = api.post(PATH, json={"source_name": "watch"})
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "research_activity_history_required"
    weights.pop()
    assert (
        api.post(PATH, json={"source_name": "watch"}).json()["detail"]["code"]
        == "research_weight_history_required"
    )


def test_api_requires_authentication(client):
    api, _, _ = client
    app.dependency_overrides.pop(dependencies.get_current_user)
    assert api.post(PATH, json={"source_name": "watch"}).status_code == 401


def test_local_origin_and_activity_window_share_the_profile_timezone(artifact):
    cutoff = NOW.replace(hour=0, minute=30)
    zone = ZoneInfo("America/Los_Angeles")
    origin = cutoff.astimezone(zone).date()
    weights = records()
    measured = (NOW - timedelta(days=5)).replace(hour=8)
    weights.append(
        ApplicationWeightSnapshot(uuid4(), USER, measured, Decimal("70.5"), measured, measured)
    )
    batch = uuid4()
    activities = [
        ApplicationActivitySnapshot(
            batch,
            USER,
            origin - timedelta(days=i),
            datetime.combine(origin - timedelta(days=i - 1), datetime.min.time(), zone),
            cutoff,
            "America/Los_Angeles",
            "wearable_export",
            "watch",
            "recorded",
            (20.0, 0.0, 5.0, 600.0),
        )
        for i in range(1, 8)
    ]
    value, _, repo = service(artifact, weights=weights, activities=activities, clock=lambda: cutoff)
    result = forecast(value, timezone_name="America/Los_Angeles")
    assert result.feature_date == date(2026, 11, 10)
    assert result.target_date == date(2026, 11, 17)
    assert result.persistence_weight_kg == 70.1
    assert result.activity_context.window_end == date(2026, 11, 9)
    assert repo.calls[0][1]["cutoff"] == cutoff
    assert repo.calls[0][1]["timezone_name"] == "America/Los_Angeles"
