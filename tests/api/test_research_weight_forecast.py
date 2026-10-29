"""Research route/service checks with synthetic models and isolated record snapshots."""

from collections.abc import Generator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from uuid import UUID, uuid4

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sklearn.ensemble import RandomForestRegressor

from weight_dynamics.api import dependencies
from weight_dynamics.api.main import app
from weight_dynamics.core.config import Settings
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
    save_research_artifact,
)
from weight_dynamics.modeling.research_schema import ResearchForecastContract
from weight_dynamics.modeling.training_contract import UnsupportedWeightForecastHorizonError
from weight_dynamics.repositories import WeightMeasurementRepository
from weight_dynamics.schemas.research_weight_forecast import ResearchWeightForecastResponse
from weight_dynamics.services.research_weight_forecast import ResearchWeightForecastService

USER = UUID(int=42)
NOW = datetime(2026, 10, 29, 12, tzinfo=UTC)


def model(group="W"):
    # A declared source kind tests serving gates; this fixture is not a real PMData model.
    contract = ResearchForecastContract(
        "pmdata",
        "synthetic_api_test_fixture",
        "a" * 64,
        "b" * 64,
        7,
        group,
        0 if group == "W" else 1,
        "weight_change_from_latest_kg",
        datetime(2019, 12, 21, tzinfo=UTC),
    )
    x = np.asarray(
        [
            [70 + i, i % 3, 5 + i % 5, 71 + i, 1, -2]
            + ([10, 20, 30, 600, 7, 7, 7, 7] if group == "WA" else [])
            for i in range(10)
        ],
        dtype=float,
    )
    pipe = make_research_pipeline(
        contract, RandomForestRegressor(n_estimators=5, random_state=42, n_jobs=1)
    ).fit(x, np.arange(10) / 10)
    return build_research_artifact(contract, pipe, training_rows=len(x))


def records():
    result = []
    for i in range(5):
        measured = NOW.replace(hour=8) - timedelta(days=i)
        result.append(
            ApplicationWeightSnapshot(uuid4(), USER, measured, Decimal(70 + i), measured, measured)
        )
    return result


class Repository:
    def __init__(self, rows):
        self.rows, self.calls = rows, []

    def list_all_for_user(self, user_id):
        self.calls.append(user_id)
        return self.rows


def service(rows=None, artifact=None, cutoff=NOW):
    repo = Repository(records() if rows is None else rows)
    value = ResearchWeightForecastService(
        None,
        model() if artifact is None else artifact,
        measurement_repository=repo,
        clock=lambda: cutoff,
    )
    return value, repo


def test_service_uses_owned_history_and_reports_real_persistence():
    value, repo = service()
    result = value.forecast(USER, horizon_days=7)
    assert repo.calls == [USER]
    assert result.persistence_weight_kg == 70
    assert result.predicted_weight_kg == pytest.approx(70 + result.prediction_change_from_latest_kg)
    assert result.observed_weight_days_14 == 5
    assert result.latest_weight_age_days == 0
    assert result.target_date == NOW.date() + timedelta(days=7)
    assert result.model_contract.explanation_method == "median_ablation_delta"
    assert len(result.feature_impacts) == 5


def test_median_sensitivity_matches_direct_delta_perturbation():
    artifact = model()
    value, _ = service(artifact=artifact)
    result = value.forecast(USER, horizon_days=7, explanation_top_n=184)
    assert len(result.feature_impacts) == 6
    by_name = {row.feature_name: row for row in result.feature_impacts}
    x = np.array([[by_name[name].feature_value for name in artifact.input_feature_names]])
    raw = float(artifact.pipeline.predict(x)[0])
    for index, name in enumerate(artifact.input_feature_names):
        changed = x.copy()
        changed[0, index] = by_name[name].reference_value
        assert by_name[name].impact_kg == pytest.approx(raw - artifact.pipeline.predict(changed)[0])
    assert [abs(row.impact_kg) for row in result.feature_impacts] == sorted(
        [abs(row.impact_kg) for row in result.feature_impacts], reverse=True
    )


def test_day_mean_not_last_individual_measurement_used_as_baseline():
    rows = records()
    rows.append(replace(rows[0], id=uuid4(), measured_at=NOW, weight_kg=Decimal("74")))
    value, _ = service(rows)
    assert value.forecast(USER, horizon_days=7).persistence_weight_kg == 72


def test_late_creation_excluded_from_features():
    rows = records()
    rows.append(
        replace(
            rows[0],
            id=uuid4(),
            measured_at=NOW - timedelta(minutes=1),
            weight_kg=Decimal("150"),
            created_at=NOW + timedelta(seconds=1),
            updated_at=NOW + timedelta(seconds=1),
        )
    )
    value, _ = service(rows)
    assert value.forecast(USER, horizon_days=7).persistence_weight_kg == 70


def test_concurrent_edit_requires_retry():
    rows = records()
    rows[0] = replace(rows[0], updated_at=NOW + timedelta(microseconds=1))
    value, _ = service(rows)
    with pytest.raises(ResearchWeightSnapshotUnavailableError):
        value.forecast(USER, horizon_days=7)


@pytest.mark.parametrize(
    "rows",
    [
        [],
        records()[:4],
        [replace(r, measured_at=r.measured_at - timedelta(days=20)) for r in records()],
    ],
)
def test_insufficient_or_stale_history_is_not_silently_forecast(rows):
    value, _ = service(rows)
    with pytest.raises(ResearchWeightHistoryRequiredError):
        value.forecast(USER, horizon_days=7)


def test_other_owner_never_accepted():
    rows = records()
    rows[0] = replace(rows[0], user_id=uuid4())
    value, _ = service(rows)
    with pytest.raises(ValueError, match="requested user"):
        value.forecast(USER, horizon_days=7)


def test_horizon_rejected_before_database_read():
    value, repo = service()
    with pytest.raises(UnsupportedWeightForecastHorizonError):
        value.forecast(USER, horizon_days=14)
    assert repo.calls == []


@pytest.mark.parametrize(
    "change", [{"source_kind": "synthetic"}, {"target_definition": "absolute_weight_kg"}]
)
def test_unsupported_source_or_target_rejected_before_database(change):
    artifact = model()
    artifact = replace(artifact, contract=replace(artifact.contract, **change))
    value, repo = service(artifact=artifact)
    with pytest.raises(ValueError, match="only declared PMData W delta"):
        value.forecast(USER, horizon_days=7)
    assert repo.calls == []


def test_wa_not_served_from_manual_active_minutes():
    value, repo = service(artifact=model("WA"))
    with pytest.raises(ValueError, match="only declared PMData W delta"):
        value.forecast(USER, horizon_days=7)
    assert repo.calls == []


@pytest.fixture
def client(monkeypatch):
    artifact = model()
    rows, calls = records(), []

    def fake_session() -> Generator[None, None, None]:
        yield None

    def fetch(self, user_id):
        calls.append(user_id)
        return list(rows)

    previous = dict(app.dependency_overrides)
    app.dependency_overrides[dependencies.get_current_user] = lambda: SimpleNamespace(
        id=USER, profile=None
    )
    app.dependency_overrides[dependencies.get_research_weight_forecast_artifact] = lambda: artifact
    app.dependency_overrides[get_db_session] = fake_session
    monkeypatch.setattr(WeightMeasurementRepository, "list_all_for_user", fetch)
    monkeypatch.setattr(
        "weight_dynamics.services.research_weight_forecast.ResearchWeightForecastService.__init__",
        lambda self, session, artifact: self.__dict__.update(
            artifact=artifact, measurements=WeightMeasurementRepository(session), clock=lambda: NOW
        ),
    )
    try:
        with TestClient(app) as test_client:
            yield test_client, rows, calls
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous)


def test_api_public_contract_and_baseline_without_internal_paths_or_hashes(client):
    test_client, _, calls = client
    response = test_client.post("/api/v1/weight-forecasts/research", json={"horizon_days": 7})
    assert response.status_code == 200
    body = response.json()
    assert body["persistence_weight_kg"] == 70
    assert body["model_contract"]["source_kind"] == "pmdata"
    assert body["model_contract"]["feature_group"] == "W"
    assert calls == [USER]
    assert "sha256" not in response.text
    assert "joblib" not in response.text


def test_api_history_policy_error(client):
    test_client, rows, _ = client
    rows.clear()
    response = test_client.post("/api/v1/weight-forecasts/research", json={})
    assert response.status_code == 422
    assert response.json()["detail"] == {
        "code": "research_weight_history_required",
        "minimum_weight_days": 5,
        "weight_window_days": 14,
        "maximum_weight_age_days": 7,
    }


def test_api_retry_for_changed_snapshot(client):
    test_client, rows, _ = client
    rows[0] = replace(rows[0], updated_at=NOW + timedelta(seconds=1))
    response = test_client.post("/api/v1/weight-forecasts/research", json={})
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "research_snapshot_changed_retry"


def test_api_rejects_wrong_horizon_before_read(client):
    test_client, _, calls = client
    response = test_client.post("/api/v1/weight-forecasts/research", json={"horizon_days": 14})
    assert response.status_code == 422
    assert calls == []


def test_api_requires_authentication(client):
    test_client, _, calls = client
    del app.dependency_overrides[dependencies.get_current_user]
    response = test_client.post("/api/v1/weight-forecasts/research", json={})
    assert response.status_code == 401
    assert calls == []


def test_api_uses_profile_timezone_for_origin_and_target(client):
    test_client, _, _ = client
    app.dependency_overrides[dependencies.get_current_user] = lambda: SimpleNamespace(
        id=USER, profile=SimpleNamespace(timezone="Pacific/Auckland")
    )
    response = test_client.post("/api/v1/weight-forecasts/research", json={})
    assert response.status_code == 200
    assert response.json()["feature_date"] == "2026-10-30"
    assert response.json()["target_date"] == "2026-11-06"
    assert response.json()["latest_weight_age_days"] == 1


@pytest.mark.parametrize(
    "field,value", [("horizon_days", 0), ("explanation_top_n", 0), ("unexpected", True)]
)
def test_api_invalid_request_does_not_read_database(client, field, value):
    test_client, _, calls = client
    assert (
        test_client.post("/api/v1/weight-forecasts/research", json={field: value}).status_code
        == 422
    )
    assert calls == []


def test_configuration_uses_separate_optional_path(monkeypatch, tmp_path):
    path = tmp_path / "W.joblib"
    monkeypatch.setenv("WEIGHT_AI_RESEARCH_MODEL_ARTIFACT_PATH", str(path))
    assert Settings(_env_file=None).research_model_artifact_path == path


def test_missing_research_model_reports_explicit_error(monkeypatch):
    monkeypatch.setattr(
        dependencies, "settings", Settings(_env_file=None, research_model_artifact_path=None)
    )
    with pytest.raises(HTTPException) as error:
        dependencies.get_research_weight_forecast_artifact()
    assert error.value.status_code == 503
    assert error.value.detail["code"] == "research_model_not_configured"


def test_loader_accepts_w_and_refuses_wa(monkeypatch, tmp_path):
    dependencies._load_configured_research_artifact.cache_clear()
    try:
        for group in ("W", "WA"):
            path = tmp_path / f"{group}.joblib"
            save_research_artifact(model(group), path)
            monkeypatch.setattr(
                dependencies,
                "settings",
                Settings(_env_file=None, research_model_artifact_path=path),
            )
            if group == "W":
                assert (
                    dependencies.get_research_weight_forecast_artifact().contract.feature_group
                    == "W"
                )
            else:
                with pytest.raises(HTTPException) as error:
                    dependencies.get_research_weight_forecast_artifact()
                assert error.value.status_code == 503
    finally:
        dependencies._load_configured_research_artifact.cache_clear()


@pytest.mark.parametrize(
    "changes",
    [
        {"persistence_weight_kg": 0},
        {"predicted_weight_kg": float("nan")},
        {"prediction_change_from_latest_kg": 100},
        {"target_date": NOW.date()},
        {"generated_at": datetime(2026, 10, 29)},
    ],
)
def test_public_schema_rejects_invalid_results(changes):
    value, _ = service()
    result = value.forecast(USER, horizon_days=7).model_dump()
    result.update(changes)
    with pytest.raises(ValidationError):
        ResearchWeightForecastResponse.model_validate(result)
