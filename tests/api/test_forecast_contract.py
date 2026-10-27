from collections.abc import Generator
from datetime import date, timedelta
from types import SimpleNamespace
from typing import cast
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from weight_dynamics.api.dependencies import get_current_user, get_weight_forecast_artifact
from weight_dynamics.api.main import app
from weight_dynamics.db.session import get_db_session
from weight_dynamics.modeling import (
    WeightForecastExplanationResult,
    WeightForecastModelArtifact,
    WeightForecastModelKind,
    WeightForecastPredictionExplanation,
    WeightForecastTrainingContract,
)
from weight_dynamics.services import WeightForecastService


@pytest.fixture
def client(monkeypatch):
    value = WeightForecastTrainingContract(
        source_kind="synthetic",
        source_name="api_contract_fixture",
        source_sha256="a" * 64,
        supported_horizon_days=(7,),
    )
    artifact = SimpleNamespace(training_contract=value)
    user_id = UUID(int=1)
    calls = []

    def fake_session() -> Generator[None, None, None]:
        yield None

    def fake_forecast(self, requested_user, *, horizon_days, timezone_name, explanation_top_n):
        calls.append((requested_user, horizon_days))
        first = date(2026, 10, 26)
        return WeightForecastExplanationResult(
            artifact_format_version=1,
            model_kind=WeightForecastModelKind.RIDGE,
            top_n=explanation_top_n,
            explanations=(
                WeightForecastPredictionExplanation(
                    user_id=user_id,
                    feature_date=first,
                    target_date=first + timedelta(days=horizon_days),
                    horizon_days=horizon_days,
                    predicted_weight_kg=75.0,
                    reference_weight_kg=74.0,
                    prediction_change_from_reference_kg=1.0,
                    total_feature_impact_kg=0.0,
                    interaction_residual_kg=1.0,
                    feature_impacts=(),
                ),
            ),
        )

    before = dict(app.dependency_overrides)
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=user_id, profile=None)
    app.dependency_overrides[get_db_session] = fake_session
    app.dependency_overrides[get_weight_forecast_artifact] = lambda: artifact
    monkeypatch.setattr(WeightForecastService, "forecast", fake_forecast)
    try:
        with TestClient(app) as test_client:
            yield test_client, artifact, calls
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(before)


def test_api_exposes_declared_contract_without_internal_fingerprint(client):
    test_client, _, calls = client
    response = test_client.post("/api/v1/weight-forecasts", json={"horizon_days": 7})
    assert response.status_code == 200
    value = response.json()["model_contract"]
    assert value["source_kind"] == "synthetic"
    assert value["supported_horizon_days"] == [7]
    assert value["target_definition"] == "absolute_weight_kg"
    assert value["explanation_method"] == "zero_ablation_transformed"
    assert "source_sha256" not in value
    assert len(calls) == 1


def test_api_rejects_horizon_before_calling_service(client):
    test_client, _, calls = client
    response = test_client.post("/api/v1/weight-forecasts", json={"horizon_days": 14})
    assert response.status_code == 422
    assert response.json()["detail"] == {
        "code": "unsupported_forecast_horizon",
        "requested_horizon_days": 14,
        "supported_horizon_days": [7],
    }
    assert calls == []


def test_api_refuses_legacy_model_without_guessing_provenance(client):
    test_client, artifact, calls = client
    artifact.training_contract = None
    response = test_client.post("/api/v1/weight-forecasts", json={})
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "forecast_contract_missing"
    assert calls == []


def test_service_checks_scope_before_reading_repositories():
    from weight_dynamics.modeling import UnsupportedWeightForecastHorizonError

    artifact = cast(
        WeightForecastModelArtifact,
        SimpleNamespace(
            training_contract=WeightForecastTrainingContract(
                source_kind="synthetic",
                source_name="service_contract_fixture",
                source_sha256="a" * 64,
                supported_horizon_days=(7,),
            )
        ),
    )

    def forbidden_read(*args, **kwargs):
        raise AssertionError("Read history before checking supported horizon")

    repository = SimpleNamespace(list_all_for_user=forbidden_read)
    service = WeightForecastService(
        None, artifact, measurement_repository=repository, health_repository=repository
    )
    with pytest.raises(UnsupportedWeightForecastHorizonError):
        service.forecast(UUID(int=1), horizon_days=14)


def test_service_counts_distinct_days_not_multiple_measurements():
    from datetime import UTC, datetime
    from decimal import Decimal

    from weight_dynamics.services import WeightForecastHistoryRequiredError

    now = datetime(2026, 10, 26, 12, tzinfo=UTC)
    contract = WeightForecastTrainingContract(
        source_kind="synthetic",
        source_name="history_contract_fixture",
        source_sha256="a" * 64,
        supported_horizon_days=(7,),
        minimum_weight_days=2,
    )
    measurements = [
        SimpleNamespace(
            measured_at=now - timedelta(hours=i), weight_kg=Decimal("75"), user_id=UUID(int=1)
        )
        for i in (1, 2)
    ]
    repository = SimpleNamespace(list_all_for_user=lambda *args, **kwargs: measurements)
    service = WeightForecastService(
        None,
        cast(WeightForecastModelArtifact, SimpleNamespace(training_contract=contract)),
        measurement_repository=repository,
        clock=lambda: now,
    )
    with pytest.raises(WeightForecastHistoryRequiredError) as caught:
        service.forecast(UUID(int=1), horizon_days=7)
    assert caught.value.minimum_weight_days == 2
