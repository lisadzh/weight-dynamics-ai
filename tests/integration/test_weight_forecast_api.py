from collections.abc import Generator
from datetime import date, timedelta
from types import SimpleNamespace
from typing import cast
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from weight_dynamics.api.dependencies import get_weight_forecast_artifact
from weight_dynamics.api.main import app
from weight_dynamics.modeling import (
    WeightForecastExplanationResult,
    WeightForecastFeatureImpact,
    WeightForecastModelArtifact,
    WeightForecastModelKind,
    WeightForecastPredictionExplanation,
    WeightForecastTrainingContract,
)
from weight_dynamics.services import (
    WeightForecastService,
    WeightForecastUnavailableError,
)

pytestmark = pytest.mark.integration

FORECAST_PATH = "/api/v1/weight-forecasts"
FEATURE_DATE = date(2026, 9, 27)


@pytest.fixture
def configured_artifact() -> Generator[
    WeightForecastModelArtifact,
    None,
    None,
]:
    """Provide an opaque configured artifact for endpoint tests."""

    artifact = cast(
        WeightForecastModelArtifact,
        SimpleNamespace(
            training_contract=WeightForecastTrainingContract(
                source_kind="synthetic",
                source_name="api_test_fixture",
                source_sha256="a" * 64,
                supported_horizon_days=(1, 2, 7, 14),
            )
        ),
    )
    app.dependency_overrides[get_weight_forecast_artifact] = lambda: artifact

    try:
        yield artifact
    finally:
        app.dependency_overrides.pop(
            get_weight_forecast_artifact,
            None,
        )


def register_and_login(
    api_client: TestClient,
    *,
    email: str,
    profile_timezone: str | None = "Europe/Warsaw",
) -> tuple[UUID, str]:
    """Register a user and return its identifier and access token."""

    password = "secure-forecast-password"
    payload: dict[str, object] = {
        "email": email,
        "password": password,
    }

    if profile_timezone is not None:
        payload["profile"] = {
            "display_name": "Forecast User",
            "timezone": profile_timezone,
        }

    register_response = api_client.post(
        "/api/v1/auth/register",
        json=payload,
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

    return (
        UUID(register_response.json()["id"]),
        login_response.json()["access_token"],
    )


def build_explanation_result(
    user_id: UUID,
    *,
    horizon_days: int,
    top_n: int,
) -> WeightForecastExplanationResult:
    """Build a deterministic service result for API mapping tests."""

    return WeightForecastExplanationResult(
        artifact_format_version=1,
        model_kind=WeightForecastModelKind.RIDGE,
        top_n=top_n,
        explanations=(
            WeightForecastPredictionExplanation(
                user_id=user_id,
                feature_date=FEATURE_DATE,
                target_date=(FEATURE_DATE + timedelta(days=horizon_days)),
                horizon_days=horizon_days,
                predicted_weight_kg=73.8,
                reference_weight_kg=74.0,
                prediction_change_from_reference_kg=-0.2,
                total_feature_impact_kg=-0.1,
                interaction_residual_kg=-0.1,
                feature_impacts=(
                    WeightForecastFeatureImpact(
                        feature_name="weight_current_kg",
                        feature_value=0.25,
                        impact_kg=-0.15,
                        absolute_impact_kg=0.15,
                    ),
                    WeightForecastFeatureImpact(
                        feature_name="health_window_7d_steps_mean",
                        feature_value=-0.5,
                        impact_kg=0.05,
                        absolute_impact_kg=0.05,
                    ),
                ),
            ),
        ),
    )


def authorization_header(access_token: str) -> dict[str, str]:
    """Build the bearer authorization header."""

    return {
        "Authorization": f"Bearer {access_token}",
    }


def test_forecast_endpoint_requires_authentication(
    api_client: TestClient,
    configured_artifact: WeightForecastModelArtifact,
) -> None:
    response = api_client.post(
        FORECAST_PATH,
        json={},
    )

    assert response.status_code == 401
    assert response.json() == {
        "detail": "Not authenticated",
    }
    assert response.headers["www-authenticate"] == "Bearer"


def test_forecast_endpoint_returns_safe_explained_prediction(
    api_client: TestClient,
    configured_artifact: WeightForecastModelArtifact,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user_id, access_token = register_and_login(
        api_client,
        email="forecast.api@example.com",
    )
    captured: dict[str, object] = {}

    def fake_forecast(
        self: WeightForecastService,
        requested_user_id: UUID,
        *,
        horizon_days: int,
        timezone_name: str = "UTC",
        explanation_top_n: int = 10,
    ) -> WeightForecastExplanationResult:
        captured["user_id"] = requested_user_id
        captured["horizon_days"] = horizon_days
        captured["timezone_name"] = timezone_name
        captured["explanation_top_n"] = explanation_top_n

        return build_explanation_result(
            requested_user_id,
            horizon_days=horizon_days,
            top_n=explanation_top_n,
        )

    monkeypatch.setattr(
        WeightForecastService,
        "forecast",
        fake_forecast,
    )

    response = api_client.post(
        FORECAST_PATH,
        headers=authorization_header(access_token),
        json={
            "horizon_days": 14,
            "explanation_top_n": 2,
        },
    )

    assert response.status_code == 200
    assert captured == {
        "user_id": user_id,
        "horizon_days": 14,
        "timezone_name": "Europe/Warsaw",
        "explanation_top_n": 2,
    }

    response_data = response.json()

    assert response_data == {
        "model_contract": {
            "contract_version": 1,
            "source_kind": "synthetic",
            "source_name": "api_test_fixture",
            "supported_horizon_days": [1, 2, 7, 14],
            "minimum_weight_days": 1,
            "feature_schema": "application_daily_v1",
            "target_definition": "absolute_weight_kg",
            "explanation_method": "zero_ablation_transformed",
        },
        "artifact_format_version": 1,
        "model_kind": "ridge",
        "explanation_top_n": 2,
        "feature_date": "2026-09-27",
        "target_date": "2026-10-11",
        "horizon_days": 14,
        "predicted_weight_kg": 73.8,
        "reference_weight_kg": 74.0,
        "prediction_change_from_reference_kg": -0.2,
        "total_feature_impact_kg": -0.1,
        "interaction_residual_kg": -0.1,
        "feature_impacts": [
            {
                "feature_name": "weight_current_kg",
                "feature_value": 0.25,
                "impact_kg": -0.15,
                "absolute_impact_kg": 0.15,
            },
            {
                "feature_name": ("health_window_7d_steps_mean"),
                "feature_value": -0.5,
                "impact_kg": 0.05,
                "absolute_impact_kg": 0.05,
            },
        ],
    }
    assert "user_id" not in response_data


def test_forecast_endpoint_uses_utc_without_profile(
    api_client: TestClient,
    configured_artifact: WeightForecastModelArtifact,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user_id, access_token = register_and_login(
        api_client,
        email="forecast.utc@example.com",
        profile_timezone=None,
    )
    captured: dict[str, object] = {}

    def fake_forecast(
        self: WeightForecastService,
        requested_user_id: UUID,
        *,
        horizon_days: int,
        timezone_name: str = "UTC",
        explanation_top_n: int = 10,
    ) -> WeightForecastExplanationResult:
        captured["timezone_name"] = timezone_name

        return build_explanation_result(
            requested_user_id,
            horizon_days=horizon_days,
            top_n=explanation_top_n,
        )

    monkeypatch.setattr(
        WeightForecastService,
        "forecast",
        fake_forecast,
    )

    response = api_client.post(
        FORECAST_PATH,
        headers=authorization_header(access_token),
        json={
            "horizon_days": 7,
            "explanation_top_n": 2,
        },
    )

    assert response.status_code == 200
    assert captured["timezone_name"] == "UTC"
    assert response.json()["horizon_days"] == 7
    assert user_id is not None


@pytest.mark.parametrize(
    "payload",
    [
        {
            "horizon_days": 0,
            "explanation_top_n": 10,
        },
        {
            "horizon_days": 366,
            "explanation_top_n": 10,
        },
        {
            "horizon_days": 7,
            "explanation_top_n": 0,
        },
        {
            "horizon_days": 7,
            "explanation_top_n": 185,
        },
    ],
)
def test_forecast_endpoint_rejects_invalid_request(
    api_client: TestClient,
    configured_artifact: WeightForecastModelArtifact,
    monkeypatch: pytest.MonkeyPatch,
    payload: dict[str, int],
) -> None:
    _, access_token = register_and_login(
        api_client,
        email=(
            f"invalid.forecast.{payload['horizon_days']}.{payload['explanation_top_n']}@example.com"
        ),
    )
    service_called = False

    def fake_forecast(
        self: WeightForecastService,
        user_id: UUID,
        *,
        horizon_days: int,
        timezone_name: str = "UTC",
        explanation_top_n: int = 10,
    ) -> WeightForecastExplanationResult:
        nonlocal service_called
        service_called = True

        return build_explanation_result(
            user_id,
            horizon_days=horizon_days,
            top_n=explanation_top_n,
        )

    monkeypatch.setattr(
        WeightForecastService,
        "forecast",
        fake_forecast,
    )

    response = api_client.post(
        FORECAST_PATH,
        headers=authorization_header(access_token),
        json=payload,
    )

    assert response.status_code == 422
    assert service_called is False


def test_forecast_endpoint_reports_missing_weight_history(
    api_client: TestClient,
    configured_artifact: WeightForecastModelArtifact,
) -> None:
    _, access_token = register_and_login(
        api_client,
        email="forecast.no-history@example.com",
    )

    response = api_client.post(
        FORECAST_PATH,
        headers=authorization_header(access_token),
        json={
            "horizon_days": 7,
            "explanation_top_n": 10,
        },
    )

    assert response.status_code == 422
    assert response.json() == {
        "detail": ("At least one weight measurement is required to create a forecast."),
    }


def test_forecast_endpoint_hides_pipeline_failure(
    api_client: TestClient,
    configured_artifact: WeightForecastModelArtifact,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, access_token = register_and_login(
        api_client,
        email="forecast.unavailable@example.com",
    )

    def unavailable_forecast(
        self: WeightForecastService,
        user_id: UUID,
        *,
        horizon_days: int,
        timezone_name: str = "UTC",
        explanation_top_n: int = 10,
    ) -> WeightForecastExplanationResult:
        raise WeightForecastUnavailableError

    monkeypatch.setattr(
        WeightForecastService,
        "forecast",
        unavailable_forecast,
    )

    response = api_client.post(
        FORECAST_PATH,
        headers=authorization_header(access_token),
        json={
            "horizon_days": 7,
            "explanation_top_n": 10,
        },
    )

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Weight forecast could not be created.",
    }
