from datetime import date

import pytest
from pydantic import ValidationError

from weight_dynamics.modeling import WeightForecastModelKind
from weight_dynamics.schemas import (
    WeightForecastFeatureImpactResponse,
    WeightForecastRequest,
    WeightForecastResponse,
)


def make_response_payload() -> dict[str, object]:
    """Build one valid forecast response payload."""

    return {
        "model_contract": {
            "contract_version": 1,
            "source_kind": "synthetic",
            "source_name": "schema_test_fixture",
            "supported_horizon_days": [7],
            "minimum_weight_days": 1,
            "feature_schema": "application_daily_v1",
            "target_definition": "absolute_weight_kg",
        },
        "artifact_format_version": 1,
        "model_kind": WeightForecastModelKind.RIDGE,
        "explanation_top_n": 10,
        "feature_date": date(2026, 9, 27),
        "target_date": date(2026, 10, 4),
        "horizon_days": 7,
        "predicted_weight_kg": 73.8,
        "reference_weight_kg": 74.0,
        "prediction_change_from_reference_kg": -0.2,
        "total_feature_impact_kg": -0.18,
        "interaction_residual_kg": -0.02,
        "feature_impacts": [
            {
                "feature_name": "weight_current_kg",
                "feature_value": 0.25,
                "impact_kg": -0.15,
                "absolute_impact_kg": 0.15,
            }
        ],
    }


def test_request_uses_stable_defaults() -> None:
    request = WeightForecastRequest()

    assert request.horizon_days == 7
    assert request.explanation_top_n == 10


def test_request_accepts_supported_limits() -> None:
    request = WeightForecastRequest(
        horizon_days=365,
        explanation_top_n=184,
    )

    assert request.horizon_days == 365
    assert request.explanation_top_n == 184


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("horizon_days", 0),
        ("horizon_days", 366),
        ("explanation_top_n", 0),
        ("explanation_top_n", 185),
    ],
)
def test_request_rejects_out_of_range_values(
    field_name: str,
    value: int,
) -> None:
    with pytest.raises(ValidationError):
        WeightForecastRequest.model_validate(
            {
                field_name: value,
            }
        )


def test_request_rejects_extra_fields() -> None:
    with pytest.raises(ValidationError):
        WeightForecastRequest.model_validate(
            {
                "horizon_days": 7,
                "user_id": "11111111-1111-1111-1111-111111111111",
            }
        )


def test_feature_impact_accepts_finite_values() -> None:
    impact = WeightForecastFeatureImpactResponse(
        feature_name="weight_current_kg",
        feature_value=0.25,
        impact_kg=-0.15,
        absolute_impact_kg=0.15,
    )

    assert impact.feature_name == "weight_current_kg"
    assert impact.impact_kg == pytest.approx(-0.15)


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("feature_value", float("nan")),
        ("feature_value", float("inf")),
        ("impact_kg", float("-inf")),
        ("absolute_impact_kg", -0.01),
    ],
)
def test_feature_impact_rejects_invalid_numbers(
    field_name: str,
    value: float,
) -> None:
    payload: dict[str, object] = {
        "feature_name": "weight_current_kg",
        "feature_value": 0.25,
        "impact_kg": -0.15,
        "absolute_impact_kg": 0.15,
        field_name: value,
    }

    with pytest.raises(ValidationError):
        WeightForecastFeatureImpactResponse.model_validate(payload)


def test_response_serializes_dates_and_model_kind() -> None:
    response = WeightForecastResponse.model_validate(
        make_response_payload(),
    )

    payload = response.model_dump(mode="json")

    assert payload["model_kind"] == "ridge"
    assert payload["feature_date"] == "2026-09-27"
    assert payload["target_date"] == "2026-10-04"
    assert payload["feature_impacts"][0]["feature_name"] == ("weight_current_kg")


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("predicted_weight_kg", 0.0),
        ("predicted_weight_kg", float("nan")),
        ("reference_weight_kg", 0.0),
        ("interaction_residual_kg", float("inf")),
    ],
)
def test_response_rejects_invalid_numbers(
    field_name: str,
    value: float,
) -> None:
    payload = make_response_payload()
    payload[field_name] = value

    with pytest.raises(ValidationError):
        WeightForecastResponse.model_validate(payload)


def test_response_rejects_extra_fields() -> None:
    payload = make_response_payload()
    payload["internal_model"] = "not-public"

    with pytest.raises(ValidationError):
        WeightForecastResponse.model_validate(payload)


@pytest.mark.parametrize("horizons", [[], [0], [366], [7, 7], [14, 7], [True]])
def test_response_rejects_invalid_contract_horizons(horizons):
    payload = make_response_payload()
    payload["model_contract"]["supported_horizon_days"] = horizons
    with pytest.raises(ValidationError):
        WeightForecastResponse.model_validate(payload)


def test_response_requires_contract_and_matching_horizon():
    payload = make_response_payload()
    payload.pop("model_contract")
    with pytest.raises(ValidationError):
        WeightForecastResponse.model_validate(payload)
    payload = make_response_payload()
    payload["model_contract"]["supported_horizon_days"] = [14]
    with pytest.raises(ValidationError):
        WeightForecastResponse.model_validate(payload)
