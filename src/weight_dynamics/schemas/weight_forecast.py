from datetime import date

from pydantic import BaseModel, ConfigDict, Field

from weight_dynamics.modeling import (
    PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES,
    WeightForecastModelKind,
)

MAX_WEIGHT_FORECAST_HORIZON_DAYS = 365
MAX_WEIGHT_FORECAST_EXPLANATION_TOP_N = len(
    PREPROCESSED_WEIGHT_FORECAST_FEATURE_NAMES,
)


class WeightForecastRequest(BaseModel):
    """Parameters accepted when requesting a current weight forecast."""

    model_config = ConfigDict(extra="forbid")

    horizon_days: int = Field(
        default=7,
        ge=1,
        le=MAX_WEIGHT_FORECAST_HORIZON_DAYS,
    )
    explanation_top_n: int = Field(
        default=10,
        ge=1,
        le=MAX_WEIGHT_FORECAST_EXPLANATION_TOP_N,
    )


class WeightForecastFeatureImpactResponse(BaseModel):
    """One transformed feature contribution included in an explanation."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )

    feature_name: str = Field(min_length=1)
    feature_value: float
    impact_kg: float
    absolute_impact_kg: float = Field(ge=0)


class WeightForecastResponse(BaseModel):
    """Current weight prediction and its local feature explanation."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )

    artifact_format_version: int = Field(ge=1)
    model_kind: WeightForecastModelKind
    explanation_top_n: int = Field(
        ge=1,
        le=MAX_WEIGHT_FORECAST_EXPLANATION_TOP_N,
    )
    feature_date: date
    target_date: date
    horizon_days: int = Field(
        ge=1,
        le=MAX_WEIGHT_FORECAST_HORIZON_DAYS,
    )
    predicted_weight_kg: float = Field(gt=0)
    reference_weight_kg: float = Field(gt=0)
    prediction_change_from_reference_kg: float
    total_feature_impact_kg: float
    interaction_residual_kg: float
    feature_impacts: list[WeightForecastFeatureImpactResponse]
