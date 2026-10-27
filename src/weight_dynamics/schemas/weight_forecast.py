from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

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


class WeightForecastContractResponse(BaseModel):
    """Public declared model scope, without local paths or internal objects."""

    model_config = ConfigDict(extra="forbid", from_attributes=True)

    contract_version: Literal[1]
    source_kind: Literal["synthetic", "research"]
    source_name: str = Field(min_length=1, max_length=120)
    supported_horizon_days: tuple[Annotated[int, Field(strict=True, ge=1, le=365)], ...] = Field(
        min_length=1
    )
    minimum_weight_days: int = Field(strict=True, ge=1)
    feature_schema: Literal["application_daily_v1"]
    target_definition: Literal["absolute_weight_kg"]
    explanation_method: Literal["zero_ablation_transformed"] = "zero_ablation_transformed"

    @model_validator(mode="after")
    def validate_horizon_order(self):
        if self.supported_horizon_days != tuple(sorted(set(self.supported_horizon_days))):
            raise ValueError("Supported horizons must be unique and sorted")
        return self


class WeightForecastResponse(BaseModel):
    """Current weight prediction and its local feature explanation."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )

    model_contract: WeightForecastContractResponse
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

    @model_validator(mode="after")
    def validate_contract_horizon(self):
        if self.horizon_days not in self.model_contract.supported_horizon_days:
            raise ValueError("Response horizon is not supported by the model contract")
        return self
