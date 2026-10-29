"""Public research W forecast; separate from transformed-zero demo explanations."""

from datetime import date, datetime, timedelta
from math import isclose
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ResearchForecastPublicContract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_kind: Literal["pmdata"] = "pmdata"
    source_name: str = Field(min_length=1, max_length=120)
    feature_schema: Literal["pmdata_numeric_v1"] = "pmdata_numeric_v1"
    feature_group: Literal["W"] = "W"
    target_definition: Literal["weight_change_from_latest_kg"] = "weight_change_from_latest_kg"
    explanation_method: Literal["median_ablation_delta"] = "median_ablation_delta"
    minimum_weight_days: Literal[5] = 5
    weight_window_days: Literal[14] = 14
    maximum_weight_age_days: Literal[7] = 7


class ResearchWeightSensitivity(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    feature_name: str = Field(min_length=1)
    feature_value: float
    reference_value: float
    impact_kg: float


class ResearchWeightForecastResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    model_contract: ResearchForecastPublicContract
    model_kind: Literal["ridge", "random_forest"]
    artifact_format_version: Literal[1] = 1
    generated_at: datetime
    feature_date: date
    target_date: date
    horizon_days: int = Field(strict=True, ge=1, le=365)
    predicted_weight_kg: float = Field(gt=0)
    persistence_weight_kg: float = Field(gt=0)
    prediction_change_from_latest_kg: float
    observed_weight_days_14: int = Field(strict=True, ge=5, le=14)
    latest_weight_age_days: int = Field(strict=True, ge=0, le=7)
    feature_impacts: list[ResearchWeightSensitivity] = Field(min_length=1, max_length=6)

    @model_validator(mode="after")
    def validate_forecast_arithmetic(self):
        if self.generated_at.utcoffset() is None:
            raise ValueError("Forecast generation time must include a timezone.")
        if self.target_date != self.feature_date + timedelta(days=self.horizon_days):
            raise ValueError("Forecast target date differs from horizon.")
        if not isclose(
            self.predicted_weight_kg,
            self.persistence_weight_kg + self.prediction_change_from_latest_kg,
            abs_tol=1e-9,
            rel_tol=1e-12,
        ):
            raise ValueError("Research forecast reconstruction differs.")
        names = [row.feature_name for row in self.feature_impacts]
        if len(names) != len(set(names)):
            raise ValueError("Research sensitivities must have unique feature names.")
        return self
