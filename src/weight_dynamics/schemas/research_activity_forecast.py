"""Public WA forecast with explicit input provenance and missingness."""

from datetime import date, timedelta
from math import isclose
from typing import Literal
from uuid import UUID
from zoneinfo import ZoneInfo

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from weight_dynamics.schemas.research_activity_preview import ResearchActivityValues


class ResearchActivityForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    horizon_days: int = Field(default=7, strict=True, ge=1, le=365)
    source_name: str = Field(min_length=1, max_length=120)
    source_kind: Literal["wearable_export", "synthetic_demo"] = "wearable_export"

    @model_validator(mode="after")
    def require_source(self):
        if not self.source_name.strip():
            raise ValueError("An exact activity source name is required.")
        return self


class ActivityForecastPublicContract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_kind: Literal["pmdata"] = "pmdata"
    source_name: str = Field(min_length=1, max_length=120)
    feature_schema: Literal["pmdata_numeric_v1"] = "pmdata_numeric_v1"
    feature_group: Literal["WA"] = "WA"
    target_definition: Literal["weight_change_from_latest_kg"] = "weight_change_from_latest_kg"
    activity_lag_days: Literal[1, 2]
    minimum_weight_days: Literal[5] = 5
    weight_window_days: Literal[14] = 14
    maximum_weight_age_days: Literal[7] = 7
    activity_window_days: Literal[7] = 7
    minimum_activity_days_per_mean: Literal[5] = 5
    minimum_ready_activity_categories: Literal[1] = 1


class ForecastActivityContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_kind: Literal["wearable_export", "synthetic_demo"]
    source_name: str
    timezone_name: str
    window_start: date
    window_end: date
    observed_calendar_days: int = Field(strict=True, ge=5, le=7)
    used_import_ids: list[UUID] = Field(min_length=1, max_length=7)
    availability_policy: Literal["not_before_import_receipt"] = "not_before_import_receipt"
    has_complete_means: bool
    missing_activity_mean_features: list[str]
    features: ResearchActivityValues

    @model_validator(mode="after")
    def validate_missingness(self):
        values = self.features.model_dump()
        missing = []
        for name, value in values.items():
            if name.endswith("_mean_7"):
                count = values[name.replace("_mean_7", "_observed_days_7")]
                if (value is None) != (count < 5):
                    raise ValueError("Activity mean and observation count differ.")
                if count > self.observed_calendar_days:
                    raise ValueError("Category count exceeds observed calendar days.")
                if value is None:
                    missing.append(name)
        if len(missing) == 4:
            raise ValueError("At least one observed activity mean is required.")
        if self.missing_activity_mean_features != missing:
            raise ValueError("Declared missing means differ from feature values.")
        if self.has_complete_means != (not missing):
            raise ValueError("Completeness flag differs from feature values.")
        if len(self.used_import_ids) != len(set(self.used_import_ids)):
            raise ValueError("Activity import IDs must be unique.")
        return self


class ResearchActivityForecastResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    model_contract: ActivityForecastPublicContract
    model_kind: Literal["ridge", "random_forest"]
    artifact_format_version: Literal[1] = 1
    generated_at: AwareDatetime
    feature_date: date
    target_date: date
    horizon_days: int = Field(strict=True, ge=1, le=365)
    predicted_weight_kg: float = Field(gt=0)
    persistence_weight_kg: float = Field(gt=0)
    prediction_change_from_latest_kg: float
    observed_weight_days_14: int = Field(strict=True, ge=5, le=14)
    latest_weight_age_days: int = Field(strict=True, ge=0, le=7)
    activity_context: ForecastActivityContext

    @model_validator(mode="after")
    def validate_forecast(self):
        if self.target_date != self.feature_date + timedelta(days=self.horizon_days):
            raise ValueError("Forecast target does not match the horizon.")
        if not isclose(
            self.predicted_weight_kg,
            self.persistence_weight_kg + self.prediction_change_from_latest_kg,
            rel_tol=1e-12,
            abs_tol=1e-9,
        ):
            raise ValueError("Forecast reconstruction differs.")
        if (
            self.generated_at.astimezone(ZoneInfo(self.activity_context.timezone_name)).date()
            != self.feature_date
        ):
            raise ValueError("Forecast origin differs from the shared local cutoff.")
        lag = self.model_contract.activity_lag_days
        if self.activity_context.window_end != self.feature_date - timedelta(
            days=lag
        ) or self.activity_context.window_start != self.feature_date - timedelta(days=lag + 6):
            raise ValueError("Activity window does not match forecast origin and trained lag.")
        return self
