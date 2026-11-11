from datetime import date
from typing import Annotated, Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

ActivityMean = Annotated[float, Field(ge=0, le=1440, allow_inf_nan=False)]
ObservedDays = Annotated[int, Field(strict=True, ge=0, le=7)]


class ResearchActivityValues(BaseModel):
    model_config = ConfigDict(extra="forbid")

    activity_lightly_active_minutes_mean_7: ActivityMean | None
    activity_lightly_active_minutes_observed_days_7: ObservedDays
    activity_moderately_active_minutes_mean_7: ActivityMean | None
    activity_moderately_active_minutes_observed_days_7: ObservedDays
    activity_very_active_minutes_mean_7: ActivityMean | None
    activity_very_active_minutes_observed_days_7: ObservedDays
    activity_sedentary_minutes_mean_7: ActivityMean | None
    activity_sedentary_minutes_observed_days_7: ObservedDays


class ResearchActivityPreviewResponse(BaseModel):
    mode: Literal["preview_only"] = "preview_only"
    feature_schema: Literal["pmdata_activity_v1"] = "pmdata_activity_v1"
    cutoff: AwareDatetime
    timezone_name: str
    source_kind: Literal["wearable_export", "synthetic_demo"]
    source_name: str
    lag_days: Literal[1, 2]
    window_start: date
    window_end: date
    used_import_ids: list[UUID]
    observed_calendar_days: ObservedDays
    has_complete_means: bool
    availability_policy: Literal["not_before_import_receipt"] = "not_before_import_receipt"
    features: ResearchActivityValues
