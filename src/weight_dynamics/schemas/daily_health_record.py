from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Literal, Self
from uuid import UUID

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

DailyHealthRecordSource = Literal[
    "manual",
    "csv",
    "demo",
    "device",
]

OBSERVATION_FIELDS = (
    "calories_kcal",
    "protein_g",
    "carbohydrates_g",
    "fat_g",
    "water_ml",
    "steps",
    "active_minutes",
    "sleep_minutes",
    "stress_level",
)


def validate_record_date(value: date | None) -> date | None:
    """Reject daily records dated after the current UTC date."""

    if value is not None and value > datetime.now(UTC).date():
        raise ValueError("Record date cannot be in the future")

    return value


class DailyHealthRecordFields(BaseModel):
    """Editable health observations shared by create and update schemas."""

    model_config = ConfigDict(extra="forbid")

    calories_kcal: Decimal | None = Field(
        default=None,
        ge=0,
        le=20000,
        max_digits=7,
        decimal_places=2,
    )
    protein_g: Decimal | None = Field(
        default=None,
        ge=0,
        le=2000,
        max_digits=6,
        decimal_places=2,
    )
    carbohydrates_g: Decimal | None = Field(
        default=None,
        ge=0,
        le=2000,
        max_digits=6,
        decimal_places=2,
    )
    fat_g: Decimal | None = Field(
        default=None,
        ge=0,
        le=2000,
        max_digits=6,
        decimal_places=2,
    )
    water_ml: int | None = Field(
        default=None,
        ge=0,
        le=20000,
    )
    steps: int | None = Field(
        default=None,
        ge=0,
        le=200000,
    )
    active_minutes: int | None = Field(
        default=None,
        ge=0,
        le=1440,
    )
    sleep_minutes: int | None = Field(
        default=None,
        ge=0,
        le=1440,
    )
    stress_level: int | None = Field(
        default=None,
        ge=1,
        le=5,
    )
    note: str | None = Field(
        default=None,
        max_length=500,
    )

    def has_observation(self) -> bool:
        """Return whether at least one measurable health value is present."""

        return any(getattr(self, field_name) is not None for field_name in OBSERVATION_FIELDS)


class DailyHealthRecordCreate(DailyHealthRecordFields):
    """Data accepted when a user creates a daily health record."""

    record_date: date

    @field_validator("record_date")
    @classmethod
    def validate_date(cls, value: date) -> date:
        validated = validate_record_date(value)
        assert validated is not None
        return validated

    @model_validator(mode="after")
    def validate_has_observation(self) -> Self:
        if not self.has_observation():
            raise ValueError("At least one health observation is required")

        return self


class DailyHealthRecordUpdate(DailyHealthRecordFields):
    """Fields accepted for a partial daily health record update."""

    record_date: date | None = None

    @field_validator("record_date")
    @classmethod
    def validate_date(cls, value: date | None) -> date | None:
        return validate_record_date(value)

    @model_validator(mode="after")
    def validate_has_changes(self) -> Self:
        if not self.model_fields_set:
            raise ValueError("At least one field must be provided")

        return self


class DailyHealthRecordResponse(DailyHealthRecordFields):
    """Daily health record returned by the API."""

    model_config = ConfigDict(
        from_attributes=True,
        extra="forbid",
    )

    id: UUID
    user_id: UUID
    record_date: date
    source: DailyHealthRecordSource
    created_at: AwareDatetime
    updated_at: AwareDatetime


class DailyHealthRecordListResponse(BaseModel):
    """Paginated collection of daily health records."""

    items: list[DailyHealthRecordResponse]
    total: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)
