from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

MAX_FUTURE_DRIFT = timedelta(minutes=5)

MeasurementSource = Literal[
    "manual",
    "csv",
    "demo",
    "device",
]

MeasurementNote = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=500,
    ),
]


class WeightMeasurementBase(BaseModel):
    """Fields shared by weight measurement requests and responses."""

    model_config = ConfigDict(extra="forbid")

    measured_at: AwareDatetime
    weight_kg: Decimal = Field(
        ge=20,
        le=500,
        max_digits=5,
        decimal_places=2,
    )
    note: MeasurementNote | None = None

    @field_validator("measured_at")
    @classmethod
    def normalize_measured_at(
        cls,
        value: datetime,
    ) -> datetime:
        if value > datetime.now(UTC) + MAX_FUTURE_DRIFT:
            raise ValueError("Measurement time cannot be in the future")

        return value.astimezone(UTC)


class WeightMeasurementCreate(WeightMeasurementBase):
    """A manually entered weight measurement."""


class WeightMeasurementUpdate(BaseModel):
    """Fields that may be changed in an existing measurement."""

    model_config = ConfigDict(extra="forbid")

    measured_at: AwareDatetime | None = None
    weight_kg: Decimal | None = Field(
        default=None,
        ge=20,
        le=500,
        max_digits=5,
        decimal_places=2,
    )
    note: MeasurementNote | None = None

    @field_validator("measured_at")
    @classmethod
    def normalize_measured_at(
        cls,
        value: datetime | None,
    ) -> datetime | None:
        if value is None:
            return None

        if value > datetime.now(UTC) + MAX_FUTURE_DRIFT:
            raise ValueError("Measurement time cannot be in the future")

        return value.astimezone(UTC)

    @model_validator(mode="after")
    def validate_changes(self) -> Self:
        if not self.model_fields_set:
            raise ValueError("At least one field must be provided")

        if "measured_at" in self.model_fields_set and self.measured_at is None:
            raise ValueError("Measurement time cannot be null")

        if "weight_kg" in self.model_fields_set and self.weight_kg is None:
            raise ValueError("Weight cannot be null")

        return self


class WeightMeasurementResponse(WeightMeasurementBase):
    """A weight measurement returned by the API."""

    model_config = ConfigDict(
        from_attributes=True,
        extra="forbid",
    )

    id: UUID
    source: MeasurementSource
    created_at: datetime
    updated_at: datetime


class WeightMeasurementListResponse(BaseModel):
    """A paginated collection of weight measurements."""

    items: list[WeightMeasurementResponse]
    total: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)


class WeightMeasurementCsvImportResponse(BaseModel):
    """Summary returned after an atomic CSV import."""

    model_config = ConfigDict(extra="forbid")

    imported_count: int = Field(ge=1)
