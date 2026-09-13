"""Combine prepared daily weight and health series into one dataset."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from uuid import UUID

from weight_dynamics.data_preparation.daily_health import DailyHealthRow
from weight_dynamics.data_preparation.daily_weight import DailyWeightRow

HEALTH_FIELD_NAMES = (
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


@dataclass(frozen=True, slots=True)
class DailyDatasetRow:
    """One aligned calendar day ready for later feature engineering."""

    user_id: UUID
    record_date: date
    weight_kg: Decimal | None
    weight_measurement_count: int
    has_weight_measurement: bool
    calories_kcal: Decimal | None
    protein_g: Decimal | None
    carbohydrates_g: Decimal | None
    fat_g: Decimal | None
    water_ml: int | None
    steps: int | None
    active_minutes: int | None
    sleep_minutes: int | None
    stress_level: int | None
    has_health_record: bool


def _index_weight_rows(
    rows: Iterable[DailyWeightRow],
    user_id: UUID,
) -> dict[date, DailyWeightRow]:
    """Validate and index weight rows by calendar date."""

    rows_by_date: dict[date, DailyWeightRow] = {}

    for row in rows:
        if row.user_id != user_id:
            raise ValueError(
                "All weight rows must belong to the requested user.",
            )

        if type(row.record_date) is not date:
            raise TypeError(
                "Weight row dates must be dates, not datetimes.",
            )

        if row.record_date in rows_by_date:
            raise ValueError(
                "Duplicate weight row date.",
            )

        if type(row.measurement_count) is not int:
            raise TypeError(
                "Weight measurement count must be an integer.",
            )

        if row.measurement_count < 0:
            raise ValueError(
                "Weight measurement count must not be negative.",
            )

        if row.weight_kg is not None:
            if not isinstance(row.weight_kg, Decimal):
                raise TypeError(
                    "Daily weight must be a Decimal value.",
                )

            if not row.weight_kg.is_finite() or not Decimal("20") <= row.weight_kg <= Decimal(
                "500"
            ):
                raise ValueError(
                    "Daily weight must be finite and between 20 and 500 kg.",
                )

        has_weight = row.weight_kg is not None

        if has_weight != (row.measurement_count > 0):
            raise ValueError(
                "Daily weight and measurement count are inconsistent.",
            )

        rows_by_date[row.record_date] = row

    return rows_by_date


def _index_health_rows(
    rows: Iterable[DailyHealthRow],
    user_id: UUID,
) -> dict[date, DailyHealthRow]:
    """Validate and index health rows by calendar date."""

    rows_by_date: dict[date, DailyHealthRow] = {}

    for row in rows:
        if row.user_id != user_id:
            raise ValueError(
                "All health rows must belong to the requested user.",
            )

        if type(row.record_date) is not date:
            raise TypeError(
                "Health row dates must be dates, not datetimes.",
            )

        if row.record_date in rows_by_date:
            raise ValueError(
                "Duplicate health row date.",
            )

        if type(row.has_record) is not bool:
            raise TypeError(
                "Health record indicator must be a boolean value.",
            )

        has_observation = any(
            getattr(row, field_name) is not None for field_name in HEALTH_FIELD_NAMES
        )

        if row.has_record != has_observation:
            raise ValueError(
                "Health observations and record indicator are inconsistent.",
            )

        rows_by_date[row.record_date] = row

    return rows_by_date


def build_daily_dataset(
    weight_rows: Iterable[DailyWeightRow],
    health_rows: Iterable[DailyHealthRow],
    *,
    user_id: UUID,
) -> list[DailyDatasetRow]:
    """Align two complete daily calendars without imputing missing values."""

    weights_by_date = _index_weight_rows(
        weight_rows,
        user_id,
    )
    health_by_date = _index_health_rows(
        health_rows,
        user_id,
    )

    if weights_by_date.keys() != health_by_date.keys():
        raise ValueError(
            "Weight and health series must contain identical calendar dates.",
        )

    dataset: list[DailyDatasetRow] = []

    for record_date in sorted(weights_by_date):
        weight_row = weights_by_date[record_date]
        health_row = health_by_date[record_date]

        dataset.append(
            DailyDatasetRow(
                user_id=user_id,
                record_date=record_date,
                weight_kg=weight_row.weight_kg,
                weight_measurement_count=(weight_row.measurement_count),
                has_weight_measurement=(weight_row.measurement_count > 0),
                calories_kcal=health_row.calories_kcal,
                protein_g=health_row.protein_g,
                carbohydrates_g=health_row.carbohydrates_g,
                fat_g=health_row.fat_g,
                water_ml=health_row.water_ml,
                steps=health_row.steps,
                active_minutes=health_row.active_minutes,
                sleep_minutes=health_row.sleep_minutes,
                stress_level=health_row.stress_level,
                has_health_record=health_row.has_record,
            )
        )

    return dataset
