"""Build causal health-history features from a complete daily dataset."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from statistics import mean
from uuid import UUID

from weight_dynamics.data_preparation.daily_dataset import DailyDatasetRow
from weight_dynamics.data_preparation.daily_health import (
    DECIMAL_FIELD_RANGES,
    INTEGER_FIELD_RANGES,
    OBSERVATION_FIELD_NAMES,
)


@dataclass(frozen=True, slots=True)
class HealthMetricSummary:
    """Mean value and observed-day count for one health metric."""

    mean: Decimal | None
    observed_days: int


@dataclass(frozen=True, slots=True)
class HealthWindowFeatures:
    """Health summaries for one trailing calendar window."""

    window_days: int
    health_record_days: int
    calories_kcal: HealthMetricSummary
    protein_g: HealthMetricSummary
    carbohydrates_g: HealthMetricSummary
    fat_g: HealthMetricSummary
    water_ml: HealthMetricSummary
    steps: HealthMetricSummary
    active_minutes: HealthMetricSummary
    sleep_minutes: HealthMetricSummary
    stress_level: HealthMetricSummary


@dataclass(frozen=True, slots=True)
class HealthHistoryFeatureRow:
    """Health features available by the end of one calendar day."""

    user_id: UUID
    feature_date: date
    calories_kcal: Decimal | None
    protein_g: Decimal | None
    carbohydrates_g: Decimal | None
    fat_g: Decimal | None
    water_ml: int | None
    steps: int | None
    active_minutes: int | None
    sleep_minutes: int | None
    stress_level: int | None
    has_current_health_record: bool
    days_since_latest_health_record: int | None
    window_7d: HealthWindowFeatures
    window_14d: HealthWindowFeatures
    window_28d: HealthWindowFeatures


def _validate_decimal_value(
    field_name: str,
    value: Decimal | None,
    minimum: Decimal,
    maximum: Decimal,
) -> None:
    """Validate one optional decimal health value."""

    if value is None:
        return

    if not isinstance(value, Decimal):
        raise TypeError(
            f"{field_name} must be a Decimal value.",
        )

    if not value.is_finite() or not minimum <= value <= maximum:
        raise ValueError(
            f"{field_name} must be finite and between {minimum} and {maximum}.",
        )


def _validate_integer_value(
    field_name: str,
    value: int | None,
    minimum: int,
    maximum: int,
) -> None:
    """Validate one optional integer health value."""

    if value is None:
        return

    if type(value) is not int:
        raise TypeError(
            f"{field_name} must be an integer value.",
        )

    if not minimum <= value <= maximum:
        raise ValueError(
            f"{field_name} must be between {minimum} and {maximum}.",
        )


def _validate_and_order_rows(
    rows: Iterable[DailyDatasetRow],
    user_id: UUID,
) -> list[DailyDatasetRow]:
    """Validate one user's health data and order rows by date."""

    rows_by_date: dict[date, DailyDatasetRow] = {}

    for row in rows:
        if row.user_id != user_id:
            raise ValueError(
                "All dataset rows must belong to the requested user.",
            )

        if type(row.record_date) is not date:
            raise TypeError(
                "Dataset row dates must be dates, not datetimes.",
            )

        if row.record_date in rows_by_date:
            raise ValueError(
                "Duplicate dataset row date.",
            )

        if type(row.has_health_record) is not bool:
            raise TypeError(
                "Health record indicator must be a boolean value.",
            )

        for field_name, minimum, maximum in DECIMAL_FIELD_RANGES:
            _validate_decimal_value(
                field_name,
                getattr(row, field_name),
                minimum,
                maximum,
            )

        for field_name, minimum, maximum in INTEGER_FIELD_RANGES:
            _validate_integer_value(
                field_name,
                getattr(row, field_name),
                minimum,
                maximum,
            )

        has_observation = any(
            getattr(row, field_name) is not None for field_name in OBSERVATION_FIELD_NAMES
        )

        if row.has_health_record != has_observation:
            raise ValueError(
                "Health observations and record indicator are inconsistent.",
            )

        rows_by_date[row.record_date] = row

    ordered_rows = [rows_by_date[record_date] for record_date in sorted(rows_by_date)]

    for index in range(1, len(ordered_rows)):
        expected_date = ordered_rows[index - 1].record_date + timedelta(days=1)

        if ordered_rows[index].record_date != expected_date:
            raise ValueError(
                "Dataset rows must form a complete daily calendar.",
            )

    return ordered_rows


def _summarize_metric(
    rows: list[DailyDatasetRow],
    field_name: str,
) -> HealthMetricSummary:
    """Summarize one metric without filling missing values."""

    values: list[Decimal] = []

    for row in rows:
        value = getattr(row, field_name)

        if value is None:
            continue

        values.append(value if isinstance(value, Decimal) else Decimal(value))

    if not values:
        return HealthMetricSummary(
            mean=None,
            observed_days=0,
        )

    with localcontext() as context:
        context.prec = 28
        context.rounding = ROUND_HALF_EVEN

        return HealthMetricSummary(
            mean=mean(values),
            observed_days=len(values),
        )


def _summarize_window(
    rows: list[DailyDatasetRow],
    current_index: int,
    window_days: int,
) -> HealthWindowFeatures:
    """Summarize health observations in one trailing window."""

    window_start = max(
        current_index - window_days + 1,
        0,
    )
    window_rows = rows[window_start : current_index + 1]

    return HealthWindowFeatures(
        window_days=window_days,
        health_record_days=sum(row.has_health_record for row in window_rows),
        calories_kcal=_summarize_metric(
            window_rows,
            "calories_kcal",
        ),
        protein_g=_summarize_metric(
            window_rows,
            "protein_g",
        ),
        carbohydrates_g=_summarize_metric(
            window_rows,
            "carbohydrates_g",
        ),
        fat_g=_summarize_metric(
            window_rows,
            "fat_g",
        ),
        water_ml=_summarize_metric(
            window_rows,
            "water_ml",
        ),
        steps=_summarize_metric(
            window_rows,
            "steps",
        ),
        active_minutes=_summarize_metric(
            window_rows,
            "active_minutes",
        ),
        sleep_minutes=_summarize_metric(
            window_rows,
            "sleep_minutes",
        ),
        stress_level=_summarize_metric(
            window_rows,
            "stress_level",
        ),
    )


def build_health_history_features(
    rows: Iterable[DailyDatasetRow],
    *,
    user_id: UUID,
) -> list[HealthHistoryFeatureRow]:
    """Build health features using only each date and its past."""

    ordered_rows = _validate_and_order_rows(
        rows,
        user_id,
    )
    features: list[HealthHistoryFeatureRow] = []
    latest_health_record_date: date | None = None

    for index, row in enumerate(ordered_rows):
        if row.has_health_record:
            latest_health_record_date = row.record_date

        days_since_latest_health_record = (
            (row.record_date - latest_health_record_date).days
            if latest_health_record_date is not None
            else None
        )

        features.append(
            HealthHistoryFeatureRow(
                user_id=user_id,
                feature_date=row.record_date,
                calories_kcal=row.calories_kcal,
                protein_g=row.protein_g,
                carbohydrates_g=row.carbohydrates_g,
                fat_g=row.fat_g,
                water_ml=row.water_ml,
                steps=row.steps,
                active_minutes=row.active_minutes,
                sleep_minutes=row.sleep_minutes,
                stress_level=row.stress_level,
                has_current_health_record=(row.has_health_record),
                days_since_latest_health_record=(days_since_latest_health_record),
                window_7d=_summarize_window(
                    ordered_rows,
                    index,
                    7,
                ),
                window_14d=_summarize_window(
                    ordered_rows,
                    index,
                    14,
                ),
                window_28d=_summarize_window(
                    ordered_rows,
                    index,
                    28,
                ),
            )
        )

    return features
