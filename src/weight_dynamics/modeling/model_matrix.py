"""Transform forecast dataset rows into deterministic numeric matrices."""

from calendar import isleap
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from math import cos, sin, tau
from uuid import UUID

import numpy as np
from numpy.typing import NDArray

from weight_dynamics.data_preparation.forecast_dataset import (
    WeightForecastDatasetRow,
)

HEALTH_METRIC_FIELD_NAMES = (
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

HEALTH_WINDOW_DAYS = (
    7,
    14,
    28,
)

CALENDAR_FEATURE_NAMES = (
    "forecast_horizon_days",
    "feature_weekday_sin",
    "feature_weekday_cos",
    "feature_year_day_sin",
    "feature_year_day_cos",
    "target_weekday_sin",
    "target_weekday_cos",
    "target_year_day_sin",
    "target_year_day_cos",
)

WEIGHT_FEATURE_NAMES = (
    "weight_current_kg",
    "weight_current_measurement_count",
    "weight_has_current_measurement",
    "weight_latest_kg",
    "weight_days_since_latest",
    "weight_lag_1d_kg",
    "weight_lag_7d_kg",
    "weight_lag_14d_kg",
    "weight_lag_28d_kg",
    "weight_mean_7d_kg",
    "weight_mean_14d_kg",
    "weight_mean_28d_kg",
    "weight_observed_days_7d",
    "weight_observed_days_14d",
    "weight_observed_days_28d",
)

HEALTH_CURRENT_FEATURE_NAMES = (
    "health_current_calories_kcal",
    "health_current_protein_g",
    "health_current_carbohydrates_g",
    "health_current_fat_g",
    "health_current_water_ml",
    "health_current_steps",
    "health_current_active_minutes",
    "health_current_sleep_minutes",
    "health_current_stress_level",
    "health_has_current_record",
    "health_days_since_latest_record",
)


def _build_health_window_feature_names() -> tuple[str, ...]:
    """Create stable names for all trailing health-window features."""

    names: list[str] = []

    for window_days in HEALTH_WINDOW_DAYS:
        prefix = f"health_window_{window_days}d"
        names.append(
            f"{prefix}_record_days",
        )

        for metric_name in HEALTH_METRIC_FIELD_NAMES:
            names.extend(
                (
                    f"{prefix}_{metric_name}_mean",
                    f"{prefix}_{metric_name}_observed_days",
                )
            )

    return tuple(names)


HEALTH_WINDOW_FEATURE_NAMES = _build_health_window_feature_names()

WEIGHT_FORECAST_FEATURE_NAMES = (
    *CALENDAR_FEATURE_NAMES,
    *WEIGHT_FEATURE_NAMES,
    *HEALTH_CURRENT_FEATURE_NAMES,
    *HEALTH_WINDOW_FEATURE_NAMES,
)


@dataclass(frozen=True, slots=True)
class ForecastMatrixSample:
    """Identity and target availability for one numeric matrix row."""

    user_id: UUID
    feature_date: date
    target_date: date
    horizon_days: int
    target_measurement_count: int
    has_target_measurement: bool


@dataclass(frozen=True, slots=True, eq=False)
class WeightForecastModelMatrix:
    """Numeric features, targets, names, and sample metadata."""

    feature_names: tuple[str, ...]
    features: NDArray[np.float64]
    targets: NDArray[np.float64]
    samples: tuple[ForecastMatrixSample, ...]


def _as_float(
    value: Decimal | int | bool | None,
) -> float:
    """Convert one feature value to float64-compatible form."""

    if value is None:
        return np.nan

    return float(value)


def _cyclic_date_values(
    value: date,
) -> tuple[float, float, float, float]:
    """Encode weekday and position within the year cyclically."""

    weekday_angle = tau * value.weekday() / 7
    days_in_year = 366 if isleap(value.year) else 365
    year_day_angle = tau * (value.timetuple().tm_yday - 1) / days_in_year

    return (
        sin(weekday_angle),
        cos(weekday_angle),
        sin(year_day_angle),
        cos(year_day_angle),
    )


def _calendar_values(
    row: WeightForecastDatasetRow,
) -> tuple[float, ...]:
    """Build known calendar features for one forecast sample."""

    return (
        float(row.horizon_days),
        *_cyclic_date_values(row.feature_date),
        *_cyclic_date_values(row.target_date),
    )


def _weight_values(
    row: WeightForecastDatasetRow,
) -> tuple[float, ...]:
    """Flatten causal weight-history features."""

    weight = row.weight_features

    values = (
        weight.current_weight_kg,
        weight.current_weight_measurement_count,
        weight.has_current_weight_measurement,
        weight.latest_weight_kg,
        weight.days_since_latest_weight,
        weight.weight_lag_1d_kg,
        weight.weight_lag_7d_kg,
        weight.weight_lag_14d_kg,
        weight.weight_lag_28d_kg,
        weight.weight_mean_7d_kg,
        weight.weight_mean_14d_kg,
        weight.weight_mean_28d_kg,
        weight.weight_observed_days_7d,
        weight.weight_observed_days_14d,
        weight.weight_observed_days_28d,
    )

    return tuple(_as_float(value) for value in values)


def _health_values(
    row: WeightForecastDatasetRow,
) -> tuple[float, ...]:
    """Flatten current and trailing health-history features."""

    health = row.health_features

    values: list[Decimal | int | bool | None] = [
        health.calories_kcal,
        health.protein_g,
        health.carbohydrates_g,
        health.fat_g,
        health.water_ml,
        health.steps,
        health.active_minutes,
        health.sleep_minutes,
        health.stress_level,
        health.has_current_health_record,
        health.days_since_latest_health_record,
    ]

    windows = (
        health.window_7d,
        health.window_14d,
        health.window_28d,
    )

    for window in windows:
        values.append(
            window.health_record_days,
        )

        for metric_name in HEALTH_METRIC_FIELD_NAMES:
            summary = getattr(
                window,
                metric_name,
            )
            values.extend(
                (
                    summary.mean,
                    summary.observed_days,
                )
            )

    return tuple(_as_float(value) for value in values)


def _validate_row(
    row: WeightForecastDatasetRow,
) -> None:
    """Validate one forecast dataset row before numeric conversion."""

    if not isinstance(row, WeightForecastDatasetRow):
        raise TypeError(
            "Rows must be WeightForecastDatasetRow objects.",
        )

    if type(row.feature_date) is not date:
        raise TypeError(
            "Feature dates must be dates, not datetimes.",
        )

    if type(row.target_date) is not date:
        raise TypeError(
            "Target dates must be dates, not datetimes.",
        )

    if type(row.horizon_days) is not int:
        raise TypeError(
            "Forecast horizon must be an integer.",
        )

    if row.horizon_days <= 0:
        raise ValueError(
            "Forecast horizon must be positive.",
        )

    try:
        expected_target_date = row.feature_date + timedelta(days=row.horizon_days)
    except OverflowError as error:
        raise ValueError(
            "Forecast horizon exceeds the supported calendar.",
        ) from error

    if row.target_date != expected_target_date:
        raise ValueError(
            "Target date does not match the forecast horizon.",
        )

    if (
        row.weight_features.user_id != row.user_id
        or row.health_features.user_id != row.user_id
        or row.weight_features.feature_date != row.feature_date
        or row.health_features.feature_date != row.feature_date
    ):
        raise ValueError(
            "Forecast row identities are inconsistent.",
        )

    if type(row.has_target_measurement) is not bool:
        raise TypeError(
            "Target measurement indicator must be boolean.",
        )

    if type(row.target_measurement_count) is not int:
        raise TypeError(
            "Target measurement count must be an integer.",
        )

    if row.target_measurement_count < 0:
        raise ValueError(
            "Target measurement count cannot be negative.",
        )

    if row.target_weight_kg is not None:
        if not isinstance(row.target_weight_kg, Decimal):
            raise TypeError(
                "Target weight must be a Decimal value.",
            )

        if not row.target_weight_kg.is_finite():
            raise ValueError(
                "Target weight must be finite.",
            )

    has_target_value = row.target_weight_kg is not None

    if row.has_target_measurement != has_target_value:
        raise ValueError(
            "Target value and measurement indicator are inconsistent.",
        )

    if row.has_target_measurement != (row.target_measurement_count > 0):
        raise ValueError(
            "Target count and measurement indicator are inconsistent.",
        )


def build_weight_forecast_model_matrix(
    rows: Iterable[WeightForecastDatasetRow],
    *,
    include_unlabeled: bool = False,
) -> WeightForecastModelMatrix:
    """Build a float64 matrix with a stable, leakage-safe schema."""

    if type(include_unlabeled) is not bool:
        raise TypeError(
            "include_unlabeled must be a boolean value.",
        )

    ordered_rows = list(rows)

    for row in ordered_rows:
        _validate_row(row)

    ordered_rows.sort(
        key=lambda row: (
            row.feature_date,
            row.target_date,
            str(row.user_id),
            row.horizon_days,
        )
    )

    seen_keys: set[tuple[UUID, date, int]] = set()
    feature_rows: list[tuple[float, ...]] = []
    target_values: list[float] = []
    samples: list[ForecastMatrixSample] = []

    for row in ordered_rows:
        sample_key = (
            row.user_id,
            row.feature_date,
            row.horizon_days,
        )

        if sample_key in seen_keys:
            raise ValueError(
                "Duplicate forecast matrix sample.",
            )

        seen_keys.add(sample_key)

        if not include_unlabeled and not row.has_target_measurement:
            continue

        feature_values = (
            *_calendar_values(row),
            *_weight_values(row),
            *_health_values(row),
        )

        if len(feature_values) != len(WEIGHT_FORECAST_FEATURE_NAMES):
            raise RuntimeError(
                "Feature names and numeric values are inconsistent.",
            )

        feature_rows.append(
            feature_values,
        )
        target_values.append(
            float(row.target_weight_kg) if row.target_weight_kg is not None else np.nan
        )
        samples.append(
            ForecastMatrixSample(
                user_id=row.user_id,
                feature_date=row.feature_date,
                target_date=row.target_date,
                horizon_days=row.horizon_days,
                target_measurement_count=(row.target_measurement_count),
                has_target_measurement=(row.has_target_measurement),
            )
        )

    if feature_rows:
        features = np.asarray(
            feature_rows,
            dtype=np.float64,
        )
    else:
        features = np.empty(
            (
                0,
                len(WEIGHT_FORECAST_FEATURE_NAMES),
            ),
            dtype=np.float64,
        )

    targets = np.asarray(
        target_values,
        dtype=np.float64,
    )

    features.setflags(write=False)
    targets.setflags(write=False)

    return WeightForecastModelMatrix(
        feature_names=WEIGHT_FORECAST_FEATURE_NAMES,
        features=features,
        targets=targets,
        samples=tuple(samples),
    )
