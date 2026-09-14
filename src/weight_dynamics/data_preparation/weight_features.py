"""Build causal weight-history features from a complete daily dataset."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from statistics import mean
from uuid import UUID

from weight_dynamics.data_preparation.daily_dataset import DailyDatasetRow


@dataclass(frozen=True, slots=True)
class WeightHistoryFeatureRow:
    """Weight-history features available by the end of one calendar day."""

    user_id: UUID
    feature_date: date
    current_weight_kg: Decimal | None
    current_weight_measurement_count: int
    has_current_weight_measurement: bool
    latest_weight_kg: Decimal | None
    days_since_latest_weight: int | None
    weight_lag_1d_kg: Decimal | None
    weight_lag_7d_kg: Decimal | None
    weight_lag_14d_kg: Decimal | None
    weight_lag_28d_kg: Decimal | None
    weight_mean_7d_kg: Decimal | None
    weight_mean_14d_kg: Decimal | None
    weight_mean_28d_kg: Decimal | None
    weight_observed_days_7d: int
    weight_observed_days_14d: int
    weight_observed_days_28d: int


def _validate_and_order_rows(
    rows: Iterable[DailyDatasetRow],
    user_id: UUID,
) -> list[DailyDatasetRow]:
    """Validate one user's dataset and return rows ordered by date."""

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

        if type(row.weight_measurement_count) is not int:
            raise TypeError(
                "Weight measurement count must be an integer.",
            )

        if row.weight_measurement_count < 0:
            raise ValueError(
                "Weight measurement count must not be negative.",
            )

        if type(row.has_weight_measurement) is not bool:
            raise TypeError(
                "Weight measurement indicator must be a boolean value.",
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

        if (
            row.has_weight_measurement != has_weight
            or (row.weight_measurement_count > 0) != has_weight
        ):
            raise ValueError(
                "Daily weight fields are inconsistent.",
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


def _weight_at_lag(
    rows: list[DailyDatasetRow],
    current_index: int,
    lag_days: int,
) -> Decimal | None:
    """Return weight from an exact earlier calendar date."""

    lag_index = current_index - lag_days

    if lag_index < 0:
        return None

    return rows[lag_index].weight_kg


def _summarize_weight_window(
    rows: list[DailyDatasetRow],
    current_index: int,
    window_days: int,
) -> tuple[Decimal | None, int]:
    """Return the mean and observed-day count for a trailing window."""

    window_start = max(
        current_index - window_days + 1,
        0,
    )
    weights = [
        row.weight_kg for row in rows[window_start : current_index + 1] if row.weight_kg is not None
    ]

    if not weights:
        return None, 0

    with localcontext() as context:
        context.prec = 28
        context.rounding = ROUND_HALF_EVEN

        return mean(weights), len(weights)


def build_weight_history_features(
    rows: Iterable[DailyDatasetRow],
    *,
    user_id: UUID,
) -> list[WeightHistoryFeatureRow]:
    """Build weight features using only each date and its past."""

    ordered_rows = _validate_and_order_rows(
        rows,
        user_id,
    )
    features: list[WeightHistoryFeatureRow] = []
    latest_weight_kg: Decimal | None = None
    latest_weight_date: date | None = None

    for index, row in enumerate(ordered_rows):
        if row.weight_kg is not None:
            latest_weight_kg = row.weight_kg
            latest_weight_date = row.record_date

        mean_7d, observed_days_7d = _summarize_weight_window(
            ordered_rows,
            index,
            7,
        )
        mean_14d, observed_days_14d = _summarize_weight_window(
            ordered_rows,
            index,
            14,
        )
        mean_28d, observed_days_28d = _summarize_weight_window(
            ordered_rows,
            index,
            28,
        )

        days_since_latest_weight = (
            (row.record_date - latest_weight_date).days if latest_weight_date is not None else None
        )

        features.append(
            WeightHistoryFeatureRow(
                user_id=user_id,
                feature_date=row.record_date,
                current_weight_kg=row.weight_kg,
                current_weight_measurement_count=(row.weight_measurement_count),
                has_current_weight_measurement=(row.has_weight_measurement),
                latest_weight_kg=latest_weight_kg,
                days_since_latest_weight=(days_since_latest_weight),
                weight_lag_1d_kg=_weight_at_lag(
                    ordered_rows,
                    index,
                    1,
                ),
                weight_lag_7d_kg=_weight_at_lag(
                    ordered_rows,
                    index,
                    7,
                ),
                weight_lag_14d_kg=_weight_at_lag(
                    ordered_rows,
                    index,
                    14,
                ),
                weight_lag_28d_kg=_weight_at_lag(
                    ordered_rows,
                    index,
                    28,
                ),
                weight_mean_7d_kg=mean_7d,
                weight_mean_14d_kg=mean_14d,
                weight_mean_28d_kg=mean_28d,
                weight_observed_days_7d=observed_days_7d,
                weight_observed_days_14d=observed_days_14d,
                weight_observed_days_28d=observed_days_28d,
            )
        )

    return features
