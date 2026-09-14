"""Build future weight targets without leaking future data into features."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from uuid import UUID

from weight_dynamics.data_preparation.daily_dataset import DailyDatasetRow


@dataclass(frozen=True, slots=True)
class WeightForecastTargetRow:
    """A future weight target associated with one feature date."""

    user_id: UUID
    feature_date: date
    target_date: date
    horizon_days: int
    target_weight_kg: Decimal | None
    target_measurement_count: int
    has_target_measurement: bool


def _index_dataset_rows(
    rows: Iterable[DailyDatasetRow],
    user_id: UUID,
) -> dict[date, DailyDatasetRow]:
    """Validate and index a complete daily dataset."""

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

    return rows_by_date


def _validate_complete_calendar(
    record_dates: list[date],
) -> None:
    """Require consecutive dates so the horizon has calendar-day meaning."""

    for index in range(1, len(record_dates)):
        expected_date = record_dates[index - 1] + timedelta(days=1)

        if record_dates[index] != expected_date:
            raise ValueError(
                "Dataset rows must form a complete daily calendar.",
            )


def build_weight_forecast_targets(
    rows: Iterable[DailyDatasetRow],
    *,
    user_id: UUID,
    horizon_days: int,
) -> list[WeightForecastTargetRow]:
    """Associate each eligible feature date with its exact future target."""

    if type(horizon_days) is not int:
        raise TypeError(
            "Forecast horizon must be an integer number of days.",
        )

    if horizon_days <= 0:
        raise ValueError(
            "Forecast horizon must be greater than zero.",
        )

    rows_by_date = _index_dataset_rows(
        rows,
        user_id,
    )
    record_dates = sorted(rows_by_date)

    _validate_complete_calendar(record_dates)

    targets: list[WeightForecastTargetRow] = []
    eligible_row_count = max(
        len(record_dates) - horizon_days,
        0,
    )

    for feature_index in range(eligible_row_count):
        feature_date = record_dates[feature_index]
        target_date = record_dates[feature_index + horizon_days]
        target_row = rows_by_date[target_date]

        targets.append(
            WeightForecastTargetRow(
                user_id=user_id,
                feature_date=feature_date,
                target_date=target_date,
                horizon_days=horizon_days,
                target_weight_kg=target_row.weight_kg,
                target_measurement_count=(target_row.weight_measurement_count),
                has_target_measurement=(target_row.has_weight_measurement),
            )
        )

    return targets
