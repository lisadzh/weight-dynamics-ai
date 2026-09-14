"""Combine causal features and future weight targets into one dataset."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from uuid import UUID

from weight_dynamics.data_preparation.daily_dataset import DailyDatasetRow
from weight_dynamics.data_preparation.forecast_target import (
    build_weight_forecast_targets,
)
from weight_dynamics.data_preparation.health_features import (
    HealthHistoryFeatureRow,
    build_health_history_features,
)
from weight_dynamics.data_preparation.weight_features import (
    WeightHistoryFeatureRow,
    build_weight_history_features,
)


@dataclass(frozen=True, slots=True)
class WeightForecastDatasetRow:
    """Aligned causal features and future target for one forecast date."""

    user_id: UUID
    feature_date: date
    target_date: date
    horizon_days: int
    weight_features: WeightHistoryFeatureRow
    health_features: HealthHistoryFeatureRow
    target_weight_kg: Decimal | None
    target_measurement_count: int
    has_target_measurement: bool


def build_weight_forecast_dataset(
    rows: Iterable[DailyDatasetRow],
    *,
    user_id: UUID,
    horizon_days: int,
) -> list[WeightForecastDatasetRow]:
    """Build aligned feature and target rows for weight forecasting."""

    source_rows = tuple(rows)

    targets = build_weight_forecast_targets(
        source_rows,
        user_id=user_id,
        horizon_days=horizon_days,
    )
    weight_features = build_weight_history_features(
        source_rows,
        user_id=user_id,
    )
    health_features = build_health_history_features(
        source_rows,
        user_id=user_id,
    )

    weight_features_by_date = {row.feature_date: row for row in weight_features}
    health_features_by_date = {row.feature_date: row for row in health_features}

    if len(weight_features_by_date) != len(weight_features):
        raise RuntimeError(
            "Weight feature builder produced duplicate dates.",
        )

    if len(health_features_by_date) != len(health_features):
        raise RuntimeError(
            "Health feature builder produced duplicate dates.",
        )

    dataset: list[WeightForecastDatasetRow] = []

    for target in targets:
        weight_row = weight_features_by_date.get(
            target.feature_date,
        )
        health_row = health_features_by_date.get(
            target.feature_date,
        )

        if weight_row is None or health_row is None:
            raise RuntimeError(
                "Feature and target calendars are inconsistent.",
            )

        if (
            weight_row.user_id != target.user_id
            or health_row.user_id != target.user_id
            or weight_row.feature_date != target.feature_date
            or health_row.feature_date != target.feature_date
        ):
            raise RuntimeError(
                "Feature and target identities are inconsistent.",
            )

        dataset.append(
            WeightForecastDatasetRow(
                user_id=target.user_id,
                feature_date=target.feature_date,
                target_date=target.target_date,
                horizon_days=target.horizon_days,
                weight_features=weight_row,
                health_features=health_row,
                target_weight_kg=target.target_weight_kg,
                target_measurement_count=(target.target_measurement_count),
                has_target_measurement=(target.has_target_measurement),
            )
        )

    return dataset
