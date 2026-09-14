"""Split forecast matrices chronologically without target leakage."""

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from weight_dynamics.modeling.model_matrix import (
    ForecastMatrixSample,
    WeightForecastModelMatrix,
)


@dataclass(frozen=True, slots=True, eq=False)
class WeightForecastTemporalSplit:
    """Chronological train, validation, and test matrices."""

    validation_start_date: date
    test_start_date: date
    train: WeightForecastModelMatrix
    validation: WeightForecastModelMatrix
    test: WeightForecastModelMatrix
    purged_samples: tuple[ForecastMatrixSample, ...]


def _validate_boundary(
    field_name: str,
    value: date,
) -> None:
    """Validate one temporal split boundary."""

    if type(value) is not date:
        raise TypeError(
            f"{field_name} must be a date, not a datetime.",
        )


def _validate_sample(
    sample: ForecastMatrixSample,
) -> None:
    """Validate labeled sample metadata used by the split."""

    if not isinstance(sample, ForecastMatrixSample):
        raise TypeError(
            "Matrix samples must be ForecastMatrixSample objects.",
        )

    if type(sample.feature_date) is not date:
        raise TypeError(
            "Sample feature dates must be dates.",
        )

    if type(sample.target_date) is not date:
        raise TypeError(
            "Sample target dates must be dates.",
        )

    if type(sample.horizon_days) is not int:
        raise TypeError(
            "Sample horizons must be integers.",
        )

    if sample.horizon_days <= 0:
        raise ValueError(
            "Sample horizons must be positive.",
        )

    try:
        expected_target_date = sample.feature_date + timedelta(days=sample.horizon_days)
    except OverflowError as error:
        raise ValueError(
            "Sample horizon exceeds the supported calendar.",
        ) from error

    if sample.target_date != expected_target_date:
        raise ValueError(
            "Sample target date does not match its horizon.",
        )

    if type(sample.has_target_measurement) is not bool:
        raise TypeError(
            "Sample target indicator must be boolean.",
        )

    if sample.has_target_measurement is not True:
        raise ValueError(
            "Temporal splitting requires labeled samples.",
        )

    if type(sample.target_measurement_count) is not int:
        raise TypeError(
            "Sample target count must be an integer.",
        )

    if sample.target_measurement_count <= 0:
        raise ValueError(
            "Labeled sample target count must be positive.",
        )


def _validate_matrix(
    matrix: WeightForecastModelMatrix,
) -> None:
    """Validate the numeric matrix before temporal splitting."""

    if not isinstance(matrix, WeightForecastModelMatrix):
        raise TypeError(
            "matrix must be a WeightForecastModelMatrix.",
        )

    if matrix.features.ndim != 2:
        raise ValueError(
            "Feature values must form a two-dimensional matrix.",
        )

    if matrix.targets.ndim != 1:
        raise ValueError(
            "Target values must form a one-dimensional vector.",
        )

    if matrix.features.dtype != np.float64:
        raise TypeError(
            "Feature matrix must use float64.",
        )

    if matrix.targets.dtype != np.float64:
        raise TypeError(
            "Target vector must use float64.",
        )

    if matrix.features.shape[1] != len(matrix.feature_names):
        raise ValueError(
            "Feature names and matrix columns are inconsistent.",
        )

    row_count = matrix.features.shape[0]

    if matrix.targets.shape[0] != row_count or len(matrix.samples) != row_count:
        raise ValueError(
            "Features, targets, and samples have different lengths.",
        )

    if len(set(matrix.feature_names)) != len(matrix.feature_names):
        raise ValueError(
            "Feature names must be unique.",
        )

    if np.isinf(matrix.features).any():
        raise ValueError(
            "Feature matrix cannot contain infinite values.",
        )

    if not np.isfinite(matrix.targets).all():
        raise ValueError(
            "Temporal splitting requires finite labeled targets.",
        )

    seen_keys: set[tuple[object, date, int]] = set()

    for sample in matrix.samples:
        _validate_sample(sample)

        sample_key = (
            sample.user_id,
            sample.feature_date,
            sample.horizon_days,
        )

        if sample_key in seen_keys:
            raise ValueError(
                "Duplicate temporal split sample.",
            )

        seen_keys.add(sample_key)


def _take_rows(
    matrix: WeightForecastModelMatrix,
    indices: list[int],
) -> WeightForecastModelMatrix:
    """Create one read-only matrix partition."""

    index_array = np.asarray(
        indices,
        dtype=np.intp,
    )
    features = matrix.features[index_array].copy()
    targets = matrix.targets[index_array].copy()

    features.setflags(write=False)
    targets.setflags(write=False)

    return WeightForecastModelMatrix(
        feature_names=matrix.feature_names,
        features=features,
        targets=targets,
        samples=tuple(matrix.samples[index] for index in indices),
    )


def split_weight_forecast_matrix(
    matrix: WeightForecastModelMatrix,
    *,
    validation_start_date: date,
    test_start_date: date,
) -> WeightForecastTemporalSplit:
    """Create chronological partitions and purge crossing targets."""

    _validate_boundary(
        "validation_start_date",
        validation_start_date,
    )
    _validate_boundary(
        "test_start_date",
        test_start_date,
    )

    if validation_start_date >= test_start_date:
        raise ValueError(
            "Validation must start before the test period.",
        )

    _validate_matrix(matrix)

    ordered_indices = sorted(
        range(len(matrix.samples)),
        key=lambda index: (
            matrix.samples[index].feature_date,
            matrix.samples[index].target_date,
            str(matrix.samples[index].user_id),
            matrix.samples[index].horizon_days,
        ),
    )

    train_indices: list[int] = []
    validation_indices: list[int] = []
    test_indices: list[int] = []
    purged_indices: list[int] = []

    for index in ordered_indices:
        sample = matrix.samples[index]

        if sample.feature_date >= test_start_date:
            test_indices.append(index)
            continue

        if sample.feature_date >= validation_start_date:
            if sample.target_date < test_start_date:
                validation_indices.append(index)
            else:
                purged_indices.append(index)

            continue

        if sample.target_date < validation_start_date:
            train_indices.append(index)
        else:
            purged_indices.append(index)

    return WeightForecastTemporalSplit(
        validation_start_date=validation_start_date,
        test_start_date=test_start_date,
        train=_take_rows(
            matrix,
            train_indices,
        ),
        validation=_take_rows(
            matrix,
            validation_indices,
        ),
        test=_take_rows(
            matrix,
            test_indices,
        ),
        purged_samples=tuple(matrix.samples[index] for index in purged_indices),
    )
