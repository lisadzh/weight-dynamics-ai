from dataclasses import FrozenInstanceError, replace
from datetime import date, datetime, timedelta
from decimal import Decimal
from uuid import UUID

import numpy as np
import pytest

from weight_dynamics.data_preparation import (
    DailyDatasetRow,
    build_weight_forecast_dataset,
)
from weight_dynamics.modeling import (
    WeightForecastModelMatrix,
    WeightForecastTemporalSplit,
    build_weight_forecast_model_matrix,
    split_weight_forecast_matrix,
)

USER_ID = UUID("11111111-1111-1111-1111-111111111111")
FIRST_DAY = date(2024, 1, 1)

BASE_ROW = DailyDatasetRow(
    user_id=USER_ID,
    record_date=FIRST_DAY,
    weight_kg=None,
    weight_measurement_count=0,
    has_weight_measurement=False,
    calories_kcal=None,
    protein_g=None,
    carbohydrates_g=None,
    fat_g=None,
    water_ml=None,
    steps=None,
    active_minutes=None,
    sleep_minutes=None,
    stress_level=None,
    has_health_record=False,
)


def make_row(
    record_date: date = FIRST_DAY,
    **changes: object,
) -> DailyDatasetRow:
    return replace(
        BASE_ROW,
        record_date=record_date,
        **changes,
    )


def make_calendar(length: int) -> list[DailyDatasetRow]:
    return [
        make_row(
            FIRST_DAY + timedelta(days=offset),
            weight_kg=Decimal(70 + offset),
            weight_measurement_count=1,
            has_weight_measurement=True,
        )
        for offset in range(length)
    ]


def build_matrix(
    *,
    length: int = 30,
    horizon_days: int = 3,
) -> WeightForecastModelMatrix:
    dataset = build_weight_forecast_dataset(
        make_calendar(length),
        user_id=USER_ID,
        horizon_days=horizon_days,
    )

    return build_weight_forecast_model_matrix(
        dataset,
    )


def split_matrix(
    matrix: WeightForecastModelMatrix,
) -> WeightForecastTemporalSplit:
    return split_weight_forecast_matrix(
        matrix,
        validation_start_date=(FIRST_DAY + timedelta(days=10)),
        test_start_date=(FIRST_DAY + timedelta(days=20)),
    )


def feature_offsets(
    matrix: WeightForecastModelMatrix,
) -> list[int]:
    return [(sample.feature_date - FIRST_DAY).days for sample in matrix.samples]


def test_split_accepts_empty_matrix() -> None:
    empty_matrix = build_weight_forecast_model_matrix([])

    result = split_matrix(
        empty_matrix,
    )

    assert isinstance(
        result,
        WeightForecastTemporalSplit,
    )
    assert result.train.features.shape == (0, 92)
    assert result.validation.features.shape == (0, 92)
    assert result.test.features.shape == (0, 92)
    assert result.train.targets.shape == (0,)
    assert result.validation.targets.shape == (0,)
    assert result.test.targets.shape == (0,)
    assert result.purged_samples == ()


def test_split_creates_exact_horizon_aware_partitions() -> None:
    result = split_matrix(
        build_matrix(),
    )

    assert feature_offsets(result.train) == list(range(0, 7))
    assert feature_offsets(result.validation) == list(range(10, 17))
    assert feature_offsets(result.test) == list(range(20, 27))
    assert [(sample.feature_date - FIRST_DAY).days for sample in result.purged_samples] == [
        7,
        8,
        9,
        17,
        18,
        19,
    ]


def test_training_targets_end_before_validation() -> None:
    result = split_matrix(
        build_matrix(),
    )

    assert all(sample.target_date < result.validation_start_date for sample in result.train.samples)


def test_validation_features_start_at_validation_boundary() -> None:
    result = split_matrix(
        build_matrix(),
    )

    assert all(
        sample.feature_date >= result.validation_start_date for sample in result.validation.samples
    )


def test_validation_targets_end_before_test() -> None:
    result = split_matrix(
        build_matrix(),
    )

    assert all(sample.target_date < result.test_start_date for sample in result.validation.samples)


def test_test_features_start_at_test_boundary() -> None:
    result = split_matrix(
        build_matrix(),
    )

    assert all(sample.feature_date >= result.test_start_date for sample in result.test.samples)


def test_targets_equal_to_boundary_are_purged() -> None:
    result = split_matrix(
        build_matrix(),
    )
    validation_boundary_sample = next(
        sample
        for sample in result.purged_samples
        if sample.target_date == result.validation_start_date
    )
    test_boundary_sample = next(
        sample for sample in result.purged_samples if sample.target_date == result.test_start_date
    )

    assert validation_boundary_sample.feature_date < (result.validation_start_date)
    assert (
        result.validation_start_date <= test_boundary_sample.feature_date < result.test_start_date
    )


def test_every_input_sample_is_partitioned_or_purged() -> None:
    matrix = build_matrix()
    result = split_matrix(matrix)

    accounted_count = (
        len(result.train.samples)
        + len(result.validation.samples)
        + len(result.test.samples)
        + len(result.purged_samples)
    )

    assert accounted_count == len(matrix.samples)


def test_partitions_preserve_schema_and_dtype() -> None:
    matrix = build_matrix()
    result = split_matrix(matrix)

    for partition in (
        result.train,
        result.validation,
        result.test,
    ):
        assert partition.feature_names == matrix.feature_names
        assert partition.features.shape[1] == 92
        assert partition.features.dtype == np.float64
        assert partition.targets.dtype == np.float64


def test_partitions_are_read_only() -> None:
    result = split_matrix(
        build_matrix(),
    )

    for partition in (
        result.train,
        result.validation,
        result.test,
    ):
        assert partition.features.flags.writeable is False
        assert partition.targets.flags.writeable is False

    with pytest.raises(
        ValueError,
        match="read-only",
    ):
        result.train.features[0, 0] = 100

    with pytest.raises(
        ValueError,
        match="read-only",
    ):
        result.train.targets[0] = 100


def test_split_does_not_modify_source_matrix() -> None:
    matrix = build_matrix()
    original_features = matrix.features.copy()
    original_targets = matrix.targets.copy()
    original_samples = matrix.samples

    split_matrix(matrix)

    np.testing.assert_array_equal(
        matrix.features,
        original_features,
    )
    np.testing.assert_array_equal(
        matrix.targets,
        original_targets,
    )
    assert matrix.samples == original_samples


def test_split_sorts_shuffled_matrix_and_keeps_rows_aligned() -> None:
    matrix = build_matrix()
    shuffled = WeightForecastModelMatrix(
        feature_names=matrix.feature_names,
        features=matrix.features[::-1].copy(),
        targets=matrix.targets[::-1].copy(),
        samples=tuple(reversed(matrix.samples)),
    )

    result = split_matrix(shuffled)
    weight_index = matrix.feature_names.index("weight_current_kg")

    for partition in (
        result.train,
        result.validation,
        result.test,
    ):
        offsets = feature_offsets(partition)
        weights = partition.features[
            :,
            weight_index,
        ].tolist()

        assert offsets == sorted(offsets)
        assert weights == [float(70 + offset) for offset in offsets]


def test_missing_feature_values_are_allowed() -> None:
    matrix = build_matrix()
    assert np.isnan(matrix.features).any()

    result = split_matrix(matrix)

    assert np.isnan(result.train.features).any()


def test_split_handles_multiple_horizons_independently() -> None:
    rows = make_calendar(12)
    one_day_dataset = build_weight_forecast_dataset(
        rows,
        user_id=USER_ID,
        horizon_days=1,
    )
    three_day_dataset = build_weight_forecast_dataset(
        rows,
        user_id=USER_ID,
        horizon_days=3,
    )
    matrix = build_weight_forecast_model_matrix(
        [
            *one_day_dataset,
            *three_day_dataset,
        ]
    )

    result = split_weight_forecast_matrix(
        matrix,
        validation_start_date=(FIRST_DAY + timedelta(days=5)),
        test_start_date=(FIRST_DAY + timedelta(days=9)),
    )
    purged_keys = {
        (
            sample.feature_date,
            sample.horizon_days,
        )
        for sample in result.purged_samples
    }

    assert (
        FIRST_DAY + timedelta(days=4),
        1,
    ) in purged_keys
    assert (
        FIRST_DAY + timedelta(days=4),
        3,
    ) in purged_keys
    assert (
        FIRST_DAY + timedelta(days=6),
        3,
    ) in purged_keys

    assert all(sample.target_date < result.validation_start_date for sample in result.train.samples)
    assert all(sample.target_date < result.test_start_date for sample in result.validation.samples)


def test_split_metadata_is_immutable_and_uses_slots() -> None:
    result = split_matrix(
        build_matrix(),
    )

    assert not hasattr(result, "__dict__")

    with pytest.raises(FrozenInstanceError):
        result.test_start_date = date(2025, 1, 1)


@pytest.mark.parametrize(
    "field_name",
    [
        "validation_start_date",
        "test_start_date",
    ],
)
def test_split_rejects_datetime_boundary(
    field_name: str,
) -> None:
    arguments = {
        "validation_start_date": date(2024, 2, 1),
        "test_start_date": date(2024, 3, 1),
    }
    arguments[field_name] = datetime(2024, 2, 1)

    with pytest.raises(
        TypeError,
        match=f"{field_name} must be a date",
    ):
        split_weight_forecast_matrix(
            build_matrix(),
            **arguments,
        )


@pytest.mark.parametrize(
    (
        "validation_start_date",
        "test_start_date",
    ),
    [
        (
            date(2024, 2, 1),
            date(2024, 2, 1),
        ),
        (
            date(2024, 3, 1),
            date(2024, 2, 1),
        ),
    ],
)
def test_split_rejects_invalid_boundary_order(
    validation_start_date: date,
    test_start_date: date,
) -> None:
    with pytest.raises(
        ValueError,
        match="Validation must start before",
    ):
        split_weight_forecast_matrix(
            build_matrix(),
            validation_start_date=validation_start_date,
            test_start_date=test_start_date,
        )


def test_split_rejects_non_matrix_object() -> None:
    with pytest.raises(
        TypeError,
        match="WeightForecastModelMatrix",
    ):
        split_weight_forecast_matrix(
            object(),
            validation_start_date=date(2024, 2, 1),
            test_start_date=date(2024, 3, 1),
        )


def test_split_rejects_unlabeled_matrix() -> None:
    rows = [
        make_row(
            FIRST_DAY,
            weight_kg=Decimal("70"),
            weight_measurement_count=1,
            has_weight_measurement=True,
        ),
        make_row(
            FIRST_DAY + timedelta(days=1),
        ),
    ]
    dataset = build_weight_forecast_dataset(
        rows,
        user_id=USER_ID,
        horizon_days=1,
    )
    matrix = build_weight_forecast_model_matrix(
        dataset,
        include_unlabeled=True,
    )

    with pytest.raises(
        ValueError,
        match="finite labeled targets",
    ):
        split_weight_forecast_matrix(
            matrix,
            validation_start_date=date(2024, 2, 1),
            test_start_date=date(2024, 3, 1),
        )


def test_split_rejects_invalid_array_shapes() -> None:
    matrix = build_matrix(
        length=5,
        horizon_days=1,
    )
    invalid_matrices = (
        (
            replace(
                matrix,
                features=matrix.features[0],
            ),
            "two-dimensional",
        ),
        (
            replace(
                matrix,
                targets=matrix.targets.reshape(-1, 1),
            ),
            "one-dimensional",
        ),
        (
            replace(
                matrix,
                features=matrix.features[:, :-1],
            ),
            "columns are inconsistent",
        ),
        (
            replace(
                matrix,
                targets=matrix.targets[:-1],
            ),
            "different lengths",
        ),
        (
            replace(
                matrix,
                samples=matrix.samples[:-1],
            ),
            "different lengths",
        ),
    )

    for invalid_matrix, message in invalid_matrices:
        with pytest.raises(
            ValueError,
            match=message,
        ):
            split_matrix(
                invalid_matrix,
            )


def test_split_rejects_non_float64_arrays() -> None:
    matrix = build_matrix(
        length=5,
        horizon_days=1,
    )
    invalid_matrices = (
        (
            replace(
                matrix,
                features=matrix.features.astype(np.float32),
            ),
            "Feature matrix must use float64",
        ),
        (
            replace(
                matrix,
                targets=matrix.targets.astype(np.float32),
            ),
            "Target vector must use float64",
        ),
    )

    for invalid_matrix, message in invalid_matrices:
        with pytest.raises(
            TypeError,
            match=message,
        ):
            split_matrix(
                invalid_matrix,
            )


def test_split_rejects_duplicate_feature_names() -> None:
    matrix = build_matrix(
        length=5,
        horizon_days=1,
    )
    duplicate_names = (
        matrix.feature_names[0],
        matrix.feature_names[0],
        *matrix.feature_names[2:],
    )

    with pytest.raises(
        ValueError,
        match="Feature names must be unique",
    ):
        split_matrix(
            replace(
                matrix,
                feature_names=duplicate_names,
            )
        )


def test_split_rejects_infinite_feature() -> None:
    matrix = build_matrix(
        length=5,
        horizon_days=1,
    )
    invalid_features = matrix.features.copy()
    invalid_features[0, 0] = np.inf

    with pytest.raises(
        ValueError,
        match="cannot contain infinite",
    ):
        split_matrix(
            replace(
                matrix,
                features=invalid_features,
            )
        )


@pytest.mark.parametrize(
    "invalid_target",
    [
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_split_rejects_non_finite_target(
    invalid_target: float,
) -> None:
    matrix = build_matrix(
        length=5,
        horizon_days=1,
    )
    invalid_targets = matrix.targets.copy()
    invalid_targets[0] = invalid_target

    with pytest.raises(
        ValueError,
        match="finite labeled targets",
    ):
        split_matrix(
            replace(
                matrix,
                targets=invalid_targets,
            )
        )


def test_split_rejects_non_sample_metadata() -> None:
    matrix = build_matrix(
        length=2,
        horizon_days=1,
    )

    with pytest.raises(
        TypeError,
        match="ForecastMatrixSample",
    ):
        split_matrix(
            replace(
                matrix,
                samples=(object(),),
            )
        )


@pytest.mark.parametrize(
    (
        "changes",
        "expected_error",
        "message",
    ),
    [
        (
            {
                "feature_date": datetime(2024, 1, 1),
            },
            TypeError,
            "feature dates must be dates",
        ),
        (
            {
                "target_date": datetime(2024, 1, 2),
            },
            TypeError,
            "target dates must be dates",
        ),
        (
            {
                "horizon_days": True,
            },
            TypeError,
            "horizons must be integers",
        ),
        (
            {
                "horizon_days": 0,
            },
            ValueError,
            "horizons must be positive",
        ),
        (
            {
                "target_date": FIRST_DAY + timedelta(days=2),
            },
            ValueError,
            "does not match its horizon",
        ),
        (
            {
                "has_target_measurement": 1,
            },
            TypeError,
            "indicator must be boolean",
        ),
        (
            {
                "has_target_measurement": False,
            },
            ValueError,
            "requires labeled samples",
        ),
        (
            {
                "target_measurement_count": True,
            },
            TypeError,
            "count must be an integer",
        ),
        (
            {
                "target_measurement_count": 0,
            },
            ValueError,
            "count must be positive",
        ),
    ],
)
def test_split_rejects_invalid_sample(
    changes: dict[str, object],
    expected_error: type[Exception],
    message: str,
) -> None:
    matrix = build_matrix(
        length=2,
        horizon_days=1,
    )
    invalid_sample = replace(
        matrix.samples[0],
        **changes,
    )

    with pytest.raises(
        expected_error,
        match=message,
    ):
        split_matrix(
            replace(
                matrix,
                samples=(invalid_sample,),
            )
        )


def test_split_rejects_sample_calendar_overflow() -> None:
    matrix = build_matrix(
        length=2,
        horizon_days=1,
    )
    invalid_sample = replace(
        matrix.samples[0],
        feature_date=date.max,
        target_date=date.max,
    )

    with pytest.raises(
        ValueError,
        match="exceeds the supported calendar",
    ):
        split_matrix(
            replace(
                matrix,
                samples=(invalid_sample,),
            )
        )


def test_split_rejects_duplicate_samples() -> None:
    matrix = build_matrix(
        length=2,
        horizon_days=1,
    )
    duplicate_features = np.repeat(
        matrix.features,
        repeats=2,
        axis=0,
    )
    duplicate_targets = np.repeat(
        matrix.targets,
        repeats=2,
    )
    sample = matrix.samples[0]

    with pytest.raises(
        ValueError,
        match="Duplicate temporal split sample",
    ):
        split_matrix(
            replace(
                matrix,
                features=duplicate_features,
                targets=duplicate_targets,
                samples=(
                    sample,
                    sample,
                ),
            )
        )
