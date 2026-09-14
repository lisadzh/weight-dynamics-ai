from dataclasses import FrozenInstanceError, replace
from datetime import date, datetime, timedelta
from decimal import Decimal
from math import cos, sin, tau
from uuid import UUID

import numpy as np
import pytest

from weight_dynamics.data_preparation import (
    DailyDatasetRow,
    WeightForecastDatasetRow,
    build_weight_forecast_dataset,
)
from weight_dynamics.modeling import (
    WEIGHT_FORECAST_FEATURE_NAMES,
    ForecastMatrixSample,
    WeightForecastModelMatrix,
    build_weight_forecast_model_matrix,
)

USER_ID = UUID("11111111-1111-1111-1111-111111111111")
OTHER_USER_ID = UUID("22222222-2222-2222-2222-222222222222")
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
            calories_kcal=Decimal(2000 + offset),
            protein_g=Decimal(100 + offset),
            carbohydrates_g=Decimal(200 + offset),
            fat_g=Decimal(70 + offset),
            water_ml=2000 + offset,
            steps=1000 + offset,
            active_minutes=30 + offset,
            sleep_minutes=450 + offset,
            stress_level=(offset % 5) + 1,
            has_health_record=True,
        )
        for offset in range(length)
    ]


def build_examples(
    rows: list[DailyDatasetRow],
    *,
    horizon_days: int = 1,
) -> list[WeightForecastDatasetRow]:
    return build_weight_forecast_dataset(
        rows,
        user_id=USER_ID,
        horizon_days=horizon_days,
    )


def make_valid_example() -> WeightForecastDatasetRow:
    return build_examples(
        make_calendar(3),
    )[0]


def feature_map(
    matrix: WeightForecastModelMatrix,
    row_index: int = 0,
) -> dict[str, float]:
    return dict(
        zip(
            matrix.feature_names,
            matrix.features[row_index],
            strict=True,
        )
    )


def test_feature_schema_has_stable_unique_names() -> None:
    assert len(WEIGHT_FORECAST_FEATURE_NAMES) == 92
    assert len(set(WEIGHT_FORECAST_FEATURE_NAMES)) == 92
    assert WEIGHT_FORECAST_FEATURE_NAMES[:9] == (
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
    assert WEIGHT_FORECAST_FEATURE_NAMES[-1] == "health_window_28d_stress_level_observed_days"


def test_empty_matrix_preserves_two_dimensional_shape() -> None:
    matrix = build_weight_forecast_model_matrix([])

    assert isinstance(matrix, WeightForecastModelMatrix)
    assert matrix.feature_names == WEIGHT_FORECAST_FEATURE_NAMES
    assert matrix.features.shape == (0, 92)
    assert matrix.targets.shape == (0,)
    assert matrix.features.dtype == np.float64
    assert matrix.targets.dtype == np.float64
    assert matrix.samples == ()


def test_matrix_dimensions_match_labeled_examples() -> None:
    examples = build_examples(
        make_calendar(8),
        horizon_days=2,
    )

    matrix = build_weight_forecast_model_matrix(
        examples,
    )
    labeled_count = sum(example.has_target_measurement for example in examples)

    assert matrix.features.shape == (
        labeled_count,
        92,
    )
    assert matrix.targets.shape == (labeled_count,)
    assert len(matrix.samples) == labeled_count


def test_numeric_values_follow_feature_names() -> None:
    rows = [
        make_row(
            FIRST_DAY,
            weight_kg=Decimal("70"),
            weight_measurement_count=1,
            has_weight_measurement=True,
            calories_kcal=Decimal("2100"),
            protein_g=Decimal("101"),
            carbohydrates_g=Decimal("202"),
            fat_g=Decimal("73"),
            water_ml=2345,
            steps=6789,
            active_minutes=54,
            sleep_minutes=432,
            stress_level=3,
            has_health_record=True,
        ),
        make_row(
            FIRST_DAY + timedelta(days=1),
            weight_kg=Decimal("69"),
            weight_measurement_count=1,
            has_weight_measurement=True,
        ),
    ]

    matrix = build_weight_forecast_model_matrix(
        build_examples(rows),
    )
    values = feature_map(matrix)

    expected_weight_values = {
        "weight_current_kg": 70.0,
        "weight_current_measurement_count": 1.0,
        "weight_has_current_measurement": 1.0,
        "weight_latest_kg": 70.0,
        "weight_days_since_latest": 0.0,
        "weight_mean_7d_kg": 70.0,
        "weight_mean_14d_kg": 70.0,
        "weight_mean_28d_kg": 70.0,
        "weight_observed_days_7d": 1.0,
        "weight_observed_days_14d": 1.0,
        "weight_observed_days_28d": 1.0,
    }

    for name, expected in expected_weight_values.items():
        assert values[name] == expected

    for name in (
        "weight_lag_1d_kg",
        "weight_lag_7d_kg",
        "weight_lag_14d_kg",
        "weight_lag_28d_kg",
    ):
        assert np.isnan(values[name])

    expected_health_values = {
        "calories_kcal": 2100.0,
        "protein_g": 101.0,
        "carbohydrates_g": 202.0,
        "fat_g": 73.0,
        "water_ml": 2345.0,
        "steps": 6789.0,
        "active_minutes": 54.0,
        "sleep_minutes": 432.0,
        "stress_level": 3.0,
    }

    for metric_name, expected in expected_health_values.items():
        assert values[f"health_current_{metric_name}"] == expected

    assert values["health_has_current_record"] == 1.0
    assert values["health_days_since_latest_record"] == 0.0

    for window_days in (7, 14, 28):
        prefix = f"health_window_{window_days}d"
        assert values[f"{prefix}_record_days"] == 1.0

        for metric_name, expected in expected_health_values.items():
            assert values[f"{prefix}_{metric_name}_mean"] == expected
            assert values[f"{prefix}_{metric_name}_observed_days"] == 1.0


def test_long_history_lags_and_windows_keep_correct_columns() -> None:
    matrix = build_weight_forecast_model_matrix(
        build_examples(
            make_calendar(30),
        )
    )
    row_index = next(
        index
        for index, sample in enumerate(matrix.samples)
        if sample.feature_date == FIRST_DAY + timedelta(days=28)
    )
    values = feature_map(
        matrix,
        row_index,
    )

    assert values["weight_current_kg"] == 98.0
    assert values["weight_lag_1d_kg"] == 97.0
    assert values["weight_lag_7d_kg"] == 91.0
    assert values["weight_lag_14d_kg"] == 84.0
    assert values["weight_lag_28d_kg"] == 70.0
    assert values["weight_mean_7d_kg"] == 95.0
    assert values["weight_mean_14d_kg"] == 91.5
    assert values["weight_mean_28d_kg"] == 84.5

    assert values["health_window_7d_steps_mean"] == 1025.0
    assert values["health_window_14d_steps_mean"] == 1021.5
    assert values["health_window_28d_steps_mean"] == 1014.5
    assert values["health_window_7d_steps_observed_days"] == 7.0
    assert values["health_window_14d_steps_observed_days"] == 14.0
    assert values["health_window_28d_steps_observed_days"] == 28.0


def test_missing_feature_values_become_nan() -> None:
    rows = [
        make_row(FIRST_DAY),
        make_row(
            FIRST_DAY + timedelta(days=1),
            weight_kg=Decimal("70"),
            weight_measurement_count=1,
            has_weight_measurement=True,
        ),
    ]

    matrix = build_weight_forecast_model_matrix(
        build_examples(rows),
    )
    values = feature_map(matrix)

    assert np.isnan(values["weight_current_kg"])
    assert values["weight_current_measurement_count"] == 0.0
    assert values["weight_has_current_measurement"] == 0.0
    assert np.isnan(values["weight_latest_kg"])
    assert np.isnan(values["weight_days_since_latest"])
    assert np.isnan(values["weight_mean_7d_kg"])
    assert values["weight_observed_days_7d"] == 0.0

    assert np.isnan(values["health_current_steps"])
    assert values["health_has_current_record"] == 0.0
    assert np.isnan(values["health_days_since_latest_record"])
    assert np.isnan(values["health_window_7d_steps_mean"])
    assert values["health_window_7d_steps_observed_days"] == 0.0


def test_real_zero_values_do_not_become_nan() -> None:
    rows = [
        make_row(
            FIRST_DAY,
            calories_kcal=Decimal("0"),
            water_ml=0,
            steps=0,
            active_minutes=0,
            has_health_record=True,
        ),
        make_row(
            FIRST_DAY + timedelta(days=1),
            weight_kg=Decimal("70"),
            weight_measurement_count=1,
            has_weight_measurement=True,
        ),
    ]

    matrix = build_weight_forecast_model_matrix(
        build_examples(rows),
    )
    values = feature_map(matrix)

    assert values["health_current_calories_kcal"] == 0.0
    assert values["health_current_water_ml"] == 0.0
    assert values["health_current_steps"] == 0.0
    assert values["health_current_active_minutes"] == 0.0
    assert not np.isnan(values["health_current_steps"])


def test_calendar_features_use_cyclic_encoding() -> None:
    matrix = build_weight_forecast_model_matrix(
        build_examples(
            make_calendar(2),
        )
    )
    values = feature_map(matrix)
    target_year_angle = tau / 366

    assert values["forecast_horizon_days"] == 1.0
    assert values["feature_weekday_sin"] == pytest.approx(0.0)
    assert values["feature_weekday_cos"] == pytest.approx(1.0)
    assert values["feature_year_day_sin"] == pytest.approx(0.0)
    assert values["feature_year_day_cos"] == pytest.approx(1.0)

    assert values["target_weekday_sin"] == pytest.approx(sin(tau / 7))
    assert values["target_weekday_cos"] == pytest.approx(cos(tau / 7))
    assert values["target_year_day_sin"] == pytest.approx(sin(target_year_angle))
    assert values["target_year_day_cos"] == pytest.approx(cos(target_year_angle))


def test_decimal_targets_become_float64() -> None:
    matrix = build_weight_forecast_model_matrix(
        build_examples(
            make_calendar(4),
        )
    )

    assert matrix.targets.dtype == np.float64
    np.testing.assert_array_equal(
        matrix.targets,
        np.array(
            [
                71.0,
                72.0,
                73.0,
            ],
            dtype=np.float64,
        ),
    )


def test_unlabeled_examples_are_excluded_by_default() -> None:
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
        make_row(
            FIRST_DAY + timedelta(days=2),
            weight_kg=Decimal("72"),
            weight_measurement_count=1,
            has_weight_measurement=True,
        ),
    ]
    examples = build_examples(rows)

    matrix = build_weight_forecast_model_matrix(
        examples,
    )

    assert len(examples) == 2
    assert matrix.features.shape == (1, 92)
    assert matrix.targets.tolist() == [72.0]
    assert matrix.samples[0].feature_date == (FIRST_DAY + timedelta(days=1))


def test_unlabeled_examples_can_be_included_explicitly() -> None:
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
        make_row(
            FIRST_DAY + timedelta(days=2),
            weight_kg=Decimal("72"),
            weight_measurement_count=1,
            has_weight_measurement=True,
        ),
    ]

    matrix = build_weight_forecast_model_matrix(
        build_examples(rows),
        include_unlabeled=True,
    )

    assert matrix.features.shape == (2, 92)
    assert np.isnan(matrix.targets[0])
    assert matrix.targets[1] == 72.0
    assert matrix.samples[0].has_target_measurement is False
    assert matrix.samples[1].has_target_measurement is True


def test_build_orders_samples_without_modifying_input() -> None:
    examples = list(
        reversed(
            build_examples(
                make_calendar(6),
            )
        )
    )
    original_examples = list(examples)

    matrix = build_weight_forecast_model_matrix(example for example in examples)

    assert examples == original_examples
    assert [sample.feature_date for sample in matrix.samples] == sorted(
        sample.feature_date for sample in matrix.samples
    )


def test_same_date_with_different_horizons_is_supported() -> None:
    rows = make_calendar(5)
    one_day_example = build_examples(
        rows,
        horizon_days=1,
    )[0]
    two_day_example = build_examples(
        rows,
        horizon_days=2,
    )[0]

    matrix = build_weight_forecast_model_matrix(
        [
            two_day_example,
            one_day_example,
        ]
    )
    horizon_index = matrix.feature_names.index("forecast_horizon_days")

    assert matrix.features.shape == (2, 92)
    assert matrix.features[:, horizon_index].tolist() == [
        1.0,
        2.0,
    ]
    assert [sample.horizon_days for sample in matrix.samples] == [
        1,
        2,
    ]


def test_target_weight_is_not_part_of_features() -> None:
    example = make_valid_example()
    changed_target = replace(
        example,
        target_weight_kg=Decimal("123.45"),
    )

    original_matrix = build_weight_forecast_model_matrix([example])
    changed_matrix = build_weight_forecast_model_matrix([changed_target])

    np.testing.assert_array_equal(
        original_matrix.features,
        changed_matrix.features,
    )
    assert original_matrix.targets[0] != changed_matrix.targets[0]


def test_target_measurement_count_is_metadata_not_feature() -> None:
    example = make_valid_example()
    changed_count = replace(
        example,
        target_measurement_count=2,
    )

    original_matrix = build_weight_forecast_model_matrix([example])
    changed_matrix = build_weight_forecast_model_matrix([changed_count])

    np.testing.assert_array_equal(
        original_matrix.features,
        changed_matrix.features,
    )
    assert original_matrix.samples[0].target_measurement_count == 1
    assert changed_matrix.samples[0].target_measurement_count == 2


def test_matrix_arrays_are_read_only() -> None:
    matrix = build_weight_forecast_model_matrix([make_valid_example()])

    assert matrix.features.flags.writeable is False
    assert matrix.targets.flags.writeable is False

    with pytest.raises(
        ValueError,
        match="read-only",
    ):
        matrix.features[0, 0] = 100

    with pytest.raises(
        ValueError,
        match="read-only",
    ):
        matrix.targets[0] = 100


def test_matrix_and_sample_metadata_are_immutable() -> None:
    matrix = build_weight_forecast_model_matrix([make_valid_example()])
    sample = matrix.samples[0]

    assert isinstance(
        sample,
        ForecastMatrixSample,
    )

    with pytest.raises(FrozenInstanceError):
        matrix.feature_names = ()

    with pytest.raises(FrozenInstanceError):
        sample.horizon_days = 7


def test_matrix_and_sample_metadata_use_slots() -> None:
    matrix = build_weight_forecast_model_matrix([make_valid_example()])

    assert not hasattr(matrix, "__dict__")
    assert not hasattr(
        matrix.samples[0],
        "__dict__",
    )


def test_build_rejects_duplicate_samples() -> None:
    example = make_valid_example()

    with pytest.raises(
        ValueError,
        match="Duplicate forecast matrix sample",
    ):
        build_weight_forecast_model_matrix(
            [
                example,
                example,
            ]
        )


def test_build_rejects_non_dataset_row() -> None:
    with pytest.raises(
        TypeError,
        match="WeightForecastDatasetRow",
    ):
        build_weight_forecast_model_matrix(
            [object()],
        )


@pytest.mark.parametrize(
    "include_unlabeled",
    [
        0,
        1,
        None,
    ],
)
def test_build_rejects_non_boolean_include_option(
    include_unlabeled: object,
) -> None:
    with pytest.raises(
        TypeError,
        match="include_unlabeled",
    ):
        build_weight_forecast_model_matrix(
            [],
            include_unlabeled=include_unlabeled,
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
            "Feature dates",
        ),
        (
            {
                "target_date": datetime(2024, 1, 2),
            },
            TypeError,
            "Target dates",
        ),
        (
            {
                "horizon_days": True,
            },
            TypeError,
            "Forecast horizon must be an integer",
        ),
        (
            {
                "horizon_days": 0,
            },
            ValueError,
            "Forecast horizon must be positive",
        ),
        (
            {
                "target_date": FIRST_DAY + timedelta(days=2),
            },
            ValueError,
            "does not match the forecast horizon",
        ),
        (
            {
                "user_id": OTHER_USER_ID,
            },
            ValueError,
            "identities are inconsistent",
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
                "target_measurement_count": True,
            },
            TypeError,
            "count must be an integer",
        ),
        (
            {
                "target_measurement_count": -1,
            },
            ValueError,
            "cannot be negative",
        ),
        (
            {
                "target_weight_kg": 70.0,
            },
            TypeError,
            "Target weight must be a Decimal",
        ),
        (
            {
                "target_weight_kg": Decimal("NaN"),
            },
            ValueError,
            "Target weight must be finite",
        ),
        (
            {
                "has_target_measurement": False,
                "target_measurement_count": 0,
            },
            ValueError,
            "Target value and measurement indicator",
        ),
        (
            {
                "target_weight_kg": None,
                "has_target_measurement": False,
            },
            ValueError,
            "Target count and measurement indicator",
        ),
    ],
)
def test_build_rejects_invalid_sample_metadata(
    changes: dict[str, object],
    expected_error: type[Exception],
    message: str,
) -> None:
    invalid_example = replace(
        make_valid_example(),
        **changes,
    )

    with pytest.raises(
        expected_error,
        match=message,
    ):
        build_weight_forecast_model_matrix(
            [invalid_example],
        )


def test_build_rejects_calendar_overflow() -> None:
    invalid_example = replace(
        make_valid_example(),
        feature_date=date.max,
        target_date=date.max,
        horizon_days=1,
    )

    with pytest.raises(
        ValueError,
        match="exceeds the supported calendar",
    ):
        build_weight_forecast_model_matrix(
            [invalid_example],
        )
