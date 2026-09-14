from dataclasses import FrozenInstanceError, replace
from datetime import date, timedelta
from decimal import Decimal
from uuid import UUID

import pytest

from weight_dynamics.data_preparation import (
    DailyDatasetRow,
    WeightForecastDatasetRow,
    build_weight_forecast_dataset,
    build_weight_forecast_targets,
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
            steps=offset,
            has_health_record=True,
        )
        for offset in range(length)
    ]


def test_build_returns_empty_dataset_for_empty_calendar() -> None:
    assert (
        build_weight_forecast_dataset(
            [],
            user_id=USER_ID,
            horizon_days=7,
        )
        == []
    )


def test_build_combines_features_and_future_target() -> None:
    rows = [
        make_row(
            FIRST_DAY,
            weight_kg=Decimal("70"),
            weight_measurement_count=1,
            has_weight_measurement=True,
            steps=1000,
            has_health_record=True,
        ),
        make_row(
            FIRST_DAY + timedelta(days=1),
        ),
        make_row(
            FIRST_DAY + timedelta(days=2),
            weight_kg=Decimal("69"),
            weight_measurement_count=1,
            has_weight_measurement=True,
            protein_g=Decimal("100"),
            has_health_record=True,
        ),
    ]

    result = build_weight_forecast_dataset(
        rows,
        user_id=USER_ID,
        horizon_days=2,
    )
    example = result[0]

    assert isinstance(example, WeightForecastDatasetRow)
    assert example.user_id == USER_ID
    assert example.feature_date == FIRST_DAY
    assert example.target_date == FIRST_DAY + timedelta(days=2)
    assert example.horizon_days == 2

    assert example.weight_features.user_id == USER_ID
    assert example.weight_features.feature_date == FIRST_DAY
    assert example.weight_features.current_weight_kg == Decimal("70")
    assert example.weight_features.latest_weight_kg == Decimal("70")

    assert example.health_features.user_id == USER_ID
    assert example.health_features.feature_date == FIRST_DAY
    assert example.health_features.steps == 1000
    assert example.health_features.window_7d.steps.mean == Decimal("1000")

    assert example.target_weight_kg == Decimal("69")
    assert example.target_measurement_count == 1
    assert example.has_target_measurement is True


def test_dataset_metadata_matches_target_builder() -> None:
    rows = make_calendar(8)

    targets = build_weight_forecast_targets(
        rows,
        user_id=USER_ID,
        horizon_days=3,
    )
    dataset = build_weight_forecast_dataset(
        rows,
        user_id=USER_ID,
        horizon_days=3,
    )

    assert len(dataset) == len(targets)

    for example, target in zip(
        dataset,
        targets,
        strict=True,
    ):
        assert example.user_id == target.user_id
        assert example.feature_date == target.feature_date
        assert example.target_date == target.target_date
        assert example.horizon_days == target.horizon_days
        assert example.target_weight_kg == target.target_weight_kg
        assert example.target_measurement_count == target.target_measurement_count
        assert example.has_target_measurement == target.has_target_measurement


def test_build_preserves_missing_target_measurement() -> None:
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
        ),
    ]

    example = build_weight_forecast_dataset(
        rows,
        user_id=USER_ID,
        horizon_days=2,
    )[0]

    assert example.target_date == FIRST_DAY + timedelta(days=2)
    assert example.target_weight_kg is None
    assert example.target_measurement_count == 0
    assert example.has_target_measurement is False


def test_build_orders_examples_by_feature_date() -> None:
    rows = list(reversed(make_calendar(8)))

    result = build_weight_forecast_dataset(
        rows,
        user_id=USER_ID,
        horizon_days=2,
    )
    feature_dates = [example.feature_date for example in result]

    assert feature_dates == sorted(feature_dates)
    assert feature_dates[0] == FIRST_DAY


def test_build_aligns_nested_feature_identities() -> None:
    result = build_weight_forecast_dataset(
        make_calendar(6),
        user_id=USER_ID,
        horizon_days=2,
    )

    for example in result:
        assert example.weight_features.user_id == example.user_id
        assert example.health_features.user_id == example.user_id
        assert example.weight_features.feature_date == example.feature_date
        assert example.health_features.feature_date == example.feature_date


def test_build_preserves_partial_health_record() -> None:
    rows = [
        make_row(
            FIRST_DAY,
            weight_kg=Decimal("70"),
            weight_measurement_count=1,
            has_weight_measurement=True,
            protein_g=Decimal("100"),
            has_health_record=True,
        ),
        make_row(
            FIRST_DAY + timedelta(days=1),
        ),
        make_row(
            FIRST_DAY + timedelta(days=2),
            weight_kg=Decimal("69"),
            weight_measurement_count=1,
            has_weight_measurement=True,
        ),
    ]

    example = build_weight_forecast_dataset(
        rows,
        user_id=USER_ID,
        horizon_days=2,
    )[0]

    assert example.health_features.protein_g == Decimal("100")
    assert example.health_features.steps is None
    assert example.health_features.has_current_health_record is True
    assert example.health_features.window_7d.protein_g.observed_days == 1
    assert example.health_features.window_7d.steps.observed_days == 0


def test_build_preserves_real_zero_health_values() -> None:
    rows = [
        make_row(
            FIRST_DAY,
            weight_kg=Decimal("70"),
            weight_measurement_count=1,
            has_weight_measurement=True,
            steps=0,
            active_minutes=0,
            has_health_record=True,
        ),
        make_row(
            FIRST_DAY + timedelta(days=1),
            weight_kg=Decimal("69"),
            weight_measurement_count=1,
            has_weight_measurement=True,
        ),
    ]

    example = build_weight_forecast_dataset(
        rows,
        user_id=USER_ID,
        horizon_days=1,
    )[0]

    assert example.health_features.steps == 0
    assert example.health_features.active_minutes == 0
    assert example.health_features.window_7d.steps.mean == Decimal("0")
    assert example.health_features.window_7d.active_minutes.mean == Decimal("0")


def test_build_accepts_generator() -> None:
    rows = (row for row in make_calendar(6))

    result = build_weight_forecast_dataset(
        rows,
        user_id=USER_ID,
        horizon_days=2,
    )

    assert result


def test_build_does_not_modify_input_list() -> None:
    rows = list(reversed(make_calendar(6)))
    original_rows = list(rows)

    build_weight_forecast_dataset(
        rows,
        user_id=USER_ID,
        horizon_days=2,
    )

    assert rows == original_rows


def test_future_rows_do_not_change_existing_examples() -> None:
    initial_rows = make_calendar(6)
    extended_rows = make_calendar(9)

    initial_result = build_weight_forecast_dataset(
        initial_rows,
        user_id=USER_ID,
        horizon_days=2,
    )
    extended_result = build_weight_forecast_dataset(
        extended_rows,
        user_id=USER_ID,
        horizon_days=2,
    )
    initial_last_date = initial_rows[-1].record_date
    extended_by_date = {example.feature_date: example for example in extended_result}

    stable_examples = [
        example for example in initial_result if example.target_date <= initial_last_date
    ]

    assert stable_examples

    for example in stable_examples:
        assert extended_by_date[example.feature_date] == example


def test_dataset_rows_are_immutable() -> None:
    example = build_weight_forecast_dataset(
        make_calendar(3),
        user_id=USER_ID,
        horizon_days=1,
    )[0]

    with pytest.raises(FrozenInstanceError):
        example.horizon_days = 7


def test_dataset_rows_use_slots() -> None:
    example = build_weight_forecast_dataset(
        make_calendar(3),
        user_id=USER_ID,
        horizon_days=1,
    )[0]

    assert not hasattr(example, "__dict__")


def test_build_rejects_row_from_another_user() -> None:
    invalid_row = make_row(
        user_id=OTHER_USER_ID,
    )

    with pytest.raises(
        ValueError,
        match="All dataset rows must belong",
    ):
        build_weight_forecast_dataset(
            [invalid_row],
            user_id=USER_ID,
            horizon_days=1,
        )


def test_build_rejects_duplicate_dates() -> None:
    with pytest.raises(
        ValueError,
        match="Duplicate dataset row date",
    ):
        build_weight_forecast_dataset(
            [
                make_row(FIRST_DAY),
                make_row(FIRST_DAY),
            ],
            user_id=USER_ID,
            horizon_days=1,
        )


def test_build_rejects_incomplete_calendar() -> None:
    with pytest.raises(
        ValueError,
        match="complete daily calendar",
    ):
        build_weight_forecast_dataset(
            [
                make_row(FIRST_DAY),
                make_row(
                    FIRST_DAY + timedelta(days=2),
                ),
            ],
            user_id=USER_ID,
            horizon_days=1,
        )


def test_build_rejects_inconsistent_health_state() -> None:
    invalid_row = make_row(
        steps=1000,
        has_health_record=False,
    )

    with pytest.raises(
        ValueError,
        match="observations and record indicator are inconsistent",
    ):
        build_weight_forecast_dataset(
            [invalid_row],
            user_id=USER_ID,
            horizon_days=1,
        )


@pytest.mark.parametrize(
    "horizon_days",
    [
        0,
        -1,
    ],
)
def test_build_rejects_non_positive_horizon(
    horizon_days: int,
) -> None:
    with pytest.raises(ValueError):
        build_weight_forecast_dataset(
            make_calendar(3),
            user_id=USER_ID,
            horizon_days=horizon_days,
        )


@pytest.mark.parametrize(
    "horizon_days",
    [
        True,
        1.0,
        None,
    ],
)
def test_build_rejects_non_integer_horizon(
    horizon_days: object,
) -> None:
    with pytest.raises(TypeError):
        build_weight_forecast_dataset(
            make_calendar(3),
            user_id=USER_ID,
            horizon_days=horizon_days,
        )
