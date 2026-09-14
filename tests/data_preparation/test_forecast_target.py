from dataclasses import FrozenInstanceError, replace
from datetime import date, datetime, timedelta
from decimal import Decimal
from uuid import UUID

import pytest

from weight_dynamics.data_preparation import (
    DailyDatasetRow,
    WeightForecastTargetRow,
    build_weight_forecast_targets,
)

USER_ID = UUID("11111111-1111-1111-1111-111111111111")
OTHER_USER_ID = UUID("22222222-2222-2222-2222-222222222222")
FIRST_DAY = date(2024, 1, 1)

BASE_ROW = DailyDatasetRow(
    user_id=USER_ID,
    record_date=FIRST_DAY,
    weight_kg=Decimal("70.00"),
    weight_measurement_count=1,
    has_weight_measurement=True,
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
            weight_kg=Decimal("70") + Decimal(offset) / Decimal("10"),
        )
        for offset in range(length)
    ]


def test_build_returns_empty_targets_for_empty_dataset() -> None:
    assert (
        build_weight_forecast_targets(
            [],
            user_id=USER_ID,
            horizon_days=7,
        )
        == []
    )


def test_build_returns_empty_targets_when_horizon_exceeds_calendar() -> None:
    assert (
        build_weight_forecast_targets(
            make_calendar(3),
            user_id=USER_ID,
            horizon_days=7,
        )
        == []
    )


def test_build_associates_exact_future_calendar_date() -> None:
    result = build_weight_forecast_targets(
        make_calendar(3),
        user_id=USER_ID,
        horizon_days=2,
    )

    assert result == [
        WeightForecastTargetRow(
            user_id=USER_ID,
            feature_date=FIRST_DAY,
            target_date=FIRST_DAY + timedelta(days=2),
            horizon_days=2,
            target_weight_kg=Decimal("70.2"),
            target_measurement_count=1,
            has_target_measurement=True,
        )
    ]


def test_build_orders_targets_by_feature_date() -> None:
    rows = list(reversed(make_calendar(4)))

    result = build_weight_forecast_targets(
        rows,
        user_id=USER_ID,
        horizon_days=1,
    )

    assert [row.feature_date for row in result] == [
        FIRST_DAY,
        FIRST_DAY + timedelta(days=1),
        FIRST_DAY + timedelta(days=2),
    ]


@pytest.mark.parametrize(
    "horizon_days",
    [1, 2, 4],
)
def test_build_supports_configurable_horizons(
    horizon_days: int,
) -> None:
    rows = make_calendar(5)

    result = build_weight_forecast_targets(
        rows,
        user_id=USER_ID,
        horizon_days=horizon_days,
    )

    assert len(result) == 5 - horizon_days
    assert all(
        target.target_date - target.feature_date == timedelta(days=horizon_days)
        for target in result
    )


def test_build_preserves_missing_target_measurement() -> None:
    rows = make_calendar(3)
    rows[1] = make_row(
        FIRST_DAY + timedelta(days=1),
        weight_kg=None,
        weight_measurement_count=0,
        has_weight_measurement=False,
    )

    result = build_weight_forecast_targets(
        rows,
        user_id=USER_ID,
        horizon_days=1,
    )

    assert result[0].target_weight_kg is None
    assert result[0].target_measurement_count == 0
    assert result[0].has_target_measurement is False
    assert result[1].target_weight_kg == Decimal("70.2")


def test_missing_feature_day_weight_does_not_remove_future_target() -> None:
    rows = make_calendar(2)
    rows[0] = make_row(
        FIRST_DAY,
        weight_kg=None,
        weight_measurement_count=0,
        has_weight_measurement=False,
    )

    result = build_weight_forecast_targets(
        rows,
        user_id=USER_ID,
        horizon_days=1,
    )

    assert len(result) == 1
    assert result[0].feature_date == FIRST_DAY
    assert result[0].target_weight_kg == Decimal("70.1")


def test_build_accepts_generator() -> None:
    rows = (row for row in make_calendar(3))

    result = build_weight_forecast_targets(
        rows,
        user_id=USER_ID,
        horizon_days=1,
    )

    assert len(result) == 2


def test_build_does_not_modify_input_list() -> None:
    rows = list(reversed(make_calendar(3)))
    original_rows = list(rows)

    build_weight_forecast_targets(
        rows,
        user_id=USER_ID,
        horizon_days=1,
    )

    assert rows == original_rows


def test_adding_later_day_does_not_change_existing_targets() -> None:
    initial_result = build_weight_forecast_targets(
        make_calendar(3),
        user_id=USER_ID,
        horizon_days=1,
    )
    extended_result = build_weight_forecast_targets(
        make_calendar(4),
        user_id=USER_ID,
        horizon_days=1,
    )

    assert extended_result[: len(initial_result)] == initial_result


def test_target_rows_are_immutable() -> None:
    target = build_weight_forecast_targets(
        make_calendar(2),
        user_id=USER_ID,
        horizon_days=1,
    )[0]

    with pytest.raises(FrozenInstanceError):
        target.target_weight_kg = Decimal("80")


def test_target_rows_use_slots() -> None:
    target = build_weight_forecast_targets(
        make_calendar(2),
        user_id=USER_ID,
        horizon_days=1,
    )[0]

    assert not hasattr(target, "__dict__")


def test_build_handles_last_supported_calendar_date() -> None:
    result = build_weight_forecast_targets(
        [make_row(date.max)],
        user_id=USER_ID,
        horizon_days=1,
    )

    assert result == []


def test_build_rejects_row_from_another_user() -> None:
    with pytest.raises(
        ValueError,
        match="All dataset rows must belong",
    ):
        build_weight_forecast_targets(
            [
                make_row(
                    user_id=OTHER_USER_ID,
                )
            ],
            user_id=USER_ID,
            horizon_days=1,
        )


def test_build_rejects_duplicate_dates() -> None:
    with pytest.raises(
        ValueError,
        match="Duplicate dataset row date",
    ):
        build_weight_forecast_targets(
            [
                make_row(),
                make_row(),
            ],
            user_id=USER_ID,
            horizon_days=1,
        )


def test_build_rejects_datetime_as_record_date() -> None:
    invalid_row = make_row(
        datetime(2024, 1, 1),
    )

    with pytest.raises(
        TypeError,
        match="Dataset row dates must be dates",
    ):
        build_weight_forecast_targets(
            [invalid_row],
            user_id=USER_ID,
            horizon_days=1,
        )


def test_build_rejects_incomplete_calendar() -> None:
    with pytest.raises(
        ValueError,
        match="complete daily calendar",
    ):
        build_weight_forecast_targets(
            [
                make_row(FIRST_DAY),
                make_row(FIRST_DAY + timedelta(days=2)),
            ],
            user_id=USER_ID,
            horizon_days=1,
        )


@pytest.mark.parametrize(
    "horizon_days",
    [
        True,
        1.0,
        Decimal("1"),
        "7",
        None,
    ],
)
def test_build_rejects_non_integer_horizon(
    horizon_days: object,
) -> None:
    with pytest.raises(
        TypeError,
        match="horizon must be an integer",
    ):
        build_weight_forecast_targets(
            [],
            user_id=USER_ID,
            horizon_days=horizon_days,
        )


@pytest.mark.parametrize(
    "horizon_days",
    [0, -1],
)
def test_build_rejects_non_positive_horizon(
    horizon_days: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="greater than zero",
    ):
        build_weight_forecast_targets(
            [],
            user_id=USER_ID,
            horizon_days=horizon_days,
        )


@pytest.mark.parametrize(
    "measurement_count",
    [
        True,
        1.5,
        Decimal("1"),
    ],
)
def test_build_rejects_non_integer_measurement_count(
    measurement_count: object,
) -> None:
    invalid_row = make_row(
        weight_measurement_count=measurement_count,
    )

    with pytest.raises(
        TypeError,
        match="count must be an integer",
    ):
        build_weight_forecast_targets(
            [invalid_row],
            user_id=USER_ID,
            horizon_days=1,
        )


def test_build_rejects_negative_measurement_count() -> None:
    invalid_row = make_row(
        weight_kg=None,
        weight_measurement_count=-1,
        has_weight_measurement=False,
    )

    with pytest.raises(
        ValueError,
        match="count must not be negative",
    ):
        build_weight_forecast_targets(
            [invalid_row],
            user_id=USER_ID,
            horizon_days=1,
        )


@pytest.mark.parametrize(
    "indicator",
    [
        0,
        1,
        None,
    ],
)
def test_build_rejects_non_boolean_weight_indicator(
    indicator: object,
) -> None:
    invalid_row = make_row(
        has_weight_measurement=indicator,
    )

    with pytest.raises(
        TypeError,
        match="indicator must be a boolean",
    ):
        build_weight_forecast_targets(
            [invalid_row],
            user_id=USER_ID,
            horizon_days=1,
        )


def test_build_rejects_non_decimal_weight() -> None:
    invalid_row = make_row(
        weight_kg=70.0,
    )

    with pytest.raises(
        TypeError,
        match="Daily weight must be a Decimal",
    ):
        build_weight_forecast_targets(
            [invalid_row],
            user_id=USER_ID,
            horizon_days=1,
        )


@pytest.mark.parametrize(
    "weight_kg",
    [
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal("19.99"),
        Decimal("500.01"),
    ],
)
def test_build_rejects_invalid_daily_weight(
    weight_kg: Decimal,
) -> None:
    invalid_row = make_row(
        weight_kg=weight_kg,
    )

    with pytest.raises(
        ValueError,
        match="finite and between 20 and 500",
    ):
        build_weight_forecast_targets(
            [invalid_row],
            user_id=USER_ID,
            horizon_days=1,
        )


@pytest.mark.parametrize(
    (
        "weight_kg",
        "measurement_count",
        "indicator",
    ),
    [
        (None, 0, True),
        (None, 1, False),
        (Decimal("70"), 0, True),
        (Decimal("70"), 1, False),
    ],
)
def test_build_rejects_inconsistent_weight_fields(
    weight_kg: Decimal | None,
    measurement_count: int,
    indicator: bool,
) -> None:
    invalid_row = make_row(
        weight_kg=weight_kg,
        weight_measurement_count=measurement_count,
        has_weight_measurement=indicator,
    )

    with pytest.raises(
        ValueError,
        match="weight fields are inconsistent",
    ):
        build_weight_forecast_targets(
            [invalid_row],
            user_id=USER_ID,
            horizon_days=1,
        )
