from dataclasses import FrozenInstanceError
from datetime import date, datetime
from decimal import Decimal
from uuid import UUID

import pytest

from weight_dynamics.data_preparation import (
    DailyDatasetRow,
    DailyHealthRow,
    DailyWeightRow,
    build_daily_dataset,
)

USER_ID = UUID("11111111-1111-1111-1111-111111111111")
OTHER_USER_ID = UUID("22222222-2222-2222-2222-222222222222")
FIRST_DAY = date(2024, 1, 1)
SECOND_DAY = date(2024, 1, 2)


def make_weight_row(
    record_date: date,
    *,
    user_id: UUID = USER_ID,
    weight_kg: Decimal | None = Decimal("70.25"),
    measurement_count: int = 1,
) -> DailyWeightRow:
    return DailyWeightRow(
        user_id=user_id,
        record_date=record_date,
        weight_kg=weight_kg,
        measurement_count=measurement_count,
    )


def make_health_row(
    record_date: date,
    *,
    user_id: UUID = USER_ID,
    steps: int | None = None,
    has_record: bool = False,
) -> DailyHealthRow:
    return DailyHealthRow(
        user_id=user_id,
        record_date=record_date,
        steps=steps,
        has_record=has_record,
    )


def test_build_returns_empty_dataset_for_two_empty_series() -> None:
    assert (
        build_daily_dataset(
            [],
            [],
            user_id=USER_ID,
        )
        == []
    )


def test_build_aligns_rows_and_orders_result_by_date() -> None:
    weight_rows = [
        make_weight_row(
            SECOND_DAY,
            weight_kg=Decimal("70.50"),
            measurement_count=2,
        ),
        make_weight_row(
            FIRST_DAY,
            weight_kg=Decimal("71.00"),
        ),
    ]
    health_rows = [
        DailyHealthRow(
            user_id=USER_ID,
            record_date=SECOND_DAY,
            calories_kcal=Decimal("2100"),
            protein_g=Decimal("120"),
            carbohydrates_g=Decimal("250"),
            fat_g=Decimal("70"),
            water_ml=2200,
            steps=9000,
            active_minutes=45,
            sleep_minutes=480,
            stress_level=2,
            has_record=True,
        ),
        make_health_row(FIRST_DAY),
    ]

    result = build_daily_dataset(
        weight_rows,
        health_rows,
        user_id=USER_ID,
    )

    assert [row.record_date for row in result] == [
        FIRST_DAY,
        SECOND_DAY,
    ]
    assert result[0] == DailyDatasetRow(
        user_id=USER_ID,
        record_date=FIRST_DAY,
        weight_kg=Decimal("71.00"),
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
    assert result[1] == DailyDatasetRow(
        user_id=USER_ID,
        record_date=SECOND_DAY,
        weight_kg=Decimal("70.50"),
        weight_measurement_count=2,
        has_weight_measurement=True,
        calories_kcal=Decimal("2100"),
        protein_g=Decimal("120"),
        carbohydrates_g=Decimal("250"),
        fat_g=Decimal("70"),
        water_ml=2200,
        steps=9000,
        active_minutes=45,
        sleep_minutes=480,
        stress_level=2,
        has_health_record=True,
    )


def test_build_preserves_missing_weight_and_real_health_zeros() -> None:
    result = build_daily_dataset(
        [
            make_weight_row(
                FIRST_DAY,
                weight_kg=None,
                measurement_count=0,
            )
        ],
        [
            DailyHealthRow(
                user_id=USER_ID,
                record_date=FIRST_DAY,
                water_ml=0,
                steps=0,
                active_minutes=0,
                has_record=True,
            )
        ],
        user_id=USER_ID,
    )

    assert result[0].weight_kg is None
    assert result[0].weight_measurement_count == 0
    assert result[0].has_weight_measurement is False
    assert result[0].water_ml == 0
    assert result[0].steps == 0
    assert result[0].active_minutes == 0
    assert result[0].has_health_record is True


def test_build_preserves_weight_when_health_record_is_missing() -> None:
    result = build_daily_dataset(
        [make_weight_row(FIRST_DAY)],
        [make_health_row(FIRST_DAY)],
        user_id=USER_ID,
    )

    assert result[0].weight_kg == Decimal("70.25")
    assert result[0].has_weight_measurement is True
    assert result[0].steps is None
    assert result[0].has_health_record is False


def test_build_accepts_generators() -> None:
    weight_rows = (make_weight_row(record_date) for record_date in (FIRST_DAY, SECOND_DAY))
    health_rows = (make_health_row(record_date) for record_date in (FIRST_DAY, SECOND_DAY))

    result = build_daily_dataset(
        weight_rows,
        health_rows,
        user_id=USER_ID,
    )

    assert len(result) == 2


def test_build_does_not_modify_input_lists() -> None:
    weight_rows = [
        make_weight_row(SECOND_DAY),
        make_weight_row(FIRST_DAY),
    ]
    health_rows = [
        make_health_row(SECOND_DAY),
        make_health_row(FIRST_DAY),
    ]
    original_weight_rows = list(weight_rows)
    original_health_rows = list(health_rows)

    build_daily_dataset(
        weight_rows,
        health_rows,
        user_id=USER_ID,
    )

    assert weight_rows == original_weight_rows
    assert health_rows == original_health_rows


def test_dataset_rows_are_immutable() -> None:
    row = build_daily_dataset(
        [make_weight_row(FIRST_DAY)],
        [make_health_row(FIRST_DAY)],
        user_id=USER_ID,
    )[0]

    with pytest.raises(FrozenInstanceError):
        row.steps = 100


def test_dataset_rows_use_slots() -> None:
    row = build_daily_dataset(
        [make_weight_row(FIRST_DAY)],
        [make_health_row(FIRST_DAY)],
        user_id=USER_ID,
    )[0]

    assert not hasattr(row, "__dict__")


def test_build_rejects_weight_row_from_another_user() -> None:
    with pytest.raises(
        ValueError,
        match="All weight rows must belong",
    ):
        build_daily_dataset(
            [
                make_weight_row(
                    FIRST_DAY,
                    user_id=OTHER_USER_ID,
                )
            ],
            [make_health_row(FIRST_DAY)],
            user_id=USER_ID,
        )


def test_build_rejects_health_row_from_another_user() -> None:
    with pytest.raises(
        ValueError,
        match="All health rows must belong",
    ):
        build_daily_dataset(
            [make_weight_row(FIRST_DAY)],
            [
                make_health_row(
                    FIRST_DAY,
                    user_id=OTHER_USER_ID,
                )
            ],
            user_id=USER_ID,
        )


def test_build_rejects_duplicate_weight_dates() -> None:
    with pytest.raises(
        ValueError,
        match="Duplicate weight row date",
    ):
        build_daily_dataset(
            [
                make_weight_row(FIRST_DAY),
                make_weight_row(FIRST_DAY),
            ],
            [make_health_row(FIRST_DAY)],
            user_id=USER_ID,
        )


def test_build_rejects_duplicate_health_dates() -> None:
    with pytest.raises(
        ValueError,
        match="Duplicate health row date",
    ):
        build_daily_dataset(
            [make_weight_row(FIRST_DAY)],
            [
                make_health_row(FIRST_DAY),
                make_health_row(FIRST_DAY),
            ],
            user_id=USER_ID,
        )


@pytest.mark.parametrize(
    ("weight_dates", "health_dates"),
    [
        ([FIRST_DAY], []),
        ([], [FIRST_DAY]),
        ([FIRST_DAY, SECOND_DAY], [FIRST_DAY]),
    ],
)
def test_build_rejects_different_calendars(
    weight_dates: list[date],
    health_dates: list[date],
) -> None:
    with pytest.raises(
        ValueError,
        match="identical calendar dates",
    ):
        build_daily_dataset(
            [make_weight_row(record_date) for record_date in weight_dates],
            [make_health_row(record_date) for record_date in health_dates],
            user_id=USER_ID,
        )


def test_build_rejects_datetime_as_weight_row_date() -> None:
    invalid_row = DailyWeightRow(
        user_id=USER_ID,
        record_date=datetime(2024, 1, 1),
        weight_kg=Decimal("70"),
        measurement_count=1,
    )

    with pytest.raises(
        TypeError,
        match="Weight row dates must be dates",
    ):
        build_daily_dataset(
            [invalid_row],
            [make_health_row(FIRST_DAY)],
            user_id=USER_ID,
        )


def test_build_rejects_datetime_as_health_row_date() -> None:
    invalid_row = DailyHealthRow(
        user_id=USER_ID,
        record_date=datetime(2024, 1, 1),
        steps=1000,
        has_record=True,
    )

    with pytest.raises(
        TypeError,
        match="Health row dates must be dates",
    ):
        build_daily_dataset(
            [make_weight_row(FIRST_DAY)],
            [invalid_row],
            user_id=USER_ID,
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
    invalid_row = DailyWeightRow(
        user_id=USER_ID,
        record_date=FIRST_DAY,
        weight_kg=Decimal("70"),
        measurement_count=measurement_count,
    )

    with pytest.raises(
        TypeError,
        match="count must be an integer",
    ):
        build_daily_dataset(
            [invalid_row],
            [make_health_row(FIRST_DAY)],
            user_id=USER_ID,
        )


def test_build_rejects_negative_measurement_count() -> None:
    invalid_row = make_weight_row(
        FIRST_DAY,
        weight_kg=None,
        measurement_count=-1,
    )

    with pytest.raises(
        ValueError,
        match="count must not be negative",
    ):
        build_daily_dataset(
            [invalid_row],
            [make_health_row(FIRST_DAY)],
            user_id=USER_ID,
        )


def test_build_rejects_non_decimal_weight() -> None:
    invalid_row = DailyWeightRow(
        user_id=USER_ID,
        record_date=FIRST_DAY,
        weight_kg=70.0,
        measurement_count=1,
    )

    with pytest.raises(
        TypeError,
        match="Daily weight must be a Decimal",
    ):
        build_daily_dataset(
            [invalid_row],
            [make_health_row(FIRST_DAY)],
            user_id=USER_ID,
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
    invalid_row = make_weight_row(
        FIRST_DAY,
        weight_kg=weight_kg,
    )

    with pytest.raises(
        ValueError,
        match="finite and between 20 and 500",
    ):
        build_daily_dataset(
            [invalid_row],
            [make_health_row(FIRST_DAY)],
            user_id=USER_ID,
        )


@pytest.mark.parametrize(
    ("weight_kg", "measurement_count"),
    [
        (None, 1),
        (Decimal("70"), 0),
    ],
)
def test_build_rejects_inconsistent_weight_state(
    weight_kg: Decimal | None,
    measurement_count: int,
) -> None:
    invalid_row = make_weight_row(
        FIRST_DAY,
        weight_kg=weight_kg,
        measurement_count=measurement_count,
    )

    with pytest.raises(
        ValueError,
        match="weight and measurement count are inconsistent",
    ):
        build_daily_dataset(
            [invalid_row],
            [make_health_row(FIRST_DAY)],
            user_id=USER_ID,
        )


@pytest.mark.parametrize(
    "has_record",
    [
        0,
        1,
        None,
    ],
)
def test_build_rejects_non_boolean_health_indicator(
    has_record: object,
) -> None:
    invalid_row = DailyHealthRow(
        user_id=USER_ID,
        record_date=FIRST_DAY,
        steps=1000,
        has_record=has_record,
    )

    with pytest.raises(
        TypeError,
        match="indicator must be a boolean",
    ):
        build_daily_dataset(
            [make_weight_row(FIRST_DAY)],
            [invalid_row],
            user_id=USER_ID,
        )


@pytest.mark.parametrize(
    ("steps", "has_record"),
    [
        (1000, False),
        (None, True),
    ],
)
def test_build_rejects_inconsistent_health_state(
    steps: int | None,
    has_record: bool,
) -> None:
    invalid_row = make_health_row(
        FIRST_DAY,
        steps=steps,
        has_record=has_record,
    )

    with pytest.raises(
        ValueError,
        match="observations and record indicator are inconsistent",
    ):
        build_daily_dataset(
            [make_weight_row(FIRST_DAY)],
            [invalid_row],
            user_id=USER_ID,
        )
