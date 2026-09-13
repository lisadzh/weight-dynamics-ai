from datetime import date, datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

import pytest

from weight_dynamics.data_preparation import (
    DailyHealthObservation,
    DailyHealthRow,
    build_daily_health_series,
)

USER_ID = UUID("11111111-1111-4111-8111-111111111111")
OTHER_USER_ID = UUID("22222222-2222-4222-8222-222222222222")


def observation(
    record_date: date,
    *,
    user_id: UUID = USER_ID,
    **values: Any,
) -> DailyHealthObservation:
    """Build a valid observation with steps as its default value."""

    payload: dict[str, Any] = {
        "user_id": user_id,
        "record_date": record_date,
        "steps": 5000,
    }
    payload.update(values)

    return DailyHealthObservation(**payload)


def test_builds_sorted_calendar_and_preserves_gaps() -> None:
    observations = [
        observation(date(2024, 1, 4), steps=8000),
        observation(date(2024, 1, 2), steps=6000),
    ]
    original = observations.copy()

    rows = build_daily_health_series(
        observations,
        user_id=USER_ID,
        date_from=date(2024, 1, 1),
        date_to=date(2024, 1, 5),
    )

    assert rows == [
        DailyHealthRow(USER_ID, date(2024, 1, 1)),
        DailyHealthRow(
            USER_ID,
            date(2024, 1, 2),
            steps=6000,
            has_record=True,
        ),
        DailyHealthRow(USER_ID, date(2024, 1, 3)),
        DailyHealthRow(
            USER_ID,
            date(2024, 1, 4),
            steps=8000,
            has_record=True,
        ),
        DailyHealthRow(USER_ID, date(2024, 1, 5)),
    ]
    assert observations == original


def test_preserves_zero_values_as_observations() -> None:
    rows = build_daily_health_series(
        [
            observation(
                date(2024, 1, 2),
                calories_kcal=Decimal("0"),
                water_ml=0,
                steps=0,
                active_minutes=0,
                sleep_minutes=0,
            )
        ],
        user_id=USER_ID,
        date_from=date(2024, 1, 2),
        date_to=date(2024, 1, 2),
    )

    assert rows[0].has_record is True
    assert rows[0].calories_kcal == Decimal("0")
    assert rows[0].water_ml == 0
    assert rows[0].steps == 0


def test_preserves_all_supported_observation_fields() -> None:
    rows = build_daily_health_series(
        [
            observation(
                date(2024, 1, 2),
                calories_kcal=Decimal("2100.50"),
                protein_g=Decimal("120.25"),
                carbohydrates_g=Decimal("230.75"),
                fat_g=Decimal("70.50"),
                water_ml=2200,
                steps=8500,
                active_minutes=45,
                sleep_minutes=480,
                stress_level=2,
            )
        ],
        user_id=USER_ID,
        date_from=date(2024, 1, 2),
        date_to=date(2024, 1, 2),
    )

    row = rows[0]

    assert row.calories_kcal == Decimal("2100.50")
    assert row.protein_g == Decimal("120.25")
    assert row.carbohydrates_g == Decimal("230.75")
    assert row.fat_g == Decimal("70.50")
    assert row.water_ml == 2200
    assert row.steps == 8500
    assert row.active_minutes == 45
    assert row.sleep_minutes == 480
    assert row.stress_level == 2
    assert row.has_record is True


def test_empty_input_preserves_calendar_including_leap_day() -> None:
    rows = build_daily_health_series(
        [],
        user_id=USER_ID,
        date_from=date(2024, 2, 28),
        date_to=date(2024, 3, 1),
    )

    assert [row.record_date for row in rows] == [
        date(2024, 2, 28),
        date(2024, 2, 29),
        date(2024, 3, 1),
    ]
    assert all(not row.has_record for row in rows)


def test_filters_with_inclusive_date_boundaries() -> None:
    rows = build_daily_health_series(
        [
            observation(date(2024, 1, 1), steps=1000),
            observation(date(2024, 1, 2), steps=2000),
            observation(date(2024, 1, 3), steps=3000),
        ],
        user_id=USER_ID,
        date_from=date(2024, 1, 2),
        date_to=date(2024, 1, 2),
    )

    assert rows == [
        DailyHealthRow(
            USER_ID,
            date(2024, 1, 2),
            steps=2000,
            has_record=True,
        )
    ]


def test_rejects_duplicate_dates_in_selected_range() -> None:
    with pytest.raises(ValueError, match="Duplicate daily health record date"):
        build_daily_health_series(
            [
                observation(date(2024, 1, 2), steps=1000),
                observation(date(2024, 1, 2), steps=2000),
            ],
            user_id=USER_ID,
            date_from=date(2024, 1, 2),
            date_to=date(2024, 1, 2),
        )


def test_rejects_mixed_users_even_outside_selected_dates() -> None:
    with pytest.raises(ValueError, match="requested user"):
        build_daily_health_series(
            [
                observation(
                    date(2020, 1, 1),
                    user_id=OTHER_USER_ID,
                )
            ],
            user_id=USER_ID,
            date_from=date(2024, 1, 1),
            date_to=date(2024, 1, 2),
        )


def test_rejects_reversed_date_range() -> None:
    with pytest.raises(ValueError, match="date_from must not be after date_to"):
        build_daily_health_series(
            [],
            user_id=USER_ID,
            date_from=date(2024, 1, 3),
            date_to=date(2024, 1, 2),
        )


@pytest.mark.parametrize(
    ("date_from", "date_to"),
    [
        (
            datetime(2024, 1, 1),
            date(2024, 1, 2),
        ),
        (
            date(2024, 1, 1),
            datetime(2024, 1, 2),
        ),
    ],
)
def test_rejects_datetime_as_date_boundary(
    date_from: date,
    date_to: date,
) -> None:
    with pytest.raises(TypeError, match="boundaries must be dates"):
        build_daily_health_series(
            [],
            user_id=USER_ID,
            date_from=date_from,
            date_to=date_to,
        )


def test_observation_rejects_datetime_as_record_date() -> None:
    with pytest.raises(TypeError, match="must be a date"):
        observation(datetime(2024, 1, 2))


def test_observation_requires_at_least_one_value() -> None:
    with pytest.raises(ValueError, match="At least one health observation"):
        observation(
            date(2024, 1, 2),
            steps=None,
        )


@pytest.mark.parametrize(
    ("field_name", "value", "error_type"),
    [
        ("calories_kcal", Decimal("-0.01"), ValueError),
        ("calories_kcal", Decimal("20000.01"), ValueError),
        ("protein_g", Decimal("2000.01"), ValueError),
        ("carbohydrates_g", Decimal("-0.01"), ValueError),
        ("fat_g", Decimal("NaN"), ValueError),
        ("fat_g", Decimal("Infinity"), ValueError),
        ("calories_kcal", 1000.0, TypeError),
    ],
)
def test_rejects_invalid_decimal_observations(
    field_name: str,
    value: object,
    error_type: type[Exception],
) -> None:
    with pytest.raises(error_type):
        observation(
            date(2024, 1, 2),
            **{field_name: value},
        )


@pytest.mark.parametrize(
    ("field_name", "value", "error_type"),
    [
        ("water_ml", -1, ValueError),
        ("water_ml", 20001, ValueError),
        ("steps", -1, ValueError),
        ("steps", 200001, ValueError),
        ("active_minutes", 1441, ValueError),
        ("sleep_minutes", 1441, ValueError),
        ("stress_level", 0, ValueError),
        ("stress_level", 6, ValueError),
        ("steps", True, TypeError),
        ("water_ml", Decimal("1000"), TypeError),
    ],
)
def test_rejects_invalid_integer_observations(
    field_name: str,
    value: object,
    error_type: type[Exception],
) -> None:
    with pytest.raises(error_type):
        observation(
            date(2024, 1, 2),
            **{field_name: value},
        )


def test_accepts_generator_input() -> None:
    observations = (
        observation(
            date(2024, 1, day),
            steps=day * 1000,
        )
        for day in (1, 2)
    )

    rows = build_daily_health_series(
        observations,
        user_id=USER_ID,
        date_from=date(2024, 1, 1),
        date_to=date(2024, 1, 2),
    )

    assert [row.steps for row in rows] == [1000, 2000]


def test_later_observations_do_not_change_earlier_rows() -> None:
    arguments = {
        "user_id": USER_ID,
        "date_from": date(2024, 1, 1),
        "date_to": date(2024, 1, 3),
    }
    earlier = observation(date(2024, 1, 1), steps=5000)

    without_later = build_daily_health_series(
        [earlier],
        **arguments,
    )
    with_later = build_daily_health_series(
        [
            earlier,
            observation(date(2024, 1, 3), steps=9000),
        ],
        **arguments,
    )

    assert without_later[:2] == with_later[:2]
    assert with_later[1].has_record is False


def test_supports_last_calendar_date() -> None:
    rows = build_daily_health_series(
        [],
        user_id=USER_ID,
        date_from=date.max,
        date_to=date.max,
    )

    assert rows == [
        DailyHealthRow(
            user_id=USER_ID,
            record_date=date.max,
        )
    ]
