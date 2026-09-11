from datetime import UTC, date, datetime
from decimal import ROUND_DOWN, Decimal, localcontext
from uuid import UUID
from zoneinfo import ZoneInfo

import pytest

from weight_dynamics.data_preparation import (
    DailyWeightRow,
    WeightObservation,
    build_daily_weight_series,
)

USER_ID = UUID("11111111-1111-4111-8111-111111111111")
OTHER_USER_ID = UUID("22222222-2222-4222-8222-222222222222")


def observation(timestamp: str, weight: str = "80.00") -> WeightObservation:
    return WeightObservation(
        user_id=USER_ID,
        measured_at=datetime.fromisoformat(timestamp),
        weight_kg=Decimal(weight),
    )


def test_builds_sorted_calendar_and_preserves_internal_and_edge_gaps() -> None:
    measurements = [
        observation("2024-01-04T10:00:00+00:00", "79.00"),
        observation("2024-01-02T10:00:00+00:00", "80.00"),
    ]
    original = measurements.copy()

    rows = build_daily_weight_series(
        measurements,
        user_id=USER_ID,
        date_from=date(2024, 1, 1),
        date_to=date(2024, 1, 5),
        timezone_name="UTC",
    )

    assert rows == [
        DailyWeightRow(USER_ID, date(2024, 1, 1), None, 0),
        DailyWeightRow(USER_ID, date(2024, 1, 2), Decimal("80.00"), 1),
        DailyWeightRow(USER_ID, date(2024, 1, 3), None, 0),
        DailyWeightRow(USER_ID, date(2024, 1, 4), Decimal("79.00"), 1),
        DailyWeightRow(USER_ID, date(2024, 1, 5), None, 0),
    ]
    assert measurements == original


def test_averages_same_day_without_rounding_to_two_decimal_places() -> None:
    rows = build_daily_weight_series(
        [
            observation("2024-01-02T18:00:00+00:00", "80.01"),
            observation("2024-01-02T08:00:00+00:00", "80.00"),
        ],
        user_id=USER_ID,
        date_from=date(2024, 1, 2),
        date_to=date(2024, 1, 2),
        timezone_name="UTC",
    )

    assert rows == [DailyWeightRow(USER_ID, date(2024, 1, 2), Decimal("80.005"), 2)]


def test_empty_input_returns_missing_days_including_leap_day() -> None:
    rows = build_daily_weight_series(
        [],
        user_id=USER_ID,
        date_from=date(2024, 2, 28),
        date_to=date(2024, 3, 1),
        timezone_name="UTC",
    )

    assert [row.record_date for row in rows] == [
        date(2024, 2, 28),
        date(2024, 2, 29),
        date(2024, 3, 1),
    ]
    assert all(row.weight_kg is None and row.measurement_count == 0 for row in rows)


@pytest.mark.parametrize(
    ("timezone_name", "timestamp", "expected_date"),
    [
        ("Europe/Kyiv", "2024-01-01T22:30:00+00:00", date(2024, 1, 2)),
        ("America/New_York", "2024-01-02T01:00:00+00:00", date(2024, 1, 1)),
    ],
)
def test_uses_user_local_date_instead_of_utc_date(
    timezone_name: str, timestamp: str, expected_date: date
) -> None:
    rows = build_daily_weight_series(
        [observation(timestamp)],
        user_id=USER_ID,
        date_from=expected_date,
        date_to=expected_date,
        timezone_name=timezone_name,
    )

    assert rows == [DailyWeightRow(USER_ID, expected_date, Decimal("80.00"), 1)]


def test_filters_with_inclusive_local_date_boundaries() -> None:
    rows = build_daily_weight_series(
        [
            observation("2024-01-01T21:59:59+00:00", "100"),
            observation("2024-01-01T22:00:00+00:00", "80"),
            observation("2024-01-02T21:59:59+00:00", "82"),
            observation("2024-01-02T22:00:00+00:00", "100"),
        ],
        user_id=USER_ID,
        date_from=date(2024, 1, 2),
        date_to=date(2024, 1, 2),
        timezone_name="Europe/Kyiv",
    )

    assert rows == [DailyWeightRow(USER_ID, date(2024, 1, 2), Decimal("81"), 2)]


def test_dst_spring_transition_preserves_calendar_days() -> None:
    rows = build_daily_weight_series(
        [
            observation("2024-03-30T22:30:00+00:00", "80"),
            observation("2024-03-31T01:30:00+00:00", "82"),
            observation("2024-03-31T21:30:00+00:00", "79"),
        ],
        user_id=USER_ID,
        date_from=date(2024, 3, 31),
        date_to=date(2024, 4, 1),
        timezone_name="Europe/Kyiv",
    )

    assert rows == [
        DailyWeightRow(USER_ID, date(2024, 3, 31), Decimal("81"), 2),
        DailyWeightRow(USER_ID, date(2024, 4, 1), Decimal("79"), 1),
    ]


def test_dst_repeated_local_hour_contains_two_distinct_instants() -> None:
    zone = ZoneInfo("Europe/Kyiv")
    rows = build_daily_weight_series(
        [
            WeightObservation(
                USER_ID, datetime(2024, 10, 27, 3, 30, tzinfo=zone, fold=0), Decimal("80")
            ),
            WeightObservation(
                USER_ID, datetime(2024, 10, 27, 3, 30, tzinfo=zone, fold=1), Decimal("82")
            ),
        ],
        user_id=USER_ID,
        date_from=date(2024, 10, 27),
        date_to=date(2024, 10, 27),
        timezone_name="Europe/Kyiv",
    )

    assert rows == [DailyWeightRow(USER_ID, date(2024, 10, 27), Decimal("81"), 2)]


def test_rejects_duplicate_instants_expressed_with_different_offsets() -> None:
    with pytest.raises(ValueError, match="Duplicate measurement timestamp"):
        build_daily_weight_series(
            [
                observation("2024-01-02T08:00:00+00:00"),
                observation("2024-01-02T10:00:00+02:00"),
            ],
            user_id=USER_ID,
            date_from=date(2024, 1, 2),
            date_to=date(2024, 1, 2),
            timezone_name="UTC",
        )


def test_rejects_mixed_users_even_outside_selected_dates() -> None:
    with pytest.raises(ValueError, match="requested user"):
        build_daily_weight_series(
            [WeightObservation(OTHER_USER_ID, datetime(2020, 1, 1, tzinfo=UTC), Decimal("80"))],
            user_id=USER_ID,
            date_from=date(2024, 1, 2),
            date_to=date(2024, 1, 2),
            timezone_name="UTC",
        )


def test_rejects_reversed_date_range() -> None:
    with pytest.raises(ValueError, match="date_from must not be after date_to"):
        build_daily_weight_series(
            [],
            user_id=USER_ID,
            date_from=date(2024, 1, 3),
            date_to=date(2024, 1, 2),
            timezone_name="UTC",
        )


def test_rejects_datetime_as_date_boundary() -> None:
    with pytest.raises(TypeError, match="boundaries must be dates"):
        build_daily_weight_series(
            [],
            user_id=USER_ID,
            date_from=datetime(2024, 1, 2, tzinfo=UTC),
            date_to=date(2024, 1, 2),
            timezone_name="UTC",
        )


@pytest.mark.parametrize("timezone_name", ["Not/A_Timezone", "../UTC", ""])
def test_rejects_unavailable_or_invalid_timezone(timezone_name: str) -> None:
    with pytest.raises(ValueError, match="IANA timezone"):
        build_daily_weight_series(
            [],
            user_id=USER_ID,
            date_from=date(2024, 1, 2),
            date_to=date(2024, 1, 2),
            timezone_name=timezone_name,
        )


def test_rejects_naive_measurement_timestamp() -> None:
    with pytest.raises(ValueError, match="must include a timezone"):
        observation("2024-01-02T08:00:00")


@pytest.mark.parametrize("weight", ["19.99", "500.01", "NaN", "sNaN", "Infinity", "-Infinity"])
def test_rejects_invalid_weights(weight: str) -> None:
    with pytest.raises(ValueError, match="finite and between"):
        observation("2024-01-02T08:00:00+00:00", weight)


def test_rejects_float_input_to_prevent_implicit_binary_conversion() -> None:
    with pytest.raises(TypeError, match="Decimal"):
        WeightObservation(USER_ID, datetime(2024, 1, 2, tzinfo=UTC), 80.1)


@pytest.mark.parametrize("weight", ["20", "500"])
def test_accepts_weight_range_boundaries(weight: str) -> None:
    rows = build_daily_weight_series(
        [observation("2024-01-02T08:00:00+00:00", weight)],
        user_id=USER_ID,
        date_from=date(2024, 1, 2),
        date_to=date(2024, 1, 2),
        timezone_name="UTC",
    )

    assert rows[0].weight_kg == Decimal(weight)


def test_accepts_generator_and_is_independent_of_external_decimal_precision() -> None:
    observations = (
        observation(f"2024-01-02T0{hour}:00:00+00:00", weight)
        for hour, weight in [(7, "80.00"), (8, "80.00"), (9, "80.01")]
    )

    with localcontext() as context:
        context.prec = 4
        context.rounding = ROUND_DOWN
        rows = build_daily_weight_series(
            observations,
            user_id=USER_ID,
            date_from=date(2024, 1, 2),
            date_to=date(2024, 1, 2),
            timezone_name="UTC",
        )
        assert context.prec == 4
        assert context.rounding == ROUND_DOWN

    assert rows[0].weight_kg == Decimal("80.00333333333333333333333333")
    assert rows[0].measurement_count == 3


def test_later_observations_do_not_change_earlier_daily_values() -> None:
    arguments = {
        "user_id": USER_ID,
        "date_from": date(2024, 1, 1),
        "date_to": date(2024, 1, 3),
        "timezone_name": "UTC",
    }
    earlier = observation("2024-01-01T08:00:00+00:00", "80")
    without_later = build_daily_weight_series([earlier], **arguments)
    with_later = build_daily_weight_series(
        [earlier, observation("2024-01-03T08:00:00+00:00", "70")], **arguments
    )

    assert without_later[:2] == with_later[:2]
    assert with_later[1].weight_kg is None


def test_supports_last_calendar_date_without_incrementing_past_it() -> None:
    rows = build_daily_weight_series(
        [],
        user_id=USER_ID,
        date_from=date.max,
        date_to=date.max,
        timezone_name="UTC",
    )

    assert rows == [DailyWeightRow(USER_ID, date.max, None, 0)]
