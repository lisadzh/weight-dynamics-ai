from dataclasses import FrozenInstanceError, replace
from datetime import date, datetime, timedelta
from decimal import Decimal
from uuid import UUID

import pytest

from weight_dynamics.data_preparation import (
    DailyDatasetRow,
    WeightHistoryFeatureRow,
    build_weight_history_features,
)

USER_ID = UUID("11111111-1111-1111-1111-111111111111")
OTHER_USER_ID = UUID("22222222-2222-2222-2222-222222222222")
FIRST_DAY = date(2024, 1, 1)

BASE_ROW = DailyDatasetRow(
    user_id=USER_ID,
    record_date=FIRST_DAY,
    weight_kg=Decimal("70"),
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
            weight_kg=Decimal("70") + Decimal(offset),
        )
        for offset in range(length)
    ]


def make_missing_weight_row(
    record_date: date,
) -> DailyDatasetRow:
    return make_row(
        record_date,
        weight_kg=None,
        weight_measurement_count=0,
        has_weight_measurement=False,
    )


def test_build_returns_empty_features_for_empty_dataset() -> None:
    assert (
        build_weight_history_features(
            [],
            user_id=USER_ID,
        )
        == []
    )


def test_build_creates_complete_features_for_single_day() -> None:
    result = build_weight_history_features(
        [
            make_row(
                weight_kg=Decimal("70.25"),
                weight_measurement_count=3,
            )
        ],
        user_id=USER_ID,
    )

    assert result == [
        WeightHistoryFeatureRow(
            user_id=USER_ID,
            feature_date=FIRST_DAY,
            current_weight_kg=Decimal("70.25"),
            current_weight_measurement_count=3,
            has_current_weight_measurement=True,
            latest_weight_kg=Decimal("70.25"),
            days_since_latest_weight=0,
            weight_lag_1d_kg=None,
            weight_lag_7d_kg=None,
            weight_lag_14d_kg=None,
            weight_lag_28d_kg=None,
            weight_mean_7d_kg=Decimal("70.25"),
            weight_mean_14d_kg=Decimal("70.25"),
            weight_mean_28d_kg=Decimal("70.25"),
            weight_observed_days_7d=1,
            weight_observed_days_14d=1,
            weight_observed_days_28d=1,
        )
    ]


def test_build_orders_features_by_calendar_date() -> None:
    rows = list(reversed(make_calendar(3)))

    result = build_weight_history_features(
        rows,
        user_id=USER_ID,
    )

    assert [row.feature_date for row in result] == [
        FIRST_DAY,
        FIRST_DAY + timedelta(days=1),
        FIRST_DAY + timedelta(days=2),
    ]


def test_build_calculates_exact_lags_and_window_boundaries() -> None:
    result = build_weight_history_features(
        make_calendar(29),
        user_id=USER_ID,
    )
    final_row = result[-1]

    assert final_row.current_weight_kg == Decimal("98")
    assert final_row.weight_lag_1d_kg == Decimal("97")
    assert final_row.weight_lag_7d_kg == Decimal("91")
    assert final_row.weight_lag_14d_kg == Decimal("84")
    assert final_row.weight_lag_28d_kg == Decimal("70")
    assert final_row.weight_mean_7d_kg == Decimal("95")
    assert final_row.weight_mean_14d_kg == Decimal("91.5")
    assert final_row.weight_mean_28d_kg == Decimal("84.5")
    assert final_row.weight_observed_days_7d == 7
    assert final_row.weight_observed_days_14d == 14
    assert final_row.weight_observed_days_28d == 28


def test_rolling_means_ignore_missing_weights_without_filling_them() -> None:
    rows = make_calendar(8)

    for index in (2, 3, 5, 6):
        rows[index] = make_missing_weight_row(FIRST_DAY + timedelta(days=index))

    result = build_weight_history_features(
        rows,
        user_id=USER_ID,
    )
    final_row = result[-1]

    assert final_row.weight_mean_7d_kg == Decimal("74")
    assert final_row.weight_observed_days_7d == 3
    assert final_row.weight_mean_14d_kg == Decimal("73")
    assert final_row.weight_observed_days_14d == 4
    assert final_row.weight_mean_28d_kg == Decimal("73")
    assert final_row.weight_observed_days_28d == 4


def test_exact_lag_does_not_backfill_missing_day() -> None:
    rows = make_calendar(8)
    rows[6] = make_missing_weight_row(FIRST_DAY + timedelta(days=6))

    result = build_weight_history_features(
        rows,
        user_id=USER_ID,
    )
    final_row = result[-1]

    assert final_row.weight_lag_1d_kg is None
    assert final_row.weight_lag_7d_kg == Decimal("70")
    assert final_row.latest_weight_kg == Decimal("77")


def test_latest_weight_and_its_age_cross_missing_days() -> None:
    rows = [
        make_row(FIRST_DAY, weight_kg=Decimal("70")),
        *[make_missing_weight_row(FIRST_DAY + timedelta(days=offset)) for offset in range(1, 5)],
    ]

    result = build_weight_history_features(
        rows,
        user_id=USER_ID,
    )
    final_row = result[-1]

    assert final_row.current_weight_kg is None
    assert final_row.has_current_weight_measurement is False
    assert final_row.latest_weight_kg == Decimal("70")
    assert final_row.days_since_latest_weight == 4


def test_days_before_first_measurement_have_no_latest_weight() -> None:
    rows = [
        make_missing_weight_row(FIRST_DAY),
        make_missing_weight_row(FIRST_DAY + timedelta(days=1)),
        make_row(
            FIRST_DAY + timedelta(days=2),
            weight_kg=Decimal("71"),
        ),
    ]

    result = build_weight_history_features(
        rows,
        user_id=USER_ID,
    )

    assert result[0].latest_weight_kg is None
    assert result[0].days_since_latest_weight is None
    assert result[0].weight_mean_7d_kg is None
    assert result[0].weight_observed_days_7d == 0
    assert result[1].latest_weight_kg is None
    assert result[2].latest_weight_kg == Decimal("71")
    assert result[2].days_since_latest_weight == 0


def test_observed_day_counts_days_not_raw_measurements() -> None:
    rows = [
        make_row(
            FIRST_DAY,
            weight_kg=Decimal("70"),
            weight_measurement_count=4,
        ),
        make_row(
            FIRST_DAY + timedelta(days=1),
            weight_kg=Decimal("71"),
            weight_measurement_count=2,
        ),
    ]

    result = build_weight_history_features(
        rows,
        user_id=USER_ID,
    )

    assert result[-1].current_weight_measurement_count == 2
    assert result[-1].weight_observed_days_7d == 2


def test_build_accepts_generator() -> None:
    rows = (row for row in make_calendar(3))

    result = build_weight_history_features(
        rows,
        user_id=USER_ID,
    )

    assert len(result) == 3


def test_build_does_not_modify_input_list() -> None:
    rows = list(reversed(make_calendar(3)))
    original_rows = list(rows)

    build_weight_history_features(
        rows,
        user_id=USER_ID,
    )

    assert rows == original_rows


def test_future_rows_do_not_change_existing_features() -> None:
    initial_result = build_weight_history_features(
        make_calendar(5),
        user_id=USER_ID,
    )
    extended_result = build_weight_history_features(
        make_calendar(8),
        user_id=USER_ID,
    )

    assert extended_result[: len(initial_result)] == initial_result


def test_feature_rows_are_immutable() -> None:
    feature = build_weight_history_features(
        [make_row()],
        user_id=USER_ID,
    )[0]

    with pytest.raises(FrozenInstanceError):
        feature.latest_weight_kg = Decimal("80")


def test_feature_rows_use_slots() -> None:
    feature = build_weight_history_features(
        [make_row()],
        user_id=USER_ID,
    )[0]

    assert not hasattr(feature, "__dict__")


def test_build_handles_last_supported_calendar_date() -> None:
    result = build_weight_history_features(
        [make_row(date.max)],
        user_id=USER_ID,
    )

    assert result[0].feature_date == date.max
    assert result[0].current_weight_kg == Decimal("70")


def test_build_rejects_row_from_another_user() -> None:
    with pytest.raises(
        ValueError,
        match="All dataset rows must belong",
    ):
        build_weight_history_features(
            [
                make_row(
                    user_id=OTHER_USER_ID,
                )
            ],
            user_id=USER_ID,
        )


def test_build_rejects_duplicate_dates() -> None:
    with pytest.raises(
        ValueError,
        match="Duplicate dataset row date",
    ):
        build_weight_history_features(
            [
                make_row(),
                make_row(),
            ],
            user_id=USER_ID,
        )


def test_build_rejects_datetime_as_record_date() -> None:
    invalid_row = make_row(
        datetime(2024, 1, 1),
    )

    with pytest.raises(
        TypeError,
        match="Dataset row dates must be dates",
    ):
        build_weight_history_features(
            [invalid_row],
            user_id=USER_ID,
        )


def test_build_rejects_incomplete_calendar() -> None:
    with pytest.raises(
        ValueError,
        match="complete daily calendar",
    ):
        build_weight_history_features(
            [
                make_row(FIRST_DAY),
                make_row(FIRST_DAY + timedelta(days=2)),
            ],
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
    invalid_row = make_row(
        weight_measurement_count=measurement_count,
    )

    with pytest.raises(
        TypeError,
        match="count must be an integer",
    ):
        build_weight_history_features(
            [invalid_row],
            user_id=USER_ID,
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
        build_weight_history_features(
            [invalid_row],
            user_id=USER_ID,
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
        build_weight_history_features(
            [invalid_row],
            user_id=USER_ID,
        )


def test_build_rejects_non_decimal_weight() -> None:
    invalid_row = make_row(
        weight_kg=70.0,
    )

    with pytest.raises(
        TypeError,
        match="Daily weight must be a Decimal",
    ):
        build_weight_history_features(
            [invalid_row],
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
    invalid_row = make_row(
        weight_kg=weight_kg,
    )

    with pytest.raises(
        ValueError,
        match="finite and between 20 and 500",
    ):
        build_weight_history_features(
            [invalid_row],
            user_id=USER_ID,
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
        build_weight_history_features(
            [invalid_row],
            user_id=USER_ID,
        )
