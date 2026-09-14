from dataclasses import FrozenInstanceError, replace
from datetime import date, datetime, timedelta
from decimal import Decimal
from uuid import UUID

import pytest

from weight_dynamics.data_preparation import (
    DailyDatasetRow,
    HealthHistoryFeatureRow,
    HealthMetricSummary,
    HealthWindowFeatures,
    build_health_history_features,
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


def make_health_row(
    record_date: date = FIRST_DAY,
    **observations: object,
) -> DailyDatasetRow:
    return make_row(
        record_date,
        has_health_record=True,
        **observations,
    )


def make_calendar(length: int) -> list[DailyDatasetRow]:
    return [
        make_health_row(
            FIRST_DAY + timedelta(days=offset),
            steps=offset,
        )
        for offset in range(length)
    ]


def test_build_returns_empty_features_for_empty_dataset() -> None:
    assert (
        build_health_history_features(
            [],
            user_id=USER_ID,
        )
        == []
    )


def test_build_preserves_complete_current_health_record() -> None:
    row = make_health_row(
        calories_kcal=Decimal("2000"),
        protein_g=Decimal("120"),
        carbohydrates_g=Decimal("240"),
        fat_g=Decimal("70"),
        water_ml=2200,
        steps=10000,
        active_minutes=60,
        sleep_minutes=480,
        stress_level=2,
    )

    result = build_health_history_features(
        [row],
        user_id=USER_ID,
    )
    feature = result[0]

    assert isinstance(feature, HealthHistoryFeatureRow)
    assert feature.feature_date == FIRST_DAY
    assert feature.calories_kcal == Decimal("2000")
    assert feature.protein_g == Decimal("120")
    assert feature.carbohydrates_g == Decimal("240")
    assert feature.fat_g == Decimal("70")
    assert feature.water_ml == 2200
    assert feature.steps == 10000
    assert feature.active_minutes == 60
    assert feature.sleep_minutes == 480
    assert feature.stress_level == 2
    assert feature.has_current_health_record is True
    assert feature.days_since_latest_health_record == 0


def test_single_day_populates_all_trailing_windows() -> None:
    feature = build_health_history_features(
        [
            make_health_row(
                calories_kcal=Decimal("2000"),
                steps=10000,
            )
        ],
        user_id=USER_ID,
    )[0]

    for window, expected_days in (
        (feature.window_7d, 7),
        (feature.window_14d, 14),
        (feature.window_28d, 28),
    ):
        assert isinstance(window, HealthWindowFeatures)
        assert window.window_days == expected_days
        assert window.health_record_days == 1
        assert window.calories_kcal == HealthMetricSummary(
            mean=Decimal("2000"),
            observed_days=1,
        )
        assert window.steps == HealthMetricSummary(
            mean=Decimal("10000"),
            observed_days=1,
        )
        assert window.protein_g == HealthMetricSummary(
            mean=None,
            observed_days=0,
        )


def test_build_preserves_real_zero_values() -> None:
    feature = build_health_history_features(
        [
            make_health_row(
                calories_kcal=Decimal("0"),
                protein_g=Decimal("0"),
                carbohydrates_g=Decimal("0"),
                fat_g=Decimal("0"),
                water_ml=0,
                steps=0,
                active_minutes=0,
                sleep_minutes=0,
            )
        ],
        user_id=USER_ID,
    )[0]

    assert feature.has_current_health_record is True
    assert feature.calories_kcal == Decimal("0")
    assert feature.steps == 0
    assert feature.window_7d.calories_kcal.mean == Decimal("0")
    assert feature.window_7d.calories_kcal.observed_days == 1
    assert feature.window_7d.steps.mean == Decimal("0")
    assert feature.window_7d.steps.observed_days == 1


def test_build_orders_features_by_calendar_date() -> None:
    rows = list(reversed(make_calendar(3)))

    result = build_health_history_features(
        rows,
        user_id=USER_ID,
    )

    assert [row.feature_date for row in result] == [
        FIRST_DAY,
        FIRST_DAY + timedelta(days=1),
        FIRST_DAY + timedelta(days=2),
    ]


def test_build_calculates_exact_window_boundaries() -> None:
    result = build_health_history_features(
        make_calendar(29),
        user_id=USER_ID,
    )
    final_feature = result[-1]

    assert final_feature.window_7d.steps.mean == Decimal("25")
    assert final_feature.window_7d.steps.observed_days == 7
    assert final_feature.window_7d.health_record_days == 7

    assert final_feature.window_14d.steps.mean == Decimal("21.5")
    assert final_feature.window_14d.steps.observed_days == 14
    assert final_feature.window_14d.health_record_days == 14

    assert final_feature.window_28d.steps.mean == Decimal("14.5")
    assert final_feature.window_28d.steps.observed_days == 28
    assert final_feature.window_28d.health_record_days == 28


def test_partial_records_have_metric_specific_observed_counts() -> None:
    rows = [
        make_health_row(
            FIRST_DAY,
            steps=0,
        ),
        make_health_row(
            FIRST_DAY + timedelta(days=1),
            steps=100,
            protein_g=Decimal("10"),
        ),
        make_row(
            FIRST_DAY + timedelta(days=2),
        ),
        make_row(
            FIRST_DAY + timedelta(days=3),
        ),
        make_health_row(
            FIRST_DAY + timedelta(days=4),
            protein_g=Decimal("20"),
        ),
        make_row(
            FIRST_DAY + timedelta(days=5),
        ),
        make_row(
            FIRST_DAY + timedelta(days=6),
        ),
        make_health_row(
            FIRST_DAY + timedelta(days=7),
            steps=700,
        ),
    ]

    feature = build_health_history_features(
        rows,
        user_id=USER_ID,
    )[-1]

    assert feature.window_7d.health_record_days == 3
    assert feature.window_7d.steps.mean == Decimal("400")
    assert feature.window_7d.steps.observed_days == 2
    assert feature.window_7d.protein_g.mean == Decimal("15")
    assert feature.window_7d.protein_g.observed_days == 2
    assert feature.window_7d.calories_kcal.mean is None
    assert feature.window_7d.calories_kcal.observed_days == 0


def test_record_day_count_is_independent_of_metric_count() -> None:
    rows = [
        make_health_row(
            FIRST_DAY,
            steps=1000,
        ),
        make_health_row(
            FIRST_DAY + timedelta(days=1),
            protein_g=Decimal("100"),
        ),
    ]

    feature = build_health_history_features(
        rows,
        user_id=USER_ID,
    )[-1]

    assert feature.window_7d.health_record_days == 2
    assert feature.window_7d.steps.observed_days == 1
    assert feature.window_7d.protein_g.observed_days == 1


def test_latest_health_record_age_crosses_missing_days() -> None:
    rows = [
        make_health_row(
            FIRST_DAY,
            steps=1000,
        ),
        *[make_row(FIRST_DAY + timedelta(days=offset)) for offset in range(1, 5)],
    ]

    feature = build_health_history_features(
        rows,
        user_id=USER_ID,
    )[-1]

    assert feature.has_current_health_record is False
    assert feature.days_since_latest_health_record == 4
    assert feature.window_7d.health_record_days == 1


def test_days_before_first_health_record_have_no_record_age() -> None:
    rows = [
        make_row(FIRST_DAY),
        make_row(FIRST_DAY + timedelta(days=1)),
        make_health_row(
            FIRST_DAY + timedelta(days=2),
            steps=1000,
        ),
    ]

    result = build_health_history_features(
        rows,
        user_id=USER_ID,
    )

    assert result[0].days_since_latest_health_record is None
    assert result[1].days_since_latest_health_record is None
    assert result[2].days_since_latest_health_record == 0


def test_window_without_metric_returns_none_and_zero_count() -> None:
    feature = build_health_history_features(
        [
            make_health_row(
                FIRST_DAY,
                steps=1000,
            )
        ],
        user_id=USER_ID,
    )[0]

    assert feature.window_7d.sleep_minutes.mean is None
    assert feature.window_7d.sleep_minutes.observed_days == 0
    assert feature.window_14d.stress_level.mean is None
    assert feature.window_28d.calories_kcal.mean is None


def test_build_accepts_domain_boundary_values() -> None:
    rows = [
        make_health_row(
            FIRST_DAY,
            calories_kcal=Decimal("0"),
            protein_g=Decimal("0"),
            carbohydrates_g=Decimal("0"),
            fat_g=Decimal("0"),
            water_ml=0,
            steps=0,
            active_minutes=0,
            sleep_minutes=0,
            stress_level=1,
        ),
        make_health_row(
            FIRST_DAY + timedelta(days=1),
            calories_kcal=Decimal("20000"),
            protein_g=Decimal("2000"),
            carbohydrates_g=Decimal("2000"),
            fat_g=Decimal("2000"),
            water_ml=20000,
            steps=200000,
            active_minutes=1440,
            sleep_minutes=1440,
            stress_level=5,
        ),
    ]

    result = build_health_history_features(
        rows,
        user_id=USER_ID,
    )

    assert len(result) == 2
    assert result[-1].window_7d.stress_level.mean == Decimal("3")


def test_integer_means_are_returned_as_decimals() -> None:
    rows = [
        make_health_row(
            FIRST_DAY,
            steps=1,
        ),
        make_health_row(
            FIRST_DAY + timedelta(days=1),
            steps=2,
        ),
    ]

    feature = build_health_history_features(
        rows,
        user_id=USER_ID,
    )[-1]

    assert feature.window_7d.steps.mean == Decimal("1.5")
    assert isinstance(
        feature.window_7d.steps.mean,
        Decimal,
    )


def test_build_accepts_generator() -> None:
    rows = (row for row in make_calendar(3))

    result = build_health_history_features(
        rows,
        user_id=USER_ID,
    )

    assert len(result) == 3


def test_build_does_not_modify_input_list() -> None:
    rows = list(reversed(make_calendar(3)))
    original_rows = list(rows)

    build_health_history_features(
        rows,
        user_id=USER_ID,
    )

    assert rows == original_rows


def test_future_rows_do_not_change_existing_features() -> None:
    initial_result = build_health_history_features(
        make_calendar(5),
        user_id=USER_ID,
    )
    extended_result = build_health_history_features(
        make_calendar(8),
        user_id=USER_ID,
    )

    assert extended_result[: len(initial_result)] == initial_result


def test_feature_rows_are_immutable() -> None:
    feature = build_health_history_features(
        make_calendar(1),
        user_id=USER_ID,
    )[0]

    with pytest.raises(FrozenInstanceError):
        feature.steps = 100


def test_nested_summaries_are_immutable() -> None:
    feature = build_health_history_features(
        make_calendar(1),
        user_id=USER_ID,
    )[0]

    with pytest.raises(FrozenInstanceError):
        feature.window_7d.steps.mean = Decimal("100")


def test_feature_rows_and_summaries_use_slots() -> None:
    feature = build_health_history_features(
        make_calendar(1),
        user_id=USER_ID,
    )[0]

    assert not hasattr(feature, "__dict__")
    assert not hasattr(feature.window_7d, "__dict__")
    assert not hasattr(
        feature.window_7d.steps,
        "__dict__",
    )


def test_build_handles_last_supported_calendar_date() -> None:
    result = build_health_history_features(
        [
            make_health_row(
                date.max,
                steps=1000,
            )
        ],
        user_id=USER_ID,
    )

    assert result[0].feature_date == date.max


def test_build_rejects_row_from_another_user() -> None:
    with pytest.raises(
        ValueError,
        match="All dataset rows must belong",
    ):
        build_health_history_features(
            [
                make_health_row(
                    user_id=OTHER_USER_ID,
                    steps=1000,
                )
            ],
            user_id=USER_ID,
        )


def test_build_rejects_duplicate_dates() -> None:
    with pytest.raises(
        ValueError,
        match="Duplicate dataset row date",
    ):
        build_health_history_features(
            [
                make_health_row(steps=1000),
                make_health_row(steps=2000),
            ],
            user_id=USER_ID,
        )


def test_build_rejects_datetime_as_record_date() -> None:
    invalid_row = make_health_row(
        datetime(2024, 1, 1),
        steps=1000,
    )

    with pytest.raises(
        TypeError,
        match="Dataset row dates must be dates",
    ):
        build_health_history_features(
            [invalid_row],
            user_id=USER_ID,
        )


def test_build_rejects_incomplete_calendar() -> None:
    with pytest.raises(
        ValueError,
        match="complete daily calendar",
    ):
        build_health_history_features(
            [
                make_health_row(
                    FIRST_DAY,
                    steps=1000,
                ),
                make_health_row(
                    FIRST_DAY + timedelta(days=2),
                    steps=2000,
                ),
            ],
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
def test_build_rejects_non_boolean_health_indicator(
    indicator: object,
) -> None:
    invalid_row = make_row(
        steps=1000,
        has_health_record=indicator,
    )

    with pytest.raises(
        TypeError,
        match="indicator must be a boolean",
    ):
        build_health_history_features(
            [invalid_row],
            user_id=USER_ID,
        )


@pytest.mark.parametrize(
    "field_name",
    [
        "calories_kcal",
        "protein_g",
        "carbohydrates_g",
        "fat_g",
    ],
)
def test_build_rejects_non_decimal_health_value(
    field_name: str,
) -> None:
    invalid_row = make_health_row(
        **{field_name: 1.0},
    )

    with pytest.raises(
        TypeError,
        match=f"{field_name} must be a Decimal",
    ):
        build_health_history_features(
            [invalid_row],
            user_id=USER_ID,
        )


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("calories_kcal", Decimal("NaN")),
        ("calories_kcal", Decimal("Infinity")),
        ("calories_kcal", Decimal("-0.01")),
        ("calories_kcal", Decimal("20000.01")),
        ("protein_g", Decimal("2000.01")),
        ("carbohydrates_g", Decimal("2000.01")),
        ("fat_g", Decimal("2000.01")),
    ],
)
def test_build_rejects_invalid_decimal_health_value(
    field_name: str,
    value: Decimal,
) -> None:
    invalid_row = make_health_row(
        **{field_name: value},
    )

    with pytest.raises(
        ValueError,
        match=f"{field_name} must be finite and between",
    ):
        build_health_history_features(
            [invalid_row],
            user_id=USER_ID,
        )


@pytest.mark.parametrize(
    "field_name",
    [
        "water_ml",
        "steps",
        "active_minutes",
        "sleep_minutes",
        "stress_level",
    ],
)
def test_build_rejects_non_integer_health_value(
    field_name: str,
) -> None:
    invalid_row = make_health_row(
        **{field_name: True},
    )

    with pytest.raises(
        TypeError,
        match=f"{field_name} must be an integer",
    ):
        build_health_history_features(
            [invalid_row],
            user_id=USER_ID,
        )


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("water_ml", -1),
        ("water_ml", 20001),
        ("steps", -1),
        ("steps", 200001),
        ("active_minutes", -1),
        ("active_minutes", 1441),
        ("sleep_minutes", -1),
        ("sleep_minutes", 1441),
        ("stress_level", 0),
        ("stress_level", 6),
    ],
)
def test_build_rejects_out_of_range_integer_health_value(
    field_name: str,
    value: int,
) -> None:
    invalid_row = make_health_row(
        **{field_name: value},
    )

    with pytest.raises(
        ValueError,
        match=f"{field_name} must be between",
    ):
        build_health_history_features(
            [invalid_row],
            user_id=USER_ID,
        )


@pytest.mark.parametrize(
    (
        "observations",
        "indicator",
    ),
    [
        ({}, True),
        ({"steps": 0}, False),
    ],
)
def test_build_rejects_inconsistent_health_state(
    observations: dict[str, object],
    indicator: bool,
) -> None:
    invalid_row = make_row(
        has_health_record=indicator,
        **observations,
    )

    with pytest.raises(
        ValueError,
        match="observations and record indicator are inconsistent",
    ):
        build_health_history_features(
            [invalid_row],
            user_id=USER_ID,
        )
