"""Historical activity windows, missingness and cutoff checks."""

from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import pytest

from weight_dynamics.data_preparation.research_activity_features import (
    RESEARCH_ACTIVITY_FEATURE_NAMES,
    RESEARCH_ACTIVITY_METRICS,
    ResearchActivityDay,
    build_research_activity_features,
)

ORIGIN = date(2020, 1, 15)
CUTOFF = datetime(2020, 1, 15, 12, tzinfo=UTC)


def day(offset, value=30, metric="lightly_active_minutes", **changes):
    observed = ORIGIN - timedelta(days=offset)
    row = ResearchActivityDay(
        "p01",
        metric,
        observed,
        value,
        datetime.combine(observed, datetime.min.time(), UTC),
    )
    return replace(row, **changes)


def build(rows, lag=1):
    return build_research_activity_features(
        rows,
        subject_id="p01",
        origin_date=ORIGIN,
        cutoff=CUTOFF,
        lag_days=lag,
    )


def test_fixed_order_all_four_means_and_counts():
    rows = [
        day(i, index + 1, metric)
        for index, metric in enumerate(RESEARCH_ACTIVITY_METRICS)
        for i in range(1, 8)
    ]
    assert build(rows).values == (1, 7, 2, 7, 3, 7, 4, 7)
    assert len(RESEARCH_ACTIVITY_FEATURE_NAMES) == 8
    assert RESEARCH_ACTIVITY_FEATURE_NAMES[0] == "activity_lightly_active_minutes_mean_7"
    assert RESEARCH_ACTIVITY_FEATURE_NAMES[-1] == "activity_sedentary_minutes_observed_days_7"


def test_lag_one_boundaries_exclude_origin_and_day_eight():
    rows = [day(i, i) for i in range(0, 9)]
    assert build(rows, 1).values[:2] == (4, 7)


def test_lag_two_boundaries_exclude_origin_and_day_one():
    rows = [day(i, i) for i in range(0, 10)]
    assert build(rows, 2).values[:2] == (5, 7)


@pytest.mark.parametrize("n", [0, 1, 4, 5, 6, 7])
def test_five_day_threshold_and_count_preserved(n):
    values = build([day(i) for i in range(1, n + 1)]).values
    assert values[:2] == ((30 if n >= 5 else None), n)
    assert values[2:] == (None, 0, None, 0, None, 0)


def test_observed_zero_is_not_missing():
    assert build([day(i, 0) for i in range(1, 6)]).values[:2] == (0, 5)


def test_missing_days_not_zero_imputed_in_mean():
    assert build([day(i, i) for i in range(1, 6)]).values[:2] == (3, 5)


def test_counts_are_separate_for_each_category():
    rows = [day(i) for i in range(1, 6)] + [day(1, 50, "sedentary_minutes")]
    assert build(rows).values == (30, 5, None, 0, None, 0, None, 1)


def test_unavailable_day_excluded_before_mean_and_count():
    rows = [day(i) for i in range(1, 5)] + [day(5, available_at=CUTOFF + timedelta(seconds=1))]
    assert build(rows).values[:2] == (None, 4)


def test_cutoff_is_inclusive():
    rows = [day(i) for i in range(1, 5)] + [day(5, available_at=CUTOFF)]
    assert build(rows).values[:2] == (30, 5)


def test_future_and_origin_dates_cannot_enter_window():
    rows = [day(i) for i in range(1, 6)]
    assert build(rows + [day(0, 1000), day(-1, 1000)]) == build(rows)


def test_duplicate_canonical_day_rejected_even_when_values_agree():
    with pytest.raises(ValueError, match="Duplicate canonical"):
        build([day(1), day(1)])


def test_foreign_subject_rejected_even_if_outside_window():
    with pytest.raises(ValueError, match="requested subject"):
        build([day(-1, subject_id="p02")])


def test_complete_category_sum_above_daily_limit_rejected():
    with pytest.raises(ValueError, match="1440"):
        build([day(1, 400, metric) for metric in RESEARCH_ACTIVITY_METRICS])


def test_complete_category_sum_at_limit_allowed():
    assert build([day(1, 360, metric) for metric in RESEARCH_ACTIVITY_METRICS]).values == (
        None,
        1,
        None,
        1,
        None,
        1,
        None,
        1,
    )


@pytest.mark.parametrize("lag", [0, 3, -1, True, 1.0, "1"])
def test_invalid_lags_rejected(lag):
    with pytest.raises(ValueError, match="lags"):
        build([], lag)


@pytest.mark.parametrize("value", [-1, 1441, float("inf"), float("nan")])
def test_invalid_minutes_rejected(value):
    with pytest.raises(ValueError):
        day(1, value)


@pytest.mark.parametrize("value", [True, "30", None])
def test_invalid_minute_types_rejected(value):
    with pytest.raises(TypeError):
        day(1, value)


def test_manual_active_minutes_is_not_a_wearable_category():
    with pytest.raises(ValueError, match="category"):
        day(1, metric="active_minutes")


def test_naive_availability_rejected():
    with pytest.raises(ValueError, match="timezone-aware"):
        day(1, available_at=datetime(2020, 1, 14))


def test_naive_cutoff_rejected():
    with pytest.raises(ValueError, match="timezone-aware"):
        build_research_activity_features(
            [], subject_id="p01", origin_date=ORIGIN, cutoff=datetime(2020, 1, 15)
        )


def test_origin_and_cutoff_date_must_agree():
    with pytest.raises(ValueError, match="cutoff date"):
        build_research_activity_features(
            [], subject_id="p01", origin_date=ORIGIN, cutoff=CUTOFF + timedelta(days=1)
        )


def test_input_order_does_not_change_output():
    rows = [day(i, i) for i in range(1, 8)]
    assert build(rows) == build(reversed(rows))


def test_empty_subject_rejected():
    with pytest.raises(ValueError, match="subject ID"):
        day(1, subject_id=" ")


def test_datetime_cannot_substitute_observation_date():
    with pytest.raises(TypeError):
        day(1, observation_date=CUTOFF)
