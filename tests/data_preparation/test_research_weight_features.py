"""Boundary and availability tests for the separate PMData W feature schema."""

from datetime import UTC, date, datetime, timedelta

import pytest

from weight_dynamics.data_preparation.research_weight_features import (
    RESEARCH_WEIGHT_FEATURE_NAMES,
    ResearchWeightEvent,
    ResearchWeightHistoryRequiredError,
    build_research_weight_features,
)

ORIGIN = date(2020, 1, 15)
CUTOFF = datetime(2020, 1, 15, 23, 59, 59, 999999, tzinfo=UTC)


def event(offset=0, weight=70.0, *, available_at=None, subject_id="p01"):
    day = ORIGIN - timedelta(days=offset)
    return ResearchWeightEvent(
        subject_id, day, available_at or datetime.combine(day, datetime.min.time(), UTC), weight
    )


def build(events, cutoff=CUTOFF):
    return build_research_weight_features(
        events, subject_id="p01", origin_date=ORIGIN, cutoff=cutoff
    )


def test_exact_six_values_in_fixed_order_and_population_sd():
    row = build([event(i, 70.0 + i) for i in range(5)])
    assert row.numeric_values() == pytest.approx((70, 0, 5, 72, 2**0.5, -4))
    assert row.latest_observation_date == ORIGIN
    assert len(RESEARCH_WEIGHT_FEATURE_NAMES) == 6


def test_window_includes_origin_and_day_thirteen_but_excludes_day_fourteen():
    row = build([event(i) for i in (0, 1, 2, 3, 13)] + [event(14, 200)])
    assert row.observed_weight_days_14 == 5
    assert row.weight_mean_14 == 70


def test_equal_reports_count_as_one_day():
    row = build([event(i) for i in range(5)] + [event(0), event(1)])
    assert row.observed_weight_days_14 == 5


def test_conflicting_available_values_remove_date_instead_of_averaging():
    row = build([event(i) for i in range(6)] + [event(0, 90)])
    assert row.observed_weight_days_14 == 5
    assert row.latest_weight_age_days == 1
    assert row.weight_mean_14 == 70


def test_later_conflict_and_future_observation_do_not_change_features():
    original = [event(i) for i in range(5)]
    additions = [event(0, 90, available_at=CUTOFF + timedelta(microseconds=1)), event(-1, 90)]
    assert build(original) == build(original + additions)


def test_cutoff_is_inclusive_and_delayed_reports_are_filtered():
    observations = [event(i) for i in range(1, 5)] + [event(0, available_at=CUTOFF)]
    assert build(observations).observed_weight_days_14 == 5
    with pytest.raises(ResearchWeightHistoryRequiredError):
        build(observations, CUTOFF - timedelta(microseconds=1))


def test_seven_day_staleness_allowed_but_eight_rejected():
    assert build([event(i) for i in range(7, 12)]).latest_weight_age_days == 7
    with pytest.raises(ResearchWeightHistoryRequiredError):
        build([event(i) for i in range(8, 13)])


@pytest.mark.parametrize("observations", [[], [event(i) for i in range(4)], [event(0)] * 5])
def test_insufficient_distinct_days_rejected(observations):
    with pytest.raises(ResearchWeightHistoryRequiredError):
        build(observations)


def test_other_subject_rejected_even_if_its_event_is_in_future():
    with pytest.raises(ValueError, match="requested subject"):
        build([event(i) for i in range(5)] + [event(-1, subject_id="p02")])


def test_input_order_and_duplicates_do_not_change_output():
    observations = [event(i, 70.0 + i) for i in range(5)]
    assert build(observations) == build(reversed(observations + [observations[0]]))


@pytest.mark.parametrize("weight", [0, -1, float("nan"), float("inf")])
def test_invalid_numeric_weights_rejected(weight):
    with pytest.raises(ValueError):
        event(weight=weight)


@pytest.mark.parametrize("weight", [True, "70", None])
def test_invalid_weight_types_rejected(weight):
    with pytest.raises(TypeError):
        event(weight=weight)


def test_naive_availability_rejected():
    with pytest.raises(ValueError, match="timezone-aware"):
        event(available_at=datetime(2020, 1, 15))


def test_naive_cutoff_rejected():
    with pytest.raises(ValueError, match="timezone-aware"):
        build([], datetime(2020, 1, 15))


def test_origin_cutoff_date_mismatch_rejected():
    with pytest.raises(ValueError, match="cutoff date"):
        build([], CUTOFF + timedelta(days=1))


def test_datetime_cannot_substitute_observation_date():
    with pytest.raises(TypeError):
        ResearchWeightEvent("p01", CUTOFF, CUTOFF, 70)


def test_missing_subject_rejected():
    with pytest.raises(ValueError, match="subject ID"):
        event(subject_id=" ")
