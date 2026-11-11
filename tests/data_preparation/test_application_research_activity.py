from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from uuid import uuid4

import pytest

from weight_dynamics.data_preparation.application_research_activity import (
    ApplicationActivitySnapshot,
    activity_window,
    build_application_research_activity_features,
)
from weight_dynamics.data_preparation.research_activity_features import (
    RESEARCH_ACTIVITY_FEATURE_NAMES,
    ResearchActivityDay,
    build_research_activity_features,
)

OWNER = uuid4()
BATCH = uuid4()
CUTOFF = datetime(2026, 2, 10, 12, tzinfo=UTC)


def snapshot(day, **changes):
    item = ApplicationActivitySnapshot(
        BATCH,
        OWNER,
        date(2026, 2, day),
        datetime(2026, 2, day + 1, tzinfo=UTC),
        CUTOFF,
        "UTC",
        "wearable_export",
        "watch",
        "recorded",
        (20.0, 0.0, 10.0, 600.0),
    )
    return replace(item, **changes) if changes else item


def build(rows, **changes):
    arguments = dict(
        user_id=OWNER,
        cutoff=CUTOFF,
        timezone_name="UTC",
        source_kind="wearable_export",
        source_name="watch",
        lag_days=1,
    )
    arguments.update(changes)
    return build_application_research_activity_features(rows, **arguments)


@pytest.mark.parametrize("lag", (1, 2))
def test_exact_formula_parity_and_named_values_for_both_lags(lag):
    rows = [snapshot(day) for day in range(2, 10)]
    result = build(rows, lag_days=lag)
    direct = [
        ResearchActivityDay(str(OWNER), metric, row.observation_date, value, CUTOFF)
        for row in rows
        for metric, value in zip(
            (
                "lightly_active_minutes",
                "moderately_active_minutes",
                "very_active_minutes",
                "sedentary_minutes",
            ),
            row.minutes,
            strict=True,
        )
    ]
    expected = build_research_activity_features(
        direct,
        subject_id=str(OWNER),
        origin_date=CUTOFF.date(),
        cutoff=CUTOFF,
        lag_days=lag,
    )
    assert result.features == expected
    assert tuple(result.numeric_values()) == RESEARCH_ACTIVITY_FEATURE_NAMES
    assert result.observed_calendar_days == 7
    assert len(result.days) == 28
    assert result.used_import_ids == (BATCH,)
    assert all(event.available_at == CUTOFF for event in result.days)


def test_import_receipt_controls_historical_availability_with_inclusive_boundary():
    rows = [snapshot(day) for day in range(3, 10)]
    before = build(rows, cutoff=CUTOFF - timedelta(microseconds=1))
    assert before.features.values == (None, 0) * 4
    assert not before.used_import_ids
    at = build(rows)
    assert at.features.values == (20.0, 7, 0.0, 7, 10.0, 7, 600.0, 7)


def test_partial_observations_never_become_zero_or_full_means():
    rows = [
        snapshot(day, minutes=(20.0 if day < 7 else None, 0.0, None, None)) for day in range(3, 10)
    ]
    result = build(rows)
    assert result.features.values == (None, 4, 0.0, 7, None, 0, None, 0)
    rows.append(snapshot(2, minutes=(99.0, 0.0, None, None)))
    assert build(rows).features.values == result.features.values
    rows = [
        snapshot(day, minutes=(20.0 if day < 8 else None, 0.0, None, None)) for day in range(3, 10)
    ]
    assert build(rows).features.values[:2] == (20.0, 5)


@pytest.mark.parametrize(
    "changed",
    (
        dict(source_kind="synthetic_demo", availability_basis="synthetic"),
        dict(source_name="another-watch"),
        dict(timezone_name="Etc/UTC"),
        dict(received_at=CUTOFF + timedelta(microseconds=1)),
    ),
)
def test_source_timezone_and_future_receipt_are_not_silently_combined(changed):
    assert build([snapshot(5, **changed)]).features.values == (None, 0) * 4


def test_explicit_synthetic_mode_does_not_fall_back_to_wearable():
    demo = snapshot(5, source_kind="synthetic_demo", availability_basis="synthetic")
    result = build([demo], source_kind="synthetic_demo")
    assert result.observed_calendar_days == 1
    assert result.features.values[:2] == (None, 1)
    assert build([snapshot(6)], source_kind="synthetic_demo").observed_calendar_days == 0


def test_wrong_owner_and_duplicate_eligible_dates_are_errors():
    with pytest.raises(ValueError, match="requested user"):
        build([snapshot(5, user_id=uuid4())])
    with pytest.raises(ValueError, match="Duplicate"):
        build([snapshot(5), snapshot(5, import_id=uuid4())])


@pytest.mark.parametrize(
    "cutoff,zone,expected",
    (
        (
            datetime(2026, 2, 10, 0, 30, tzinfo=UTC),
            "America/Los_Angeles",
            (date(2026, 2, 2), date(2026, 2, 8)),
        ),
        (
            datetime(2026, 3, 30, 0, 30, tzinfo=UTC),
            "Europe/Berlin",
            (date(2026, 3, 23), date(2026, 3, 29)),
        ),
    ),
)
def test_calendar_windows_follow_selected_timezone_and_dst(cutoff, zone, expected):
    assert activity_window(cutoff=cutoff, timezone_name=zone, lag_days=1) == expected


@pytest.mark.parametrize(
    "changes",
    (
        dict(cutoff=datetime(2026, 2, 10)),
        dict(lag_days=True),
        dict(lag_days=3),
        dict(source_name=" "),
        dict(user_id="not-a-uuid"),
        dict(source_kind="manual"),
    ),
)
def test_invalid_requests_are_rejected(changes):
    with pytest.raises((ValueError, TypeError)):
        build([], **changes)


@pytest.mark.parametrize(
    "changes",
    (
        dict(minutes=(20.0, 0.0)),
        dict(minutes=(True, 0.0, None, None)),
        dict(minutes=(float("nan"), None, None, None)),
        dict(minutes=(None, None, None, None)),
        dict(minutes=(1000.0, 500.0, None, None)),
        dict(declared_available_at=datetime(2026, 2, 5, tzinfo=UTC)),
        dict(received_at=datetime(2026, 2, 5, tzinfo=UTC)),
        dict(source_kind="synthetic_demo"),
    ),
)
def test_corrupted_persisted_snapshots_fail_validation(changes):
    with pytest.raises((ValueError, TypeError)):
        snapshot(5, **changes)
