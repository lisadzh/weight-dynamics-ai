"""Application snapshot, calendar and research-feature adapter checks."""

from dataclasses import FrozenInstanceError, replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from statistics import mean, pstdev
from types import SimpleNamespace
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

import pytest

from weight_dynamics.data_preparation.application_research_weight import (
    ApplicationWeightSnapshot,
    ResearchWeightSnapshotUnavailableError,
    build_application_research_weight_features,
)
from weight_dynamics.data_preparation.daily_weight import (
    WeightObservation,
    build_daily_weight_series,
)
from weight_dynamics.data_preparation.research_weight_features import (
    ResearchWeightHistoryRequiredError,
)

USER = UUID("d5757730-c6be-4be3-a586-e5ce8a0b9853")
ORIGIN = date(2026, 10, 27)
CUTOFF = datetime(2026, 10, 27, 12, tzinfo=UTC)


def snapshot(offset=0, weight="70", *, origin=ORIGIN, **changes):
    measured = datetime.combine(origin - timedelta(days=offset), datetime.min.time(), UTC)
    value = ApplicationWeightSnapshot(
        uuid4(),
        USER,
        measured,
        Decimal(weight),
        measured,
        measured,
    )
    return replace(value, **changes)


def history():
    return [snapshot(i, str(70 + i)) for i in range(5)]


def build(rows, *, cutoff=CUTOFF, timezone_name="UTC"):
    return build_application_research_weight_features(
        rows,
        user_id=USER,
        cutoff=cutoff,
        timezone_name=timezone_name,
    )


def test_exact_six_values_and_fourteen_day_calendar():
    result = build(history())
    assert result.features.numeric_values() == pytest.approx((70, 0, 5, 72, 2**0.5, -4))
    assert len(result.daily_rows) == 14
    assert result.daily_rows[0].record_date == ORIGIN - timedelta(days=13)
    assert result.daily_rows[-1].record_date == ORIGIN
    assert result.cutoff == CUTOFF


def test_multiple_same_day_measurements_mean_before_research_conflict_policy():
    records = history() + [snapshot(0, "74", measured_at=CUTOFF)]
    result = build(records)
    assert result.daily_rows[-1].weight_kg == Decimal("72")
    assert result.daily_rows[-1].measurement_count == 2
    expected = [74, 73, 72, 71, 72]
    assert result.features.observed_weight_days_14 == 5
    assert result.features.weight_mean_14 == mean(expected)
    assert result.features.weight_sd_14 == pytest.approx(pstdev(expected))
    assert result.features.weight_change_first_to_last_14 == -2


def test_adapter_daily_values_match_existing_application_aggregator():
    records = history() + [snapshot(0, "70.01", measured_at=CUTOFF)]
    expected = build_daily_weight_series(
        [WeightObservation(r.user_id, r.measured_at, r.weight_kg) for r in records],
        user_id=USER,
        date_from=ORIGIN - timedelta(days=13),
        date_to=ORIGIN,
        timezone_name="UTC",
    )
    assert build(records).daily_rows == tuple(expected)


def test_delayed_creation_does_not_leak_into_past_mean():
    late = snapshot(
        0,
        "150",
        measured_at=CUTOFF - timedelta(hours=1),
        created_at=CUTOFF + timedelta(seconds=1),
        updated_at=CUTOFF + timedelta(seconds=1),
    )
    assert build(history() + [late]) == build(history())


def test_delayed_creation_is_included_when_available_exactly_at_cutoff():
    late = snapshot(
        0, "74", measured_at=CUTOFF - timedelta(hours=1), created_at=CUTOFF, updated_at=CUTOFF
    )
    assert build(history() + [late]).daily_rows[-1].weight_kg == Decimal("72")


def test_measurement_after_cutoff_ignored_even_when_created_earlier():
    future = snapshot(0, "150", measured_at=CUTOFF + timedelta(microseconds=1))
    assert build(history() + [future]) == build(history())


def test_measurement_exactly_at_cutoff_included():
    result = build(history() + [snapshot(0, "74", measured_at=CUTOFF)])
    assert result.daily_rows[-1].weight_kg == Decimal("72")


def test_preexisting_record_edited_after_cutoff_rejects_historical_reconstruction():
    changed = replace(history()[0], updated_at=CUTOFF + timedelta(microseconds=1))
    with pytest.raises(ResearchWeightSnapshotUnavailableError):
        build(history()[1:] + [changed])


def test_edit_after_cutoff_outside_window_also_rejected_conservatively():
    with pytest.raises(ResearchWeightSnapshotUnavailableError):
        build(history() + [snapshot(100, updated_at=CUTOFF + timedelta(days=1))])


def test_edit_at_cutoff_is_available():
    records = history()
    records[0] = replace(records[0], updated_at=CUTOFF)
    assert build(records).features.latest_weight_kg == 70


def test_adding_later_measurement_to_same_day_changes_mean_only_at_later_cutoff():
    addition = snapshot(
        0,
        "74",
        measured_at=CUTOFF + timedelta(minutes=1),
        created_at=CUTOFF + timedelta(minutes=1),
        updated_at=CUTOFF + timedelta(minutes=1),
    )
    records = history() + [addition]
    assert build(records).features.latest_weight_kg == 70
    assert build(records, cutoff=CUTOFF + timedelta(minutes=1)).features.latest_weight_kg == 72


def test_local_date_is_derived_from_cutoff_and_user_timezone():
    records = [snapshot(i, origin=date(2026, 10, 26)) for i in range(5)]
    late = snapshot(
        0,
        "74",
        origin=date(2026, 10, 26),
        measured_at=datetime(2026, 10, 26, 23, 30, tzinfo=UTC),
    )
    result = build(
        records + [late],
        cutoff=datetime(2026, 10, 26, 23, 45, tzinfo=UTC),
        timezone_name="Europe/Berlin",
    )
    assert result.features.latest_observation_date == ORIGIN
    assert result.features.observed_weight_days_14 == 6
    assert result.daily_rows[-1].weight_kg == Decimal("74")


def test_dst_fold_future_measurement_compared_as_instant():
    zone = ZoneInfo("Europe/Berlin")
    cutoff = datetime(2026, 10, 25, 2, 30, tzinfo=zone, fold=0)
    future = snapshot(
        0,
        "150",
        origin=date(2026, 10, 24),
        measured_at=datetime(2026, 10, 25, 2, 15, tzinfo=zone, fold=1),
    )
    records = [snapshot(i, origin=date(2026, 10, 25)) for i in range(1, 6)]
    assert build(records + [future], cutoff=cutoff, timezone_name="Europe/Berlin").features == (
        build(records, cutoff=cutoff, timezone_name="Europe/Berlin").features
    )


def test_duplicate_timestamp_with_different_offsets_rejected():
    records = history()
    duplicate = replace(
        records[0],
        id=uuid4(),
        measured_at=records[0].measured_at.astimezone(ZoneInfo("Europe/Berlin")),
    )
    with pytest.raises(ValueError, match="Duplicate measurement timestamp"):
        build(records + [duplicate])


def test_duplicate_measurement_id_rejected():
    records = history()
    with pytest.raises(ValueError, match="Duplicate measurement ID"):
        build(records + [records[0]])


def test_foreign_user_rejected_even_if_created_in_future():
    foreign = snapshot(
        user_id=uuid4(),
        created_at=CUTOFF + timedelta(days=1),
        updated_at=CUTOFF + timedelta(days=1),
    )
    with pytest.raises(ValueError, match="requested user"):
        build(history() + [foreign])


def test_five_measurements_on_one_day_do_not_meet_five_dates_requirement():
    with pytest.raises(ResearchWeightHistoryRequiredError):
        build([snapshot(measured_at=CUTOFF - timedelta(minutes=i)) for i in range(5)])


@pytest.mark.parametrize("offsets", [[], [0, 1, 2, 3], [0, 1, 2, 3, 14], [8, 9, 10, 11, 12]])
def test_insufficient_or_stale_history_rejected(offsets):
    with pytest.raises(ResearchWeightHistoryRequiredError):
        build([snapshot(i) for i in offsets])


def test_exact_14_day_boundary_and_seven_day_staleness():
    result = build([snapshot(i) for i in (7, 8, 9, 10, 13, 14)])
    assert result.features.observed_weight_days_14 == 5
    assert result.features.latest_weight_age_days == 7


def test_from_record_copies_fields_without_mutating_orm_like_object():
    original = history()[0]
    record = SimpleNamespace(
        **{
            name: getattr(original, name)
            for name in (
                "id",
                "user_id",
                "measured_at",
                "weight_kg",
                "created_at",
                "updated_at",
            )
        }
    )
    copied = ApplicationWeightSnapshot.from_record(record)
    record.weight_kg = Decimal("150")
    assert copied == original
    with pytest.raises(FrozenInstanceError):
        copied.weight_kg = Decimal("150")


def test_missing_creation_metadata_is_not_invented():
    with pytest.raises(AttributeError):
        ApplicationWeightSnapshot.from_record(SimpleNamespace())


@pytest.mark.parametrize("field", ["measured_at", "created_at", "updated_at"])
def test_naive_timestamps_rejected(field):
    with pytest.raises(ValueError, match="timezone-aware"):
        snapshot(**{field: datetime(2026, 10, 27)})


def test_naive_cutoff_rejected():
    with pytest.raises(ValueError, match="timezone-aware"):
        build(history(), cutoff=datetime(2026, 10, 27))


def test_update_before_creation_rejected():
    with pytest.raises(ValueError, match="precede"):
        snapshot(updated_at=datetime(2026, 10, 26, tzinfo=UTC))


@pytest.mark.parametrize("weight", [Decimal("NaN"), Decimal("19.99"), Decimal("500.01")])
def test_application_weight_range_and_finite_validation(weight):
    with pytest.raises(ValueError):
        snapshot(weight_kg=weight)


def test_float_weight_not_silently_converted_to_decimal():
    with pytest.raises(TypeError):
        snapshot(weight_kg=70.0)


def test_order_and_generator_do_not_change_output():
    records = history()
    assert build(iter(reversed(records))) == build(records)


def test_raw_record_requires_explicit_snapshot_copy():
    with pytest.raises(TypeError, match="from_record"):
        build([SimpleNamespace()])
