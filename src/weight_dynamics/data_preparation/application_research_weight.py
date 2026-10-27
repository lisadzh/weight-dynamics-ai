"""Adapt current application measurement snapshots to the separate research W schema.

No database access, model inference, clock reads or API changes occur here.
This adapter does not claim to reconstruct deleted or overwritten records.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Protocol
from uuid import UUID
from zoneinfo import ZoneInfo

from weight_dynamics.data_preparation.daily_weight import (
    DailyWeightRow,
    WeightObservation,
    build_daily_weight_series,
)
from weight_dynamics.data_preparation.research_weight_features import (
    ResearchWeightEvent,
    ResearchWeightFeatures,
    build_research_weight_features,
)


def _require_aware(value: datetime, field: str) -> None:
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError(f"{field} must be a timezone-aware datetime.")


class StoredWeightMeasurement(Protocol):
    """Fields copied from the existing database record, without importing ORM."""

    id: UUID
    user_id: UUID
    measured_at: datetime
    weight_kg: Decimal
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class ApplicationWeightSnapshot:
    """One immutable current record version; not an event-history entry."""

    id: UUID
    user_id: UUID
    measured_at: datetime
    weight_kg: Decimal
    created_at: datetime
    updated_at: datetime

    def __post_init__(self) -> None:
        if not isinstance(self.id, UUID) or not isinstance(self.user_id, UUID):
            raise TypeError("Measurement and user IDs must be UUID values.")
        for name in ("measured_at", "created_at", "updated_at"):
            _require_aware(getattr(self, name), name)
        if self.updated_at.astimezone(UTC) < self.created_at.astimezone(UTC):
            raise ValueError("updated_at must not precede created_at.")
        # Reuse the application's Decimal, finite and 20..500 kg validation.
        WeightObservation(self.user_id, self.measured_at, self.weight_kg)

    @classmethod
    def from_record(cls, record: StoredWeightMeasurement) -> "ApplicationWeightSnapshot":
        """Copy real ORM fields; never invent missing creation/update timestamps."""
        return cls(
            record.id,
            record.user_id,
            record.measured_at,
            record.weight_kg,
            record.created_at,
            record.updated_at,
        )


class ResearchWeightSnapshotUnavailableError(ValueError):
    """A surviving record was edited after cutoff; its earlier version is unknown."""


@dataclass(frozen=True, slots=True)
class ApplicationResearchWeightResult:
    """The W vector and fourteen daily rows used to construct it."""

    cutoff: datetime
    timezone_name: str
    daily_rows: tuple[DailyWeightRow, ...]
    features: ResearchWeightFeatures


def build_application_research_weight_features(
    snapshots: Iterable[ApplicationWeightSnapshot],
    *,
    user_id: UUID,
    cutoff: datetime,
    timezone_name: str,
) -> ApplicationResearchWeightResult:
    """Filter current snapshots, compute local-day means and invoke shared W formulas.

    Availability is conservatively max(measured_at, created_at, updated_at).
    Every input must belong to the user. Newly created records after cutoff
    are excluded. An existing record edited after cutoff raises an error:
    dropping it silently would also fabricate the historical daily mean.
    This is deliberately conservative, even for edits outside the W window.
    Missing/deleted historical records still cannot be detected from snapshots.
    """
    if not isinstance(user_id, UUID):
        raise TypeError("user_id must be a UUID value.")
    _require_aware(cutoff, "cutoff")
    zone = ZoneInfo(timezone_name)
    cutoff_utc = cutoff.astimezone(UTC)
    local_cutoff = cutoff.astimezone(zone)
    origin = local_cutoff.date()
    first_day = origin - timedelta(days=13)
    seen_ids: set[UUID] = set()
    observations, availability = [], {}
    for snapshot in snapshots:
        if not isinstance(snapshot, ApplicationWeightSnapshot):
            raise TypeError("Copy each record using ApplicationWeightSnapshot.from_record first.")
        if snapshot.user_id != user_id:
            raise ValueError("All snapshots must belong to the requested user.")
        if snapshot.id in seen_ids:
            raise ValueError("Duplicate measurement ID.")
        seen_ids.add(snapshot.id)
        created_at = snapshot.created_at.astimezone(UTC)
        updated_at = snapshot.updated_at.astimezone(UTC)
        measured_at = snapshot.measured_at.astimezone(UTC)
        if created_at > cutoff_utc:
            continue
        if updated_at > cutoff_utc:
            raise ResearchWeightSnapshotUnavailableError(
                "A record was edited after cutoff. Its previous version cannot be reconstructed."
            )
        if measured_at > cutoff_utc:
            continue
        observation = WeightObservation(user_id, snapshot.measured_at, snapshot.weight_kg)
        observations.append(observation)
        day = snapshot.measured_at.astimezone(zone).date()
        known_at = max(measured_at, created_at, updated_at)
        availability[day] = max(availability.get(day, known_at), known_at)

    rows = build_daily_weight_series(
        observations,
        user_id=user_id,
        date_from=first_day,
        date_to=origin,
        timezone_name=timezone_name,
    )
    # Collapse within-day application measurements before entering the research
    # report-conflict policy. The Decimal mean is converted to float only here.
    events = [
        ResearchWeightEvent(
            str(user_id), row.record_date, availability[row.record_date], float(row.weight_kg)
        )
        for row in rows
        if row.weight_kg is not None
    ]
    features = build_research_weight_features(
        events,
        subject_id=str(user_id),
        origin_date=origin,
        cutoff=local_cutoff,
    )
    return ApplicationResearchWeightResult(
        cutoff.astimezone(UTC),
        timezone_name,
        tuple(rows),
        features,
    )
