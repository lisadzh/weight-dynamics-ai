"""Prepare observed-date metadata without imposing the forecast's minimum history."""

from collections.abc import Iterable
from datetime import UTC, datetime
from uuid import UUID
from zoneinfo import ZoneInfo

from weight_dynamics.data_preparation.application_research_weight import (
    ApplicationWeightSnapshot,
    ResearchWeightSnapshotUnavailableError,
)
from weight_dynamics.services.support_policy import SupportContext, require_aware


def build_application_support_context(
    records: Iterable,
    *,
    user_id: UUID,
    cutoff: datetime,
    timezone_name: str,
    activity_observed_days: tuple[int, int, int, int] | None = None,
) -> SupportContext:
    if not isinstance(user_id, UUID):
        raise TypeError("Support user must be a UUID.")
    require_aware(cutoff)
    zone = ZoneInfo(timezone_name)
    instant = cutoff.astimezone(UTC)
    origin = cutoff.astimezone(zone).date()
    dates, identifiers = set(), set()
    for record in records:
        row = ApplicationWeightSnapshot.from_record(record)
        if row.user_id != user_id:
            raise ValueError("Support records must belong to the authenticated account.")
        if row.id in identifiers:
            raise ValueError("Duplicate support weight snapshot.")
        identifiers.add(row.id)
        if row.created_at.astimezone(UTC) > instant:
            continue
        if row.updated_at.astimezone(UTC) > instant:
            raise ResearchWeightSnapshotUnavailableError
        if row.measured_at.astimezone(UTC) <= instant:
            dates.add(row.measured_at.astimezone(zone).date())
    age = (origin - max(dates)).days if dates else None
    observed = sum(0 <= (origin - day).days < 14 for day in dates)
    return SupportContext(observed, age, activity_observed_days)
