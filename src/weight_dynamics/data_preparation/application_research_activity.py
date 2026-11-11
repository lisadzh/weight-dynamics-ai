"""Map immutable imported days to the existing research activity formulas."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from typing import Literal
from uuid import UUID
from zoneinfo import ZoneInfo

from weight_dynamics.data_preparation.research_activity_features import (
    RESEARCH_ACTIVITY_FEATURE_NAMES,
    RESEARCH_ACTIVITY_METRICS,
    ResearchActivityDay,
    ResearchActivityFeatures,
    build_research_activity_features,
)

ActivitySourceKind = Literal["wearable_export", "synthetic_demo"]


def require_aware(value: datetime) -> None:
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("Activity timestamps must be timezone-aware.")


def activity_window(*, cutoff: datetime, timezone_name: str, lag_days: int) -> tuple[date, date]:
    require_aware(cutoff)
    if type(lag_days) is not int or lag_days not in (1, 2):
        raise ValueError("Activity lag must be integer 1 or 2.")
    origin = cutoff.astimezone(ZoneInfo(timezone_name)).date()
    return origin - timedelta(days=lag_days + 6), origin - timedelta(days=lag_days)


@dataclass(frozen=True, slots=True)
class ApplicationActivitySnapshot:
    import_id: UUID
    user_id: UUID
    observation_date: date
    declared_available_at: datetime
    received_at: datetime
    timezone_name: str
    source_kind: ActivitySourceKind
    source_name: str
    availability_basis: str
    minutes: tuple[float | None, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.import_id, UUID) or not isinstance(self.user_id, UUID):
            raise TypeError("Import and user IDs must be UUID values.")
        if type(self.observation_date) is not date:
            raise TypeError("Observation must be a calendar date.")
        require_aware(self.declared_available_at)
        require_aware(self.received_at)
        zone = ZoneInfo(self.timezone_name)
        if self.source_kind not in ("wearable_export", "synthetic_demo"):
            raise ValueError("Unknown activity source kind.")
        allowed = (
            ("synthetic",)
            if self.source_kind == "synthetic_demo"
            else ("recorded", "import_receipt")
        )
        if self.availability_basis not in allowed:
            raise ValueError("Activity availability basis does not match its source kind.")
        if not isinstance(self.source_name, str) or not self.source_name.strip():
            raise ValueError("Activity source name is required.")
        if len(self.source_name) > 120:
            raise ValueError("Activity source name exceeds 120 characters.")
        end = datetime.combine(self.observation_date, time.max, zone).astimezone(UTC)
        declared = self.declared_available_at.astimezone(UTC)
        if declared < end or self.received_at.astimezone(UTC) < declared:
            raise ValueError("Activity availability is inconsistent with day end or receipt.")
        if not isinstance(self.minutes, tuple) or len(self.minutes) != 4:
            raise ValueError("Provide four category values in the research metric order.")
        observed = []
        for metric, minutes in zip(RESEARCH_ACTIVITY_METRICS, self.minutes, strict=True):
            if minutes is not None:
                ResearchActivityDay(
                    str(self.user_id), metric, self.observation_date, minutes, self.received_at
                )
                observed.append(minutes)
        if not observed or sum(observed) > 1440:
            raise ValueError("A day must have observed values totalling at most 1440 minutes.")


@dataclass(frozen=True, slots=True)
class ApplicationResearchActivityResult:
    cutoff: datetime
    timezone_name: str
    source_kind: ActivitySourceKind
    source_name: str
    window_start: date
    window_end: date
    used_import_ids: tuple[UUID, ...]
    observed_calendar_days: int
    days: tuple[ResearchActivityDay, ...]
    features: ResearchActivityFeatures

    def numeric_values(self) -> dict[str, float | int | None]:
        """Named mapping; never assume that model WA order equals interleaved A order."""
        return dict(zip(RESEARCH_ACTIVITY_FEATURE_NAMES, self.features.values, strict=True))


def build_application_research_activity_features(
    snapshots: Iterable[ApplicationActivitySnapshot],
    *,
    user_id: UUID,
    cutoff: datetime,
    timezone_name: str,
    source_kind: ActivitySourceKind,
    source_name: str,
    lag_days: int = 1,
) -> ApplicationResearchActivityResult:
    """Use only one explicit source, timezone and owner, as known at cutoff.

    Import receipt is a lower bound for application knowledge. No projection of
    a source date to another timezone, manual-minute mapping or zero filling occurs.
    """
    if not isinstance(user_id, UUID):
        raise TypeError("user_id must be a UUID.")
    if source_kind not in ("wearable_export", "synthetic_demo"):
        raise ValueError("Choose a supported activity source kind.")
    if not isinstance(source_name, str) or not source_name.strip() or len(source_name) > 120:
        raise ValueError("Choose one source name with 1..120 characters.")
    first, last = activity_window(cutoff=cutoff, timezone_name=timezone_name, lag_days=lag_days)
    cutoff_utc = cutoff.astimezone(UTC)
    local_cutoff = cutoff.astimezone(ZoneInfo(timezone_name))
    used, observed, events = set(), set(), []
    for row in snapshots:
        if not isinstance(row, ApplicationActivitySnapshot):
            raise TypeError("Use validated ApplicationActivitySnapshot values.")
        if row.user_id != user_id:
            raise ValueError("All activity snapshots must belong to the requested user.")
        if (
            row.timezone_name != timezone_name
            or row.source_kind != source_kind
            or row.source_name != source_name
            or not first <= row.observation_date <= last
        ):
            continue
        available = max(
            row.received_at.astimezone(UTC),
            row.declared_available_at.astimezone(UTC),
        )
        if available > cutoff_utc:
            continue
        if row.observation_date in observed:
            raise ValueError("Duplicate eligible activity date.")
        observed.add(row.observation_date)
        used.add(row.import_id)
        for metric, minutes in zip(RESEARCH_ACTIVITY_METRICS, row.minutes, strict=True):
            if minutes is not None:
                events.append(
                    ResearchActivityDay(
                        str(user_id), metric, row.observation_date, minutes, available
                    )
                )
    features = build_research_activity_features(
        events,
        subject_id=str(user_id),
        origin_date=local_cutoff.date(),
        cutoff=local_cutoff,
        lag_days=lag_days,
    )
    return ApplicationResearchActivityResult(
        cutoff_utc,
        timezone_name,
        source_kind,
        source_name,
        first,
        last,
        tuple(sorted(used, key=str)),
        len(observed),
        tuple(events),
        features,
    )
