"""Historical four-category activity features, separate from manual active_minutes."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from math import isfinite
from statistics import mean

RESEARCH_ACTIVITY_METRICS = (
    "lightly_active_minutes",
    "moderately_active_minutes",
    "very_active_minutes",
    "sedentary_minutes",
)
RESEARCH_ACTIVITY_FEATURE_NAMES = tuple(
    f"activity_{metric}_{suffix}"
    for metric in RESEARCH_ACTIVITY_METRICS
    for suffix in ("mean_7", "observed_days_7")
)


def _aware(value: datetime) -> None:
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("Availability and cutoff must be timezone-aware datetimes.")


@dataclass(frozen=True, slots=True)
class ResearchActivityDay:
    """One already quality-checked category/day; availability can be assumed.

    Source adapters must retain whether availability is known or assumed in
    their provenance. This value object cannot establish source timestamp truth.
    """

    subject_id: str
    metric: str
    observation_date: date
    minutes: float
    available_at: datetime

    def __post_init__(self) -> None:
        if not isinstance(self.subject_id, str) or not self.subject_id.strip():
            raise ValueError("A nonempty subject ID is required.")
        if self.metric not in RESEARCH_ACTIVITY_METRICS:
            raise ValueError("Unknown research activity category.")
        if type(self.observation_date) is not date:
            raise TypeError("Observation date must be a date, not a datetime.")
        _aware(self.available_at)
        if isinstance(self.minutes, bool) or not isinstance(self.minutes, (float, int)):
            raise TypeError("Minutes must be numeric, not a boolean.")
        if not isfinite(self.minutes) or not 0 <= self.minutes <= 1440:
            raise ValueError("Minutes must be finite and between zero and 1440.")


@dataclass(frozen=True, slots=True)
class ResearchActivityFeatures:
    """Eight values in fixed category-interleaved mean/count order."""

    lag_days: int
    values: tuple[float | int | None, ...]


def build_research_activity_features(
    days: Iterable[ResearchActivityDay],
    *,
    subject_id: str,
    origin_date: date,
    cutoff: datetime,
    lag_days: int = 1,
) -> ResearchActivityFeatures:
    """Mean usable days in a seven-day window, with at least five observations.

    Lag 1 uses origin-7..origin-1; lag 2 uses origin-8..origin-2.
    Missing means remain None, observed zero minutes remain valid values.
    Duplicate category/date records are invalid canonical daily input, even
    outside the selected window; they are not competing versions of a day.
    """
    if not isinstance(subject_id, str) or not subject_id.strip():
        raise ValueError("A nonempty subject ID is required.")
    if type(origin_date) is not date:
        raise TypeError("Origin must be a date, not a datetime.")
    _aware(cutoff)
    if cutoff.date() != origin_date:
        raise ValueError("Origin must equal the cutoff date in its supplied timezone.")
    if type(lag_days) is not int or lag_days not in (1, 2):
        raise ValueError("Supported activity lags are integer 1 and 2.")
    first = origin_date - timedelta(days=lag_days + 6)
    last = origin_date - timedelta(days=lag_days)
    seen, usable = set(), {}
    by_date: dict[date, dict[str, float]] = {}
    cutoff_utc = cutoff.astimezone(UTC)
    for row in days:
        if row.subject_id != subject_id:
            raise ValueError("All activity days must belong to the requested subject.")
        key = (row.metric, row.observation_date)
        if key in seen:
            raise ValueError("Duplicate canonical activity category/date.")
        seen.add(key)
        if first <= row.observation_date <= last and row.available_at.astimezone(UTC) <= cutoff_utc:
            usable[key] = float(row.minutes)
            by_date.setdefault(row.observation_date, {})[row.metric] = float(row.minutes)
    if any(len(values) == 4 and sum(values.values()) > 1440 for values in by_date.values()):
        raise ValueError("Four activity categories exceed 1440 minutes in one day.")
    values: list[float | int | None] = []
    for metric in RESEARCH_ACTIVITY_METRICS:
        observed = [
            usable[(metric, origin_date - timedelta(days=offset))]
            for offset in range(lag_days, lag_days + 7)
            if (metric, origin_date - timedelta(days=offset)) in usable
        ]
        values.extend((mean(observed) if len(observed) >= 5 else None, len(observed)))
    return ResearchActivityFeatures(lag_days, tuple(values))
