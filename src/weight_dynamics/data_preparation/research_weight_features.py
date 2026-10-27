"""Explicit PMData W schema, separate from the application's daily-mean schema.

This module is not wired into the forecast API. Adapters must supply a subject,
an observation date and an honest availability time. It must not be used to
reinterpret ordinary within-day measurements as conflicting research reports.
"""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite
from statistics import mean, pstdev

RESEARCH_WEIGHT_FEATURE_NAMES = (
    "latest_weight_kg",
    "latest_weight_age_days",
    "observed_weight_days_14",
    "weight_mean_14",
    "weight_sd_14",
    "weight_change_first_to_last_14",
)


@dataclass(frozen=True, slots=True)
class ResearchWeightEvent:
    """One already source-eligible report; availability may be an assumption."""

    subject_id: str
    observation_date: date
    available_at: datetime
    weight_kg: float

    def __post_init__(self) -> None:
        if not isinstance(self.subject_id, str) or not self.subject_id.strip():
            raise ValueError("A nonempty subject ID is required.")
        if type(self.observation_date) is not date:
            raise TypeError("Observation date must be a date, not a datetime.")
        if not isinstance(self.available_at, datetime) or self.available_at.utcoffset() is None:
            raise ValueError("Availability must be a timezone-aware datetime.")
        if isinstance(self.weight_kg, bool) or not isinstance(self.weight_kg, (int, float)):
            raise TypeError("Weight must be numeric, not a boolean.")
        if not isfinite(self.weight_kg) or self.weight_kg <= 0:
            raise ValueError("Weight must be positive and finite.")


class ResearchWeightHistoryRequiredError(ValueError):
    """The fixed PMData policy needs five observed days and a recent weight."""


@dataclass(frozen=True, slots=True)
class ResearchWeightFeatures:
    """Six ordered W predictors and the date of the most recent usable report."""

    latest_observation_date: date
    latest_weight_kg: float
    latest_weight_age_days: int
    observed_weight_days_14: int
    weight_mean_14: float
    weight_sd_14: float
    weight_change_first_to_last_14: float

    def numeric_values(self) -> tuple[float, ...]:
        return tuple(float(getattr(self, name)) for name in RESEARCH_WEIGHT_FEATURE_NAMES)


def build_research_weight_features(
    events: Iterable[ResearchWeightEvent],
    *,
    subject_id: str,
    origin_date: date,
    cutoff: datetime,
) -> ResearchWeightFeatures:
    """Reproduce W using only information available at the supplied cutoff.

    The 14-day window includes origin: [origin-13, origin]. Equal reports on a
    date count once; distinct available values exclude that date. A conflicting
    report arriving later cannot remove a past input retrospectively. No target
    values, interpolation or imputation enter these calculations.
    """
    if not isinstance(subject_id, str) or not subject_id.strip():
        raise ValueError("A nonempty subject ID is required.")
    if type(origin_date) is not date:
        raise TypeError("Origin must be a date, not a datetime.")
    if not isinstance(cutoff, datetime) or cutoff.utcoffset() is None:
        raise ValueError("Cutoff must be a timezone-aware datetime.")
    if cutoff.date() != origin_date:
        raise ValueError("Origin must equal the cutoff date in its supplied timezone.")

    available: dict[date, set[float]] = defaultdict(set)
    for event in events:
        if event.subject_id != subject_id:
            raise ValueError("Events must all belong to the requested subject.")
        if event.observation_date <= origin_date and event.available_at <= cutoff:
            available[event.observation_date].add(float(event.weight_kg))
    history = {day: next(iter(values)) for day, values in available.items() if len(values) == 1}
    recent = sorted(day for day in history if 0 <= (origin_date - day).days < 14)
    latest = max(history) if history else None
    if len(recent) < 5 or latest is None or (origin_date - latest).days > 7:
        raise ResearchWeightHistoryRequiredError(
            "Require at least five usable dates in the inclusive 14-day window "
            "and latest usable weight no older than seven days."
        )
    weights = [history[day] for day in recent]
    return ResearchWeightFeatures(
        latest_observation_date=latest,
        latest_weight_kg=history[latest],
        latest_weight_age_days=(origin_date - latest).days,
        observed_weight_days_14=len(recent),
        weight_mean_14=mean(weights),
        weight_sd_14=pstdev(weights),
        weight_change_first_to_last_14=weights[-1] - weights[0],
    )
