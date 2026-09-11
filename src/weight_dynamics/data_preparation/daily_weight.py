"""Aggregate one user's observations into a complete local-date calendar."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from statistics import mean
from uuid import UUID
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


@dataclass(frozen=True, slots=True)
class WeightObservation:
    """One observation, independent of database and API implementation."""

    user_id: UUID
    measured_at: datetime
    weight_kg: Decimal

    def __post_init__(self) -> None:
        if self.measured_at.utcoffset() is None:
            raise ValueError("Measurement time must include a timezone.")

        if not isinstance(self.weight_kg, Decimal):
            raise TypeError("Weight must be a Decimal value.")

        if not self.weight_kg.is_finite() or not Decimal("20") <= self.weight_kg <= Decimal("500"):
            raise ValueError("Weight must be finite and between 20 and 500 kg.")


@dataclass(frozen=True, slots=True)
class DailyWeightRow:
    """A local calendar day with its mean observed weight, if available."""

    user_id: UUID
    record_date: date
    weight_kg: Decimal | None
    measurement_count: int


def build_daily_weight_series(
    observations: Iterable[WeightObservation],
    *,
    user_id: UUID,
    date_from: date,
    date_to: date,
    timezone_name: str,
) -> list[DailyWeightRow]:
    """Return daily means in an inclusive range, preserving missing days.

    All supplied observations must belong to user_id. Valid observations
    outside the local-date range are ignored. Duplicate instants within the
    range are rejected, including equivalent timestamps with different offsets.
    Daily means use 28 significant decimal digits, without display rounding.
    The function never reads the clock, fills gaps, or changes its inputs.
    """

    if type(date_from) is not date or type(date_to) is not date:
        raise TypeError("Date boundaries must be dates, not datetimes.")

    if date_from > date_to:
        raise ValueError("date_from must not be after date_to.")

    try:
        user_timezone = ZoneInfo(timezone_name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError("Unknown or unavailable IANA timezone.") from exc

    daily_weights: dict[date, list[Decimal]] = {}
    seen_instants: set[datetime] = set()

    for observation in observations:
        if observation.user_id != user_id:
            raise ValueError("All observations must belong to the requested user.")

        instant = observation.measured_at.astimezone(UTC)
        local_date = instant.astimezone(user_timezone).date()

        if not date_from <= local_date <= date_to:
            continue

        if instant in seen_instants:
            raise ValueError("Duplicate measurement timestamp in the selected range.")

        seen_instants.add(instant)
        daily_weights.setdefault(local_date, []).append(observation.weight_kg)

    rows: list[DailyWeightRow] = []

    with localcontext() as context:
        context.prec = 28
        context.rounding = ROUND_HALF_EVEN

        for day_offset in range((date_to - date_from).days + 1):
            record_date = date_from + timedelta(days=day_offset)
            weights = daily_weights.get(record_date, [])
            rows.append(
                DailyWeightRow(
                    user_id=user_id,
                    record_date=record_date,
                    weight_kg=mean(weights) if weights else None,
                    measurement_count=len(weights),
                )
            )

    return rows
