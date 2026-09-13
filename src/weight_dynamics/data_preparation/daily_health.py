"""Build a complete calendar of daily health and lifestyle observations."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from uuid import UUID

DECIMAL_FIELD_RANGES = (
    ("calories_kcal", Decimal("0"), Decimal("20000")),
    ("protein_g", Decimal("0"), Decimal("2000")),
    ("carbohydrates_g", Decimal("0"), Decimal("2000")),
    ("fat_g", Decimal("0"), Decimal("2000")),
)

INTEGER_FIELD_RANGES = (
    ("water_ml", 0, 20000),
    ("steps", 0, 200000),
    ("active_minutes", 0, 1440),
    ("sleep_minutes", 0, 1440),
    ("stress_level", 1, 5),
)

OBSERVATION_FIELD_NAMES = tuple(
    field_name
    for field_name, *_ in (
        *DECIMAL_FIELD_RANGES,
        *INTEGER_FIELD_RANGES,
    )
)


def _validate_decimal_field(
    field_name: str,
    value: Decimal | None,
    minimum: Decimal,
    maximum: Decimal,
) -> None:
    """Validate one optional decimal observation."""

    if value is None:
        return

    if not isinstance(value, Decimal):
        raise TypeError(f"{field_name} must be a Decimal value.")

    if not value.is_finite() or not minimum <= value <= maximum:
        raise ValueError(f"{field_name} must be finite and between {minimum} and {maximum}.")


def _validate_integer_field(
    field_name: str,
    value: int | None,
    minimum: int,
    maximum: int,
) -> None:
    """Validate one optional integer observation."""

    if value is None:
        return

    if type(value) is not int:
        raise TypeError(f"{field_name} must be an integer value.")

    if not minimum <= value <= maximum:
        raise ValueError(f"{field_name} must be between {minimum} and {maximum}.")


@dataclass(frozen=True, slots=True)
class DailyHealthObservation:
    """One health record independent of database and API implementation."""

    user_id: UUID
    record_date: date
    calories_kcal: Decimal | None = None
    protein_g: Decimal | None = None
    carbohydrates_g: Decimal | None = None
    fat_g: Decimal | None = None
    water_ml: int | None = None
    steps: int | None = None
    active_minutes: int | None = None
    sleep_minutes: int | None = None
    stress_level: int | None = None

    def __post_init__(self) -> None:
        if type(self.record_date) is not date:
            raise TypeError("Record date must be a date, not a datetime.")

        for field_name, minimum, maximum in DECIMAL_FIELD_RANGES:
            _validate_decimal_field(
                field_name,
                getattr(self, field_name),
                minimum,
                maximum,
            )

        for field_name, minimum, maximum in INTEGER_FIELD_RANGES:
            _validate_integer_field(
                field_name,
                getattr(self, field_name),
                minimum,
                maximum,
            )

        if not any(getattr(self, field_name) is not None for field_name in OBSERVATION_FIELD_NAMES):
            raise ValueError("At least one health observation is required.")


@dataclass(frozen=True, slots=True)
class DailyHealthRow:
    """One calendar day with optional health and lifestyle observations."""

    user_id: UUID
    record_date: date
    calories_kcal: Decimal | None = None
    protein_g: Decimal | None = None
    carbohydrates_g: Decimal | None = None
    fat_g: Decimal | None = None
    water_ml: int | None = None
    steps: int | None = None
    active_minutes: int | None = None
    sleep_minutes: int | None = None
    stress_level: int | None = None
    has_record: bool = False


def build_daily_health_series(
    observations: Iterable[DailyHealthObservation],
    *,
    user_id: UUID,
    date_from: date,
    date_to: date,
) -> list[DailyHealthRow]:
    """Return a complete inclusive calendar without imputing missing values."""

    if type(date_from) is not date or type(date_to) is not date:
        raise TypeError("Date boundaries must be dates, not datetimes.")

    if date_from > date_to:
        raise ValueError("date_from must not be after date_to.")

    observations_by_date: dict[date, DailyHealthObservation] = {}

    for observation in observations:
        if observation.user_id != user_id:
            raise ValueError("All observations must belong to the requested user.")

        if not date_from <= observation.record_date <= date_to:
            continue

        if observation.record_date in observations_by_date:
            raise ValueError("Duplicate daily health record date in the selected range.")

        observations_by_date[observation.record_date] = observation

    rows: list[DailyHealthRow] = []

    for day_offset in range((date_to - date_from).days + 1):
        record_date = date_from + timedelta(days=day_offset)
        observation = observations_by_date.get(record_date)

        if observation is None:
            rows.append(
                DailyHealthRow(
                    user_id=user_id,
                    record_date=record_date,
                )
            )
            continue

        rows.append(
            DailyHealthRow(
                user_id=user_id,
                record_date=record_date,
                calories_kcal=observation.calories_kcal,
                protein_g=observation.protein_g,
                carbohydrates_g=observation.carbohydrates_g,
                fat_g=observation.fat_g,
                water_ml=observation.water_ml,
                steps=observation.steps,
                active_minutes=observation.active_minutes,
                sleep_minutes=observation.sleep_minutes,
                stress_level=observation.stress_level,
                has_record=True,
            )
        )

    return rows
