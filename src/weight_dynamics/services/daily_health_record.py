from collections.abc import Callable
from datetime import UTC, date, datetime
from uuid import UUID
from zoneinfo import ZoneInfo

from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from weight_dynamics.db.models import DailyHealthRecord
from weight_dynamics.repositories import DailyHealthRecordRepository
from weight_dynamics.schemas import (
    DailyHealthRecordCreate,
    DailyHealthRecordUpdate,
)
from weight_dynamics.schemas.daily_health_record import OBSERVATION_FIELDS

DAILY_RECORD_DATE_UNIQUE_CONSTRAINT = "uq_daily_health_records_user_record_date"


def utc_now() -> datetime:
    """Return the current timezone-aware UTC datetime."""

    return datetime.now(UTC)


class DailyHealthRecordDateInFutureError(Exception):
    """Raised when a record date is in the user's future."""


class DailyHealthRecordAlreadyExistsError(Exception):
    """Raised when a user already has a record for the given date."""


class DailyHealthRecordNotFoundError(Exception):
    """Raised when a user's daily health record cannot be found."""


class InvalidDailyHealthRecordDateRangeError(Exception):
    """Raised when the beginning of a date range is after its end."""


class DailyHealthRecordObservationRequiredError(Exception):
    """Raised when an update would remove every health observation."""


class DailyHealthRecordService:
    """Coordinate daily health record business rules and transactions."""

    def __init__(
        self,
        session: Session,
        repository: DailyHealthRecordRepository | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._session = session
        self._records = (
            repository if repository is not None else DailyHealthRecordRepository(session)
        )
        self._clock = clock if clock is not None else utc_now

    def create(
        self,
        user_id: UUID,
        request: DailyHealthRecordCreate,
        *,
        timezone_name: str = "UTC",
    ) -> DailyHealthRecord:
        """Create and commit a manually entered daily health record."""

        self._validate_record_date(
            request.record_date,
            timezone_name,
        )

        record = DailyHealthRecord(
            user_id=user_id,
            source="manual",
            **request.model_dump(),
        )

        try:
            self._records.add(record)
            self._session.commit()
        except IntegrityError as exc:
            self._session.rollback()

            if self._is_record_date_conflict(exc):
                raise DailyHealthRecordAlreadyExistsError from exc

            raise
        except SQLAlchemyError:
            self._session.rollback()
            raise

        self._session.refresh(record)

        return record

    def get_record(
        self,
        user_id: UUID,
        record_id: UUID,
    ) -> DailyHealthRecord:
        """Return one daily record belonging to the user."""

        record = self._records.get_by_id_for_user(
            record_id,
            user_id,
        )

        if record is None:
            raise DailyHealthRecordNotFoundError

        return record

    def list_records(
        self,
        user_id: UUID,
        *,
        recorded_from: date | None = None,
        recorded_to: date | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[DailyHealthRecord], int]:
        """Return a filtered page and total number of matching records."""

        if recorded_from is not None and recorded_to is not None and recorded_from > recorded_to:
            raise InvalidDailyHealthRecordDateRangeError

        records = self._records.list_for_user(
            user_id,
            recorded_from=recorded_from,
            recorded_to=recorded_to,
            limit=limit,
            offset=offset,
        )
        total = self._records.count_for_user(
            user_id,
            recorded_from=recorded_from,
            recorded_to=recorded_to,
        )

        return records, total

    def get_latest(
        self,
        user_id: UUID,
    ) -> DailyHealthRecord | None:
        """Return the user's most recent daily record, if one exists."""

        return self._records.get_latest_for_user(user_id)

    def update(
        self,
        user_id: UUID,
        record_id: UUID,
        request: DailyHealthRecordUpdate,
        *,
        timezone_name: str = "UTC",
    ) -> DailyHealthRecord:
        """Update and commit fields of a user's daily health record."""

        record = self.get_record(
            user_id,
            record_id,
        )
        changes = request.model_dump(exclude_unset=True)
        updated_record_date = changes.get("record_date")

        if updated_record_date is not None:
            self._validate_record_date(
                updated_record_date,
                timezone_name,
            )

        if not self._has_observation_after_update(
            record,
            changes,
        ):
            raise DailyHealthRecordObservationRequiredError

        for field_name, value in changes.items():
            setattr(record, field_name, value)

        try:
            self._session.commit()
        except IntegrityError as exc:
            self._session.rollback()

            if self._is_record_date_conflict(exc):
                raise DailyHealthRecordAlreadyExistsError from exc

            raise
        except SQLAlchemyError:
            self._session.rollback()
            raise

        self._session.refresh(record)

        return record

    def delete(
        self,
        user_id: UUID,
        record_id: UUID,
    ) -> None:
        """Delete and commit a user's daily health record."""

        record = self.get_record(
            user_id,
            record_id,
        )

        try:
            self._records.delete(record)
            self._session.commit()
        except SQLAlchemyError:
            self._session.rollback()
            raise

    def _validate_record_date(
        self,
        record_date: date,
        timezone_name: str,
    ) -> None:
        """Reject dates after today in the user's timezone."""

        current_date = self._clock().astimezone(ZoneInfo(timezone_name)).date()

        if record_date > current_date:
            raise DailyHealthRecordDateInFutureError

    @staticmethod
    def _has_observation_after_update(
        record: DailyHealthRecord,
        changes: dict[str, object],
    ) -> bool:
        """Check the final observation state before applying an update."""

        return any(
            changes.get(
                field_name,
                getattr(record, field_name),
            )
            is not None
            for field_name in OBSERVATION_FIELDS
        )

    @staticmethod
    def _is_record_date_conflict(
        error: IntegrityError,
    ) -> bool:
        """Identify the daily record date uniqueness constraint."""

        diagnostic = getattr(error.orig, "diag", None)
        constraint_name = getattr(
            diagnostic,
            "constraint_name",
            None,
        )

        return constraint_name == DAILY_RECORD_DATE_UNIQUE_CONSTRAINT
