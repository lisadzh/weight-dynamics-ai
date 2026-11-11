from collections import defaultdict
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from weight_dynamics.db.models.activity_import import (
    ACTIVITY_DAY_UNIQUE,
    ActivityImport,
    ActivityImportDay,
)

if TYPE_CHECKING:
    from weight_dynamics.data_preparation.activity_csv import ActivityCSV


class ActivityDateConflictError(Exception):
    """At least one date has already been imported for this account."""


class ActivityImportInvalidError(ValueError):
    """A parsed batch cannot be accepted by the application."""


class ActivityImportService:
    def __init__(self, session: Session) -> None:
        self._session = session

    def save(
        self,
        user_id: UUID,
        bundle: "ActivityCSV",
        *,
        received_at: datetime,
    ) -> ActivityImport:
        """Save a validated batch atomically, without replacing previously stored dates."""
        if received_at.utcoffset() is None:
            raise ValueError("Import receipt time must be timezone-aware.")
        received_at = received_at.astimezone(UTC)
        if bundle.subject_id != str(user_id):
            raise ActivityImportInvalidError("Activity batch owner does not match the account.")

        minutes: dict[date, dict[str, float]] = defaultdict(dict)
        declared: dict[date, datetime] = {}
        for event in bundle.days:
            if event.subject_id != str(user_id):
                raise ActivityImportInvalidError("Activity row owner does not match the account.")
            day = event.observation_date
            available_at = event.available_at.astimezone(UTC)
            if available_at > received_at:
                raise ActivityImportInvalidError("CSV availability cannot be after server receipt.")
            if day in declared and declared[day] != available_at:
                raise ActivityImportInvalidError("Inconsistent availability within a CSV day.")
            if event.metric in minutes[day]:
                raise ActivityImportInvalidError("Duplicate category within a CSV day.")
            declared[day] = available_at
            minutes[day][event.metric] = event.minutes

        if not minutes or len(minutes) != bundle.source_rows:
            raise ActivityImportInvalidError("Activity day count does not match the CSV.")

        batch = ActivityImport(
            id=uuid4(),
            user_id=user_id,
            source_kind=bundle.source_kind,
            source_name=bundle.source_name,
            source_sha256=bundle.source_sha256,
            availability_basis=bundle.availability_basis,
            timezone_name=bundle.timezone_name,
            received_at=received_at,
            source_rows=bundle.source_rows,
        )

        try:
            conflict = self._session.scalar(
                select(ActivityImportDay.observation_date)
                .where(
                    ActivityImportDay.user_id == user_id,
                    ActivityImportDay.observation_date.in_(minutes),
                )
                .limit(1)
            )
            if conflict is not None:
                raise ActivityDateConflictError

            self._session.add(batch)
            self._session.flush()
            self._session.add_all(
                ActivityImportDay(
                    import_id=batch.id,
                    user_id=user_id,
                    observation_date=day,
                    declared_available_at=declared[day],
                    **values,
                )
                for day, values in minutes.items()
            )
            self._session.commit()
        except IntegrityError as exc:
            self._session.rollback()
            constraint = getattr(getattr(exc.orig, "diag", None), "constraint_name", None)
            if constraint == ACTIVITY_DAY_UNIQUE:
                raise ActivityDateConflictError from exc
            raise
        except (SQLAlchemyError, ActivityDateConflictError):
            self._session.rollback()
            raise

        return batch

    def get(self, user_id: UUID, import_id: UUID) -> ActivityImport | None:
        """Return batch metadata only to its owner."""
        return self._session.scalar(
            select(ActivityImport).where(
                ActivityImport.user_id == user_id,
                ActivityImport.id == import_id,
            )
        )
