from datetime import date
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from weight_dynamics.db.models import DailyHealthRecord


class DailyHealthRecordRepository:
    """Provide database operations for daily health records."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def add(
        self,
        record: DailyHealthRecord,
    ) -> DailyHealthRecord:
        """Add a daily record and assign its database-generated fields."""

        self._session.add(record)
        self._session.flush()

        return record

    def get_by_id_for_user(
        self,
        record_id: UUID,
        user_id: UUID,
    ) -> DailyHealthRecord | None:
        """Find a daily record only when it belongs to the given user."""

        statement = select(DailyHealthRecord).where(
            DailyHealthRecord.id == record_id,
            DailyHealthRecord.user_id == user_id,
        )

        return self._session.scalar(statement)

    def get_by_date_for_user(
        self,
        record_date: date,
        user_id: UUID,
    ) -> DailyHealthRecord | None:
        """Find a user's daily record for one calendar date."""

        statement = select(DailyHealthRecord).where(
            DailyHealthRecord.record_date == record_date,
            DailyHealthRecord.user_id == user_id,
        )

        return self._session.scalar(statement)

    def list_for_user(
        self,
        user_id: UUID,
        *,
        recorded_from: date | None = None,
        recorded_to: date | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[DailyHealthRecord]:
        """Return a user's daily records from newest to oldest."""

        statement = select(DailyHealthRecord).where(
            DailyHealthRecord.user_id == user_id,
        )

        if recorded_from is not None:
            statement = statement.where(
                DailyHealthRecord.record_date >= recorded_from,
            )

        if recorded_to is not None:
            statement = statement.where(
                DailyHealthRecord.record_date <= recorded_to,
            )

        statement = (
            statement.order_by(
                DailyHealthRecord.record_date.desc(),
            )
            .limit(limit)
            .offset(offset)
        )

        return list(self._session.scalars(statement))

    def list_all_for_user(
        self,
        user_id: UUID,
        *,
        recorded_to: date | None = None,
    ) -> list[DailyHealthRecord]:
        """Return a user's complete daily health history oldest first."""

        statement = select(DailyHealthRecord).where(
            DailyHealthRecord.user_id == user_id,
        )

        if recorded_to is not None:
            statement = statement.where(
                DailyHealthRecord.record_date <= recorded_to,
            )

        statement = statement.order_by(
            DailyHealthRecord.record_date.asc(),
            DailyHealthRecord.id.asc(),
        )

        return list(self._session.scalars(statement))

    def count_for_user(
        self,
        user_id: UUID,
        *,
        recorded_from: date | None = None,
        recorded_to: date | None = None,
    ) -> int:
        """Count a user's daily records matching the date filters."""

        statement = select(
            func.count(DailyHealthRecord.id),
        ).where(
            DailyHealthRecord.user_id == user_id,
        )

        if recorded_from is not None:
            statement = statement.where(
                DailyHealthRecord.record_date >= recorded_from,
            )

        if recorded_to is not None:
            statement = statement.where(
                DailyHealthRecord.record_date <= recorded_to,
            )

        return self._session.scalar(statement) or 0

    def get_latest_for_user(
        self,
        user_id: UUID,
    ) -> DailyHealthRecord | None:
        """Return the user's most recent daily health record."""

        statement = (
            select(DailyHealthRecord)
            .where(DailyHealthRecord.user_id == user_id)
            .order_by(DailyHealthRecord.record_date.desc())
            .limit(1)
        )

        return self._session.scalar(statement)

    def delete(
        self,
        record: DailyHealthRecord,
    ) -> None:
        """Mark a daily record for deletion in the current transaction."""

        self._session.delete(record)
        self._session.flush()
