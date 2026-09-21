from datetime import datetime
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from weight_dynamics.db.models import WeightMeasurement


class WeightMeasurementRepository:
    """Provide database operations for weight measurements."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def add(
        self,
        measurement: WeightMeasurement,
    ) -> WeightMeasurement:
        """Add a measurement and assign its database-generated fields."""

        self._session.add(measurement)
        self._session.flush()

        return measurement

    def add_many(
        self,
        measurements: list[WeightMeasurement],
    ) -> list[WeightMeasurement]:
        """Add multiple measurements using one database flush."""

        self._session.add_all(measurements)
        self._session.flush()

        return measurements

    def get_by_id_for_user(
        self,
        measurement_id: UUID,
        user_id: UUID,
    ) -> WeightMeasurement | None:
        """Find a measurement only when it belongs to the given user."""

        statement = select(WeightMeasurement).where(
            WeightMeasurement.id == measurement_id,
            WeightMeasurement.user_id == user_id,
        )

        return self._session.scalar(statement)

    def list_for_user(
        self,
        user_id: UUID,
        *,
        measured_from: datetime | None = None,
        measured_to: datetime | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[WeightMeasurement]:
        """Return a user's measurements from newest to oldest."""

        statement = select(WeightMeasurement).where(
            WeightMeasurement.user_id == user_id,
        )

        if measured_from is not None:
            statement = statement.where(
                WeightMeasurement.measured_at >= measured_from,
            )

        if measured_to is not None:
            statement = statement.where(
                WeightMeasurement.measured_at <= measured_to,
            )

        statement = (
            statement.order_by(
                WeightMeasurement.measured_at.desc(),
            )
            .limit(limit)
            .offset(offset)
        )

        return list(self._session.scalars(statement))

    def list_all_for_user(
        self,
        user_id: UUID,
        *,
        measured_before: datetime | None = None,
    ) -> list[WeightMeasurement]:
        """Return a user's complete measurement history oldest first."""

        statement = select(WeightMeasurement).where(
            WeightMeasurement.user_id == user_id,
        )

        if measured_before is not None:
            statement = statement.where(
                WeightMeasurement.measured_at < measured_before,
            )

        statement = statement.order_by(
            WeightMeasurement.measured_at.asc(),
            WeightMeasurement.id.asc(),
        )

        return list(self._session.scalars(statement))

    def count_for_user(
        self,
        user_id: UUID,
        *,
        measured_from: datetime | None = None,
        measured_to: datetime | None = None,
    ) -> int:
        """Count a user's measurements matching the time filters."""

        statement = select(
            func.count(WeightMeasurement.id),
        ).where(
            WeightMeasurement.user_id == user_id,
        )

        if measured_from is not None:
            statement = statement.where(
                WeightMeasurement.measured_at >= measured_from,
            )

        if measured_to is not None:
            statement = statement.where(
                WeightMeasurement.measured_at <= measured_to,
            )

        return self._session.scalar(statement) or 0

    def get_latest_for_user(
        self,
        user_id: UUID,
    ) -> WeightMeasurement | None:
        """Return the user's most recent measurement."""

        statement = (
            select(WeightMeasurement)
            .where(WeightMeasurement.user_id == user_id)
            .order_by(WeightMeasurement.measured_at.desc())
            .limit(1)
        )

        return self._session.scalar(statement)

    def delete(
        self,
        measurement: WeightMeasurement,
    ) -> None:
        """Mark a measurement for deletion in the current transaction."""

        self._session.delete(measurement)
        self._session.flush()
