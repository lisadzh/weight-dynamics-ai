from datetime import datetime
from uuid import UUID

from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from weight_dynamics.db.models import WeightMeasurement
from weight_dynamics.repositories import WeightMeasurementRepository
from weight_dynamics.schemas import (
    WeightMeasurementCreate,
    WeightMeasurementUpdate,
)

MEASUREMENT_TIME_UNIQUE_CONSTRAINT = "uq_weight_measurements_user_measured_at"


class WeightMeasurementAlreadyExistsError(Exception):
    """Raised when a user already has a measurement at the same time."""


class WeightMeasurementNotFoundError(Exception):
    """Raised when a user's measurement cannot be found."""


class InvalidMeasurementDateRangeError(Exception):
    """Raised when the start of a time range is after its end."""


class WeightMeasurementService:
    """Coordinate weight measurement business rules and transactions."""

    def __init__(
        self,
        session: Session,
        repository: WeightMeasurementRepository | None = None,
    ) -> None:
        self._session = session
        self._measurements = (
            repository if repository is not None else WeightMeasurementRepository(session)
        )

    def create(
        self,
        user_id: UUID,
        request: WeightMeasurementCreate,
    ) -> WeightMeasurement:
        """Create and commit a manually entered measurement."""

        measurement = WeightMeasurement(
            user_id=user_id,
            measured_at=request.measured_at,
            weight_kg=request.weight_kg,
            source="manual",
            note=request.note,
        )

        try:
            self._measurements.add(measurement)
            self._session.commit()
        except IntegrityError as exc:
            self._session.rollback()

            if self._is_measurement_time_conflict(exc):
                raise WeightMeasurementAlreadyExistsError from exc

            raise
        except SQLAlchemyError:
            self._session.rollback()
            raise

        self._session.refresh(measurement)

        return measurement

    def get_measurement(
        self,
        user_id: UUID,
        measurement_id: UUID,
    ) -> WeightMeasurement:
        """Return one measurement belonging to the user."""

        measurement = self._measurements.get_by_id_for_user(
            measurement_id,
            user_id,
        )

        if measurement is None:
            raise WeightMeasurementNotFoundError

        return measurement

    def list_measurements(
        self,
        user_id: UUID,
        *,
        measured_from: datetime | None = None,
        measured_to: datetime | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[WeightMeasurement], int]:
        """Return a filtered page and total number of matching records."""

        if measured_from is not None and measured_to is not None and measured_from > measured_to:
            raise InvalidMeasurementDateRangeError

        measurements = self._measurements.list_for_user(
            user_id,
            measured_from=measured_from,
            measured_to=measured_to,
            limit=limit,
            offset=offset,
        )
        total = self._measurements.count_for_user(
            user_id,
            measured_from=measured_from,
            measured_to=measured_to,
        )

        return measurements, total

    def get_latest(
        self,
        user_id: UUID,
    ) -> WeightMeasurement | None:
        """Return the user's most recent measurement, if one exists."""

        return self._measurements.get_latest_for_user(user_id)

    def update(
        self,
        user_id: UUID,
        measurement_id: UUID,
        request: WeightMeasurementUpdate,
    ) -> WeightMeasurement:
        """Update and commit fields of a user's measurement."""

        measurement = self.get_measurement(
            user_id,
            measurement_id,
        )

        for field_name, value in request.model_dump(
            exclude_unset=True,
        ).items():
            setattr(measurement, field_name, value)

        try:
            self._session.commit()
        except IntegrityError as exc:
            self._session.rollback()

            if self._is_measurement_time_conflict(exc):
                raise WeightMeasurementAlreadyExistsError from exc

            raise
        except SQLAlchemyError:
            self._session.rollback()
            raise

        self._session.refresh(measurement)

        return measurement

    def delete(
        self,
        user_id: UUID,
        measurement_id: UUID,
    ) -> None:
        """Delete and commit a user's measurement."""

        measurement = self.get_measurement(
            user_id,
            measurement_id,
        )

        try:
            self._measurements.delete(measurement)
            self._session.commit()
        except SQLAlchemyError:
            self._session.rollback()
            raise

    @staticmethod
    def _is_measurement_time_conflict(
        error: IntegrityError,
    ) -> bool:
        """Identify the measurement timestamp uniqueness constraint."""

        diagnostic = getattr(error.orig, "diag", None)
        constraint_name = getattr(
            diagnostic,
            "constraint_name",
            None,
        )

        return constraint_name == MEASUREMENT_TIME_UNIQUE_CONSTRAINT
