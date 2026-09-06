from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from sqlalchemy.orm import Session

from weight_dynamics.db.models import User
from weight_dynamics.repositories import (
    UserRepository,
    WeightMeasurementRepository,
)
from weight_dynamics.schemas import (
    WeightMeasurementCreate,
    WeightMeasurementUpdate,
)
from weight_dynamics.services import (
    InvalidMeasurementDateRangeError,
    WeightMeasurementAlreadyExistsError,
    WeightMeasurementNotFoundError,
    WeightMeasurementService,
)

pytestmark = pytest.mark.integration

BASE_TIME = datetime(2026, 9, 1, 7, 0, tzinfo=UTC)


def create_user(
    session: Session,
    *,
    email: str,
) -> User:
    """Create a user for a weight measurement service test."""

    user = User(
        email=email,
        password_hash="test-password-hash",
    )
    UserRepository(session).add(user)

    return user


def measurement_request(
    *,
    measured_at: datetime = BASE_TIME,
    weight_kg: str = "74.30",
    note: str | None = None,
) -> WeightMeasurementCreate:
    """Build a valid measurement request."""

    return WeightMeasurementCreate(
        measured_at=measured_at,
        weight_kg=Decimal(weight_kg),
        note=note,
    )


def test_create_assigns_user_and_manual_source(
    db_session: Session,
) -> None:
    user = create_user(
        db_session,
        email="service.create@example.com",
    )
    service = WeightMeasurementService(db_session)

    measurement = service.create(
        user.id,
        measurement_request(note="Morning"),
    )

    assert measurement.user_id == user.id
    assert measurement.source == "manual"
    assert measurement.weight_kg == Decimal("74.30")
    assert measurement.note == "Morning"
    assert measurement.created_at is not None


def test_create_translates_duplicate_time_and_rolls_back(
    db_session: Session,
) -> None:
    user = create_user(
        db_session,
        email="service.duplicate@example.com",
    )
    service = WeightMeasurementService(db_session)

    service.create(
        user.id,
        measurement_request(),
    )

    with pytest.raises(WeightMeasurementAlreadyExistsError):
        service.create(
            user.id,
            measurement_request(weight_kg="74.10"),
        )

    repository = WeightMeasurementRepository(db_session)

    assert repository.count_for_user(user.id) == 1

    later_measurement = service.create(
        user.id,
        measurement_request(
            measured_at=BASE_TIME + timedelta(days=1),
            weight_kg="74.00",
        ),
    )

    assert later_measurement.weight_kg == Decimal("74.00")


def test_list_filters_paginates_and_returns_total(
    db_session: Session,
) -> None:
    user = create_user(
        db_session,
        email="service.list@example.com",
    )
    service = WeightMeasurementService(db_session)

    for day_offset, weight in enumerate(
        ["74.30", "74.00", "73.80"],
    ):
        service.create(
            user.id,
            measurement_request(
                measured_at=BASE_TIME + timedelta(days=day_offset),
                weight_kg=weight,
            ),
        )

    measured_from = BASE_TIME + timedelta(days=1)
    measured_to = BASE_TIME + timedelta(days=2)

    measurements, total = service.list_measurements(
        user.id,
        measured_from=measured_from,
        measured_to=measured_to,
        limit=1,
        offset=0,
    )

    assert total == 2
    assert len(measurements) == 1
    assert measurements[0].weight_kg == Decimal("73.80")


def test_get_latest_returns_latest_measurement(
    db_session: Session,
) -> None:
    user = create_user(
        db_session,
        email="service.latest@example.com",
    )
    empty_user = create_user(
        db_session,
        email="service.latest.empty@example.com",
    )
    service = WeightMeasurementService(db_session)

    service.create(
        user.id,
        measurement_request(),
    )
    expected_latest = service.create(
        user.id,
        measurement_request(
            measured_at=BASE_TIME + timedelta(days=1),
            weight_kg="74.00",
        ),
    )

    latest = service.get_latest(user.id)

    assert latest is not None
    assert latest.id == expected_latest.id
    assert service.get_latest(empty_user.id) is None


def test_get_measurement_hides_foreign_record(
    db_session: Session,
) -> None:
    owner = create_user(
        db_session,
        email="service.owner@example.com",
    )
    other_user = create_user(
        db_session,
        email="service.foreign@example.com",
    )
    service = WeightMeasurementService(db_session)

    measurement = service.create(
        owner.id,
        measurement_request(),
    )

    with pytest.raises(WeightMeasurementNotFoundError):
        service.get_measurement(
            other_user.id,
            measurement.id,
        )


def test_update_changes_only_requested_fields(
    db_session: Session,
) -> None:
    user = create_user(
        db_session,
        email="service.update@example.com",
    )
    service = WeightMeasurementService(db_session)

    measurement = service.create(
        user.id,
        measurement_request(note="Initial note"),
    )

    updated = service.update(
        user.id,
        measurement.id,
        WeightMeasurementUpdate(
            weight_kg=Decimal("73.95"),
            note=None,
        ),
    )

    assert updated.weight_kg == Decimal("73.95")
    assert updated.measured_at == BASE_TIME
    assert updated.note is None
    assert updated.source == "manual"


def test_update_duplicate_time_rolls_back_original_values(
    db_session: Session,
) -> None:
    user = create_user(
        db_session,
        email="service.update.duplicate@example.com",
    )
    service = WeightMeasurementService(db_session)

    first = service.create(
        user.id,
        measurement_request(),
    )
    second_time = BASE_TIME + timedelta(days=1)
    second = service.create(
        user.id,
        measurement_request(
            measured_at=second_time,
            weight_kg="74.00",
        ),
    )

    with pytest.raises(WeightMeasurementAlreadyExistsError):
        service.update(
            user.id,
            second.id,
            WeightMeasurementUpdate(
                measured_at=first.measured_at,
            ),
        )

    unchanged = service.get_measurement(
        user.id,
        second.id,
    )

    assert unchanged.measured_at == second_time
    assert unchanged.weight_kg == Decimal("74.00")


def test_delete_enforces_ownership_and_removes_record(
    db_session: Session,
) -> None:
    owner = create_user(
        db_session,
        email="service.delete.owner@example.com",
    )
    other_user = create_user(
        db_session,
        email="service.delete.other@example.com",
    )
    service = WeightMeasurementService(db_session)

    measurement = service.create(
        owner.id,
        measurement_request(),
    )

    with pytest.raises(WeightMeasurementNotFoundError):
        service.delete(
            other_user.id,
            measurement.id,
        )

    assert (
        service.get_measurement(
            owner.id,
            measurement.id,
        ).id
        == measurement.id
    )

    service.delete(
        owner.id,
        measurement.id,
    )

    with pytest.raises(WeightMeasurementNotFoundError):
        service.get_measurement(
            owner.id,
            measurement.id,
        )


def test_list_rejects_reversed_date_range(
    db_session: Session,
) -> None:
    user = create_user(
        db_session,
        email="service.range@example.com",
    )
    service = WeightMeasurementService(db_session)

    with pytest.raises(InvalidMeasurementDateRangeError):
        service.list_measurements(
            user.id,
            measured_from=BASE_TIME + timedelta(days=1),
            measured_to=BASE_TIME,
        )
