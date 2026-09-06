from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from sqlalchemy.orm import Session

from weight_dynamics.db.models import User, WeightMeasurement
from weight_dynamics.repositories import (
    UserRepository,
    WeightMeasurementRepository,
)

pytestmark = pytest.mark.integration

BASE_TIME = datetime(2026, 9, 1, 7, 0, tzinfo=UTC)


def create_user(
    session: Session,
    *,
    email: str,
) -> User:
    """Create a database user for a repository test."""

    user = User(
        email=email,
        password_hash="test-password-hash",
    )
    UserRepository(session).add(user)

    return user


def add_measurement(
    repository: WeightMeasurementRepository,
    *,
    user: User,
    measured_at: datetime,
    weight_kg: str,
) -> WeightMeasurement:
    """Create a measurement through the repository."""

    measurement = WeightMeasurement(
        user_id=user.id,
        measured_at=measured_at,
        weight_kg=Decimal(weight_kg),
    )

    return repository.add(measurement)


def test_get_by_id_is_scoped_to_measurement_owner(
    db_session: Session,
) -> None:
    owner = create_user(
        db_session,
        email="measurement.owner@example.com",
    )
    other_user = create_user(
        db_session,
        email="measurement.other@example.com",
    )
    repository = WeightMeasurementRepository(db_session)

    measurement = add_measurement(
        repository,
        user=owner,
        measured_at=BASE_TIME,
        weight_kg="74.30",
    )
    db_session.commit()
    db_session.expire_all()

    owned_measurement = repository.get_by_id_for_user(
        measurement.id,
        owner.id,
    )
    foreign_measurement = repository.get_by_id_for_user(
        measurement.id,
        other_user.id,
    )

    assert owned_measurement is not None
    assert owned_measurement.id == measurement.id
    assert foreign_measurement is None


def test_list_returns_only_user_measurements_newest_first(
    db_session: Session,
) -> None:
    user = create_user(
        db_session,
        email="measurement.list@example.com",
    )
    other_user = create_user(
        db_session,
        email="measurement.list.other@example.com",
    )
    repository = WeightMeasurementRepository(db_session)

    add_measurement(
        repository,
        user=user,
        measured_at=BASE_TIME,
        weight_kg="74.30",
    )
    add_measurement(
        repository,
        user=user,
        measured_at=BASE_TIME + timedelta(days=1),
        weight_kg="74.00",
    )
    add_measurement(
        repository,
        user=user,
        measured_at=BASE_TIME + timedelta(days=2),
        weight_kg="73.80",
    )
    add_measurement(
        repository,
        user=other_user,
        measured_at=BASE_TIME + timedelta(days=3),
        weight_kg="90.00",
    )
    db_session.commit()

    measurements = repository.list_for_user(user.id)

    assert [measurement.weight_kg for measurement in measurements] == [
        Decimal("73.80"),
        Decimal("74.00"),
        Decimal("74.30"),
    ]
    assert all(measurement.user_id == user.id for measurement in measurements)


def test_list_filters_paginates_and_counts_measurements(
    db_session: Session,
) -> None:
    user = create_user(
        db_session,
        email="measurement.filters@example.com",
    )
    repository = WeightMeasurementRepository(db_session)

    for day_offset, weight in enumerate(
        ["74.30", "74.00", "73.80"],
    ):
        add_measurement(
            repository,
            user=user,
            measured_at=BASE_TIME + timedelta(days=day_offset),
            weight_kg=weight,
        )

    db_session.commit()

    measured_from = BASE_TIME + timedelta(days=1)
    measured_to = BASE_TIME + timedelta(days=2)

    total = repository.count_for_user(
        user.id,
        measured_from=measured_from,
        measured_to=measured_to,
    )
    page = repository.list_for_user(
        user.id,
        measured_from=measured_from,
        measured_to=measured_to,
        limit=1,
        offset=1,
    )

    assert total == 2
    assert len(page) == 1
    assert page[0].measured_at == measured_from
    assert page[0].weight_kg == Decimal("74.00")


def test_get_latest_returns_most_recent_user_measurement(
    db_session: Session,
) -> None:
    user = create_user(
        db_session,
        email="measurement.latest@example.com",
    )
    empty_user = create_user(
        db_session,
        email="measurement.empty@example.com",
    )
    repository = WeightMeasurementRepository(db_session)

    add_measurement(
        repository,
        user=user,
        measured_at=BASE_TIME,
        weight_kg="74.30",
    )
    expected_latest = add_measurement(
        repository,
        user=user,
        measured_at=BASE_TIME + timedelta(days=1),
        weight_kg="74.00",
    )
    db_session.commit()

    latest = repository.get_latest_for_user(user.id)

    assert latest is not None
    assert latest.id == expected_latest.id
    assert repository.get_latest_for_user(empty_user.id) is None


def test_delete_removes_measurement(
    db_session: Session,
) -> None:
    user = create_user(
        db_session,
        email="measurement.delete@example.com",
    )
    repository = WeightMeasurementRepository(db_session)

    measurement = add_measurement(
        repository,
        user=user,
        measured_at=BASE_TIME,
        weight_kg="74.30",
    )
    db_session.commit()

    measurement_id = measurement.id

    repository.delete(measurement)
    db_session.commit()

    assert (
        repository.get_by_id_for_user(
            measurement_id,
            user.id,
        )
        is None
    )
