from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from sqlalchemy.exc import IntegrityError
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


def add_many(
    self,
    measurements: list[WeightMeasurement],
) -> list[WeightMeasurement]:
    """Add multiple measurements using one database flush."""

    self._session.add_all(measurements)
    self._session.flush()

    return measurements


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


def test_add_many_persists_measurements_as_one_batch(
    db_session: Session,
) -> None:
    """Multiple measurements should be inserted with generated identifiers."""

    user = create_user(
        db_session,
        email="measurement.batch@example.com",
    )
    repository = WeightMeasurementRepository(db_session)
    measurements = [
        WeightMeasurement(
            user_id=user.id,
            measured_at=BASE_TIME,
            weight_kg=Decimal("74.30"),
            source="csv",
        ),
        WeightMeasurement(
            user_id=user.id,
            measured_at=BASE_TIME + timedelta(days=1),
            weight_kg=Decimal("74.00"),
            source="csv",
        ),
    ]

    added_measurements = repository.add_many(measurements)
    db_session.commit()
    db_session.expire_all()

    stored_measurements = repository.list_for_user(user.id)

    assert added_measurements is measurements
    assert all(measurement.id is not None for measurement in measurements)
    assert [measurement.weight_kg for measurement in stored_measurements] == [
        Decimal("74.00"),
        Decimal("74.30"),
    ]
    assert all(measurement.source == "csv" for measurement in stored_measurements)


def test_add_many_can_be_rolled_back_after_batch_conflict(
    db_session: Session,
) -> None:
    """A timestamp conflict should allow the entire pending batch to roll back."""

    user = create_user(
        db_session,
        email="measurement.batch.conflict@example.com",
    )
    user_id = user.id
    repository = WeightMeasurementRepository(db_session)
    measurements = [
        WeightMeasurement(
            user_id=user_id,
            measured_at=BASE_TIME,
            weight_kg=Decimal("74.30"),
            source="csv",
        ),
        WeightMeasurement(
            user_id=user_id,
            measured_at=BASE_TIME,
            weight_kg=Decimal("74.00"),
            source="csv",
        ),
    ]

    with pytest.raises(IntegrityError):
        repository.add_many(measurements)

    db_session.rollback()

    assert repository.count_for_user(user_id) == 0


def test_list_all_returns_complete_user_history_before_boundary_oldest_first(
    db_session: Session,
) -> None:
    user = create_user(
        db_session,
        email="measurement.history@example.com",
    )
    other_user = create_user(
        db_session,
        email="measurement.history.other@example.com",
    )
    repository = WeightMeasurementRepository(db_session)
    history_size = 101
    measured_before = BASE_TIME + timedelta(days=history_size)

    for day_offset in reversed(range(history_size)):
        add_measurement(
            repository,
            user=user,
            measured_at=BASE_TIME + timedelta(days=day_offset),
            weight_kg="74.00",
        )

    add_measurement(
        repository,
        user=user,
        measured_at=measured_before,
        weight_kg="73.00",
    )
    add_measurement(
        repository,
        user=other_user,
        measured_at=BASE_TIME + timedelta(days=50),
        weight_kg="90.00",
    )
    db_session.commit()

    measurements = repository.list_all_for_user(
        user.id,
        measured_before=measured_before,
    )

    assert len(measurements) == history_size
    assert [measurement.measured_at for measurement in measurements] == [
        BASE_TIME + timedelta(days=day_offset) for day_offset in range(history_size)
    ]
    assert all(measurement.user_id == user.id for measurement in measurements)
