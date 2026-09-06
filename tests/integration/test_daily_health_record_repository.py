from datetime import date
from uuid import UUID

import pytest
from sqlalchemy.orm import Session

from weight_dynamics.db.models import DailyHealthRecord, User
from weight_dynamics.repositories import DailyHealthRecordRepository

pytestmark = pytest.mark.integration


def create_user(
    session: Session,
    email: str,
) -> User:
    """Create a database user required by health record foreign keys."""

    user = User(
        email=email,
        password_hash="test-password-hash",
    )
    session.add(user)
    session.flush()

    return user


def add_record(
    repository: DailyHealthRecordRepository,
    user_id: UUID,
    record_date: date,
    *,
    steps: int = 5000,
) -> DailyHealthRecord:
    """Create one daily record for repository tests."""

    return repository.add(
        DailyHealthRecord(
            user_id=user_id,
            record_date=record_date,
            steps=steps,
        )
    )


def test_add_persists_daily_health_record(
    db_session: Session,
) -> None:
    user = create_user(
        db_session,
        "daily-add@example.com",
    )
    repository = DailyHealthRecordRepository(db_session)

    record = add_record(
        repository,
        user.id,
        date(2026, 9, 1),
        steps=7500,
    )

    assert record.id is not None
    assert record.source == "manual"
    assert db_session.get(DailyHealthRecord, record.id) is record


def test_get_by_id_enforces_user_ownership(
    db_session: Session,
) -> None:
    owner = create_user(
        db_session,
        "daily-owner@example.com",
    )
    other_user = create_user(
        db_session,
        "daily-other@example.com",
    )
    repository = DailyHealthRecordRepository(db_session)

    record = add_record(
        repository,
        owner.id,
        date(2026, 9, 2),
    )

    assert repository.get_by_id_for_user(record.id, owner.id) is record
    assert repository.get_by_id_for_user(record.id, other_user.id) is None


def test_get_by_date_enforces_user_ownership(
    db_session: Session,
) -> None:
    owner = create_user(
        db_session,
        "daily-date-owner@example.com",
    )
    other_user = create_user(
        db_session,
        "daily-date-other@example.com",
    )
    repository = DailyHealthRecordRepository(db_session)
    record_date = date(2026, 9, 3)

    record = add_record(
        repository,
        owner.id,
        record_date,
    )

    assert repository.get_by_date_for_user(record_date, owner.id) is record
    assert repository.get_by_date_for_user(record_date, other_user.id) is None


def test_list_filters_orders_and_paginates_records(
    db_session: Session,
) -> None:
    owner = create_user(
        db_session,
        "daily-list-owner@example.com",
    )
    other_user = create_user(
        db_session,
        "daily-list-other@example.com",
    )
    repository = DailyHealthRecordRepository(db_session)

    first = add_record(
        repository,
        owner.id,
        date(2026, 9, 1),
    )
    second = add_record(
        repository,
        owner.id,
        date(2026, 9, 2),
    )
    add_record(
        repository,
        owner.id,
        date(2026, 9, 3),
    )
    add_record(
        repository,
        other_user.id,
        date(2026, 9, 2),
    )

    records = repository.list_for_user(
        owner.id,
        recorded_from=date(2026, 9, 1),
        recorded_to=date(2026, 9, 3),
        limit=2,
        offset=1,
    )

    assert [record.id for record in records] == [
        second.id,
        first.id,
    ]


def test_count_applies_user_and_date_filters(
    db_session: Session,
) -> None:
    owner = create_user(
        db_session,
        "daily-count-owner@example.com",
    )
    other_user = create_user(
        db_session,
        "daily-count-other@example.com",
    )
    repository = DailyHealthRecordRepository(db_session)

    add_record(repository, owner.id, date(2026, 9, 1))
    add_record(repository, owner.id, date(2026, 9, 2))
    add_record(repository, owner.id, date(2026, 9, 3))
    add_record(repository, other_user.id, date(2026, 9, 3))

    count = repository.count_for_user(
        owner.id,
        recorded_from=date(2026, 9, 2),
        recorded_to=date(2026, 9, 3),
    )

    assert count == 2


def test_get_latest_returns_most_recent_user_record(
    db_session: Session,
) -> None:
    owner = create_user(
        db_session,
        "daily-latest-owner@example.com",
    )
    repository = DailyHealthRecordRepository(db_session)

    add_record(repository, owner.id, date(2026, 9, 1))
    latest = add_record(
        repository,
        owner.id,
        date(2026, 9, 4),
    )
    add_record(repository, owner.id, date(2026, 9, 2))

    assert repository.get_latest_for_user(owner.id) is latest


def test_delete_removes_daily_health_record(
    db_session: Session,
) -> None:
    owner = create_user(
        db_session,
        "daily-delete-owner@example.com",
    )
    repository = DailyHealthRecordRepository(db_session)

    record = add_record(
        repository,
        owner.id,
        date(2026, 9, 5),
    )
    record_id = record.id

    repository.delete(record)

    assert repository.get_by_id_for_user(record_id, owner.id) is None
