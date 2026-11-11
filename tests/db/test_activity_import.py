from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

import pytest
from sqlalchemy import create_engine, event, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from weight_dynamics.db.base import Base
from weight_dynamics.db.models import ActivityImport, ActivityImportDay, User
from weight_dynamics.services.activity_import import (
    ActivityDateConflictError,
    ActivityImportInvalidError,
    ActivityImportService,
)

RECEIPT = datetime(2026, 2, 10, 12, tzinfo=UTC)


@dataclass(frozen=True)
class Day:
    subject_id: str
    observation_date: date
    available_at: datetime
    metric: str
    minutes: float


@dataclass(frozen=True)
class Batch:
    subject_id: str
    days: tuple[Day, ...]
    source_rows: int
    source_kind: str = "wearable_export"
    source_name: str = "wearable_test"
    source_sha256: str = "a" * 64
    availability_basis: str = "import_receipt"
    timezone_name: str = "UTC"


@pytest.fixture
def session():
    engine = create_engine("sqlite://")

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(connection, _record):
        connection.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(
        engine,
        tables=[User.__table__, ActivityImport.__table__, ActivityImportDay.__table__],
    )
    try:
        with Session(engine, expire_on_commit=False) as db:
            yield db
    finally:
        engine.dispose()


def make_user(session, name):
    owner = User(email=f"{name}@example.com", password_hash="test")
    session.add(owner)
    session.commit()
    return owner


def batch_for(user, *days, minutes=0.0, available_at=RECEIPT - timedelta(days=1)):
    return Batch(
        str(user.id),
        tuple(
            Day(str(user.id), date(2026, 2, day), available_at, "very_active_minutes", minutes)
            for day in days
        ),
        len(days),
    )


def test_overlap_does_not_change_existing_data_or_create_partial_batch(session):
    first = make_user(session, "first")
    second = make_user(session, "second")
    service = ActivityImportService(session)
    original = service.save(first.id, batch_for(first, 3), received_at=RECEIPT)
    with pytest.raises(ActivityDateConflictError):
        service.save(first.id, batch_for(first, 4, 3, minutes=10), received_at=RECEIPT)
    assert session.scalar(select(func.count()).select_from(ActivityImport)) == 1
    records = session.scalars(select(ActivityImportDay)).all()
    assert len(records) == 1
    assert records[0].very_active_minutes == 0
    assert records[0].lightly_active_minutes is None
    assert service.get(second.id, original.id) is None
    service.save(second.id, batch_for(second, 3), received_at=RECEIPT)


def test_db_failure_rolls_back_rows_and_batch(session):
    owner = make_user(session, "owner")
    invalid_batch = batch_for(owner, 4, 5, minutes=-1)
    with pytest.raises(IntegrityError):
        ActivityImportService(session).save(owner.id, invalid_batch, received_at=RECEIPT)
    assert session.scalar(select(func.count()).select_from(ActivityImport)) == 0
    assert session.scalar(select(func.count()).select_from(ActivityImportDay)) == 0


def test_no_foreign_or_future_batch_is_written(session):
    first = make_user(session, "first")
    second = make_user(session, "second")
    service = ActivityImportService(session)
    with pytest.raises(ActivityImportInvalidError, match="owner"):
        service.save(second.id, batch_for(first, 5), received_at=RECEIPT)
    with pytest.raises(ActivityImportInvalidError, match="server receipt"):
        service.save(
            first.id,
            batch_for(first, 5, available_at=RECEIPT + timedelta(seconds=1)),
            received_at=RECEIPT,
        )
    assert session.scalar(select(func.count()).select_from(ActivityImport)) == 0


def test_database_enforces_batch_ownership_and_cascade(session):
    first = make_user(session, "first")
    second = make_user(session, "second")
    batch = ActivityImportService(session).save(first.id, batch_for(first, 5), received_at=RECEIPT)
    batch_id = batch.id

    session.add(
        ActivityImportDay(
            user_id=second.id,
            import_id=batch.id,
            observation_date=date(2026, 2, 6),
            declared_available_at=RECEIPT,
            sedentary_minutes=700,
        )
    )
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()
    session.delete(first)
    session.commit()
    assert session.get(ActivityImport, batch_id) is None
    assert session.scalar(select(func.count()).select_from(ActivityImportDay)) == 0
    assert session.get(User, second.id) is not None
