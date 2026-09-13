from datetime import UTC, date, datetime, timedelta

import pytest
from sqlalchemy.orm import Session

from weight_dynamics.db.models import User
from weight_dynamics.repositories import DailyHealthRecordRepository
from weight_dynamics.schemas import (
    DailyHealthRecordCreate,
    DailyHealthRecordUpdate,
)
from weight_dynamics.services import (
    DailyHealthRecordAlreadyExistsError,
    DailyHealthRecordDateInFutureError,
    DailyHealthRecordNotFoundError,
    DailyHealthRecordObservationRequiredError,
    DailyHealthRecordService,
    InvalidDailyHealthRecordDateRangeError,
)

pytestmark = pytest.mark.integration


def utc_today() -> date:
    """Return the current calendar date in UTC."""

    return datetime.now(UTC).date()


def create_user(
    session: Session,
    email: str,
) -> User:
    """Create a user required by daily record foreign keys."""

    user = User(
        email=email,
        password_hash="test-password-hash",
    )
    session.add(user)
    session.flush()

    return user


def make_request(
    record_date: date,
    **values: object,
) -> DailyHealthRecordCreate:
    """Build a valid daily health record request."""

    payload: dict[str, object] = {
        "record_date": record_date,
        "steps": 5000,
    }
    payload.update(values)

    return DailyHealthRecordCreate.model_validate(payload)


def test_create_commits_manual_daily_record(
    db_session: Session,
) -> None:
    user = create_user(
        db_session,
        "daily-service-create@example.com",
    )
    service = DailyHealthRecordService(db_session)

    record = service.create(
        user.id,
        make_request(
            utc_today(),
            water_ml=2200,
        ),
    )

    assert record.id is not None
    assert record.user_id == user.id
    assert record.steps == 5000
    assert record.water_ml == 2200
    assert record.source == "manual"


def test_create_translates_duplicate_date_conflict(
    db_session: Session,
) -> None:
    user = create_user(
        db_session,
        "daily-service-duplicate@example.com",
    )
    service = DailyHealthRecordService(db_session)
    record_date = utc_today()

    service.create(
        user.id,
        make_request(record_date),
    )

    with pytest.raises(DailyHealthRecordAlreadyExistsError):
        service.create(
            user.id,
            make_request(
                record_date,
                water_ml=1800,
            ),
        )

    repository = DailyHealthRecordRepository(db_session)
    assert repository.count_for_user(user.id) == 1


def test_create_accepts_today_in_user_timezone(
    db_session: Session,
) -> None:
    user = create_user(
        db_session,
        "daily-service-timezone-valid@example.com",
    )
    fixed_now = datetime(
        2026,
        9,
        10,
        12,
        30,
        tzinfo=UTC,
    )
    service = DailyHealthRecordService(
        db_session,
        clock=lambda: fixed_now,
    )

    record = service.create(
        user.id,
        make_request(date(2026, 9, 11)),
        timezone_name="Pacific/Kiritimati",
    )

    assert record.record_date == date(2026, 9, 11)


def test_create_rejects_future_date_in_user_timezone(
    db_session: Session,
) -> None:
    user = create_user(
        db_session,
        "daily-service-timezone-future@example.com",
    )
    fixed_now = datetime(
        2026,
        9,
        10,
        12,
        30,
        tzinfo=UTC,
    )
    service = DailyHealthRecordService(
        db_session,
        clock=lambda: fixed_now,
    )

    with pytest.raises(DailyHealthRecordDateInFutureError):
        service.create(
            user.id,
            make_request(date(2026, 9, 11)),
            timezone_name="America/Los_Angeles",
        )

    repository = DailyHealthRecordRepository(db_session)
    assert repository.count_for_user(user.id) == 0


def test_get_record_enforces_user_ownership(
    db_session: Session,
) -> None:
    owner = create_user(
        db_session,
        "daily-service-owner@example.com",
    )
    other_user = create_user(
        db_session,
        "daily-service-other@example.com",
    )
    service = DailyHealthRecordService(db_session)

    record = service.create(
        owner.id,
        make_request(utc_today()),
    )

    assert service.get_record(owner.id, record.id).id == record.id

    with pytest.raises(DailyHealthRecordNotFoundError):
        service.get_record(other_user.id, record.id)


def test_list_records_filters_and_returns_total(
    db_session: Session,
) -> None:
    owner = create_user(
        db_session,
        "daily-service-list-owner@example.com",
    )
    other_user = create_user(
        db_session,
        "daily-service-list-other@example.com",
    )
    service = DailyHealthRecordService(db_session)
    today = utc_today()

    service.create(
        owner.id,
        make_request(today - timedelta(days=2)),
    )
    service.create(
        owner.id,
        make_request(today - timedelta(days=1)),
    )
    latest = service.create(
        owner.id,
        make_request(today),
    )
    service.create(
        other_user.id,
        make_request(today),
    )

    records, total = service.list_records(
        owner.id,
        recorded_from=today - timedelta(days=1),
        recorded_to=today,
        limit=1,
        offset=0,
    )

    assert [record.id for record in records] == [latest.id]
    assert total == 2


def test_list_records_rejects_reversed_date_range(
    db_session: Session,
) -> None:
    user = create_user(
        db_session,
        "daily-service-range@example.com",
    )
    service = DailyHealthRecordService(db_session)
    today = utc_today()

    with pytest.raises(InvalidDailyHealthRecordDateRangeError):
        service.list_records(
            user.id,
            recorded_from=today,
            recorded_to=today - timedelta(days=1),
        )


def test_get_latest_returns_none_or_latest_record(
    db_session: Session,
) -> None:
    user = create_user(
        db_session,
        "daily-service-latest@example.com",
    )
    service = DailyHealthRecordService(db_session)
    today = utc_today()

    assert service.get_latest(user.id) is None

    service.create(
        user.id,
        make_request(today - timedelta(days=2)),
    )
    latest = service.create(
        user.id,
        make_request(today),
    )

    result = service.get_latest(user.id)

    assert result is not None
    assert result.id == latest.id


def test_update_changes_only_provided_fields(
    db_session: Session,
) -> None:
    user = create_user(
        db_session,
        "daily-service-update@example.com",
    )
    service = DailyHealthRecordService(db_session)

    record = service.create(
        user.id,
        make_request(utc_today()),
    )

    updated = service.update(
        user.id,
        record.id,
        DailyHealthRecordUpdate(
            water_ml=2400,
            note="Updated record",
        ),
    )

    assert updated.steps == 5000
    assert updated.water_ml == 2400
    assert updated.note == "Updated record"


def test_update_translates_duplicate_date_conflict(
    db_session: Session,
) -> None:
    user = create_user(
        db_session,
        "daily-service-update-conflict@example.com",
    )
    service = DailyHealthRecordService(db_session)
    today = utc_today()
    original_date = today - timedelta(days=1)

    record = service.create(
        user.id,
        make_request(original_date),
    )
    service.create(
        user.id,
        make_request(today),
    )

    with pytest.raises(DailyHealthRecordAlreadyExistsError):
        service.update(
            user.id,
            record.id,
            DailyHealthRecordUpdate(record_date=today),
        )

    restored = service.get_record(user.id, record.id)
    assert restored.record_date == original_date


def test_update_rejects_future_date_in_user_timezone(
    db_session: Session,
) -> None:
    user = create_user(
        db_session,
        "daily-service-update-future@example.com",
    )
    fixed_now = datetime(
        2026,
        9,
        10,
        12,
        30,
        tzinfo=UTC,
    )
    service = DailyHealthRecordService(
        db_session,
        clock=lambda: fixed_now,
    )

    record = service.create(
        user.id,
        make_request(date(2026, 9, 10)),
        timezone_name="America/Los_Angeles",
    )

    with pytest.raises(DailyHealthRecordDateInFutureError):
        service.update(
            user.id,
            record.id,
            DailyHealthRecordUpdate(
                record_date=date(2026, 9, 11),
            ),
            timezone_name="America/Los_Angeles",
        )

    stored = service.get_record(user.id, record.id)
    assert stored.record_date == date(2026, 9, 10)


def test_update_rejects_removing_last_observation(
    db_session: Session,
) -> None:
    user = create_user(
        db_session,
        "daily-service-observation@example.com",
    )
    service = DailyHealthRecordService(db_session)

    record = service.create(
        user.id,
        make_request(utc_today()),
    )

    with pytest.raises(DailyHealthRecordObservationRequiredError):
        service.update(
            user.id,
            record.id,
            DailyHealthRecordUpdate(steps=None),
        )

    stored = service.get_record(user.id, record.id)
    assert stored.steps == 5000


def test_delete_removes_owned_record(
    db_session: Session,
) -> None:
    user = create_user(
        db_session,
        "daily-service-delete@example.com",
    )
    service = DailyHealthRecordService(db_session)

    record = service.create(
        user.id,
        make_request(utc_today()),
    )

    service.delete(
        user.id,
        record.id,
    )

    with pytest.raises(DailyHealthRecordNotFoundError):
        service.get_record(user.id, record.id)
