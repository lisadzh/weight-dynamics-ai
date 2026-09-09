from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from sqlalchemy.orm import Session

from weight_dynamics.db.models import User, WeightMeasurement
from weight_dynamics.repositories import (
    UserRepository,
    WeightMeasurementRepository,
)
from weight_dynamics.services import (
    InvalidWeightMeasurementCsvError,
    WeightMeasurementAlreadyExistsError,
    WeightMeasurementCsvImportService,
    WeightMeasurementCsvTooLargeError,
)
from weight_dynamics.services.weight_measurement_csv import (
    MAX_CSV_FILE_SIZE_BYTES,
    MAX_CSV_ROWS,
)

pytestmark = pytest.mark.integration


def create_user(
    session: Session,
    *,
    email: str,
) -> User:
    """Create a user for a CSV import test."""

    user = User(
        email=email,
        password_hash="test-password-hash",
    )
    UserRepository(session).add(user)

    return user


def test_import_csv_persists_valid_measurements(
    db_session: Session,
) -> None:
    """Valid rows should be normalized and committed as CSV measurements."""

    user = create_user(
        db_session,
        email="csv.valid@example.com",
    )
    content = (
        b"measured_at,weight_kg,note\n"
        b"2026-08-01T07:00:00+02:00,74.30, Morning measurement \n"
        b"2026-08-02T07:00:00Z,74.00,\n"
    )

    imported_count = WeightMeasurementCsvImportService(
        db_session,
    ).import_csv(
        user.id,
        content,
    )

    stored = WeightMeasurementRepository(
        db_session,
    ).list_for_user(user.id)

    assert imported_count == 2
    assert len(stored) == 2
    assert all(measurement.source == "csv" for measurement in stored)
    assert stored[0].weight_kg == Decimal("74.00")
    assert stored[0].note is None
    assert stored[1].measured_at == datetime(
        2026,
        8,
        1,
        5,
        0,
        tzinfo=UTC,
    )
    assert stored[1].note == "Morning measurement"


def test_import_csv_accepts_utf8_bom_and_optional_note_column(
    db_session: Session,
) -> None:
    """UTF-8 BOM and omission of the optional note header should be accepted."""

    user = create_user(
        db_session,
        email="csv.bom@example.com",
    )
    content = ("\ufeffmeasured_at,weight_kg\n2026-08-01T07:00:00Z,74.30\n").encode()

    imported_count = WeightMeasurementCsvImportService(
        db_session,
    ).import_csv(
        user.id,
        content,
    )

    stored = WeightMeasurementRepository(
        db_session,
    ).list_for_user(user.id)

    assert imported_count == 1
    assert stored[0].note is None
    assert stored[0].source == "csv"


@pytest.mark.parametrize(
    "csv_text",
    [
        ("measured_at,note\n2026-08-01T07:00:00Z,Morning\n"),
        ("measured_at,weight_kg,source\n2026-08-01T07:00:00Z,74.30,csv\n"),
        ("measured_at,weight_kg,weight_kg\n2026-08-01T07:00:00Z,74.30,74.00\n"),
    ],
)
def test_import_csv_rejects_invalid_headers(
    db_session: Session,
    csv_text: str,
) -> None:
    """Required, allowed, and unique CSV columns should be enforced."""

    user = create_user(
        db_session,
        email="csv.header@example.com",
    )

    with pytest.raises(InvalidWeightMeasurementCsvError):
        WeightMeasurementCsvImportService(
            db_session,
        ).import_csv(
            user.id,
            csv_text.encode(),
        )

    assert (
        WeightMeasurementRepository(
            db_session,
        ).count_for_user(user.id)
        == 0
    )


@pytest.mark.parametrize(
    "invalid_row",
    [
        "not-a-date,74.30",
        "2026-08-02T07:00:00Z,10.00",
        "2026-08-02T07:00:00Z,not-a-number",
    ],
)
def test_import_csv_rejects_invalid_row_atomically(
    db_session: Session,
    invalid_row: str,
) -> None:
    """One invalid row should prevent all rows from being inserted."""

    user = create_user(
        db_session,
        email="csv.invalid.row@example.com",
    )
    content = (f"measured_at,weight_kg\n2026-08-01T07:00:00Z,74.30\n{invalid_row}\n").encode()

    with pytest.raises(InvalidWeightMeasurementCsvError) as error:
        WeightMeasurementCsvImportService(
            db_session,
        ).import_csv(
            user.id,
            content,
        )

    assert error.value.row_number == 3
    assert (
        WeightMeasurementRepository(
            db_session,
        ).count_for_user(user.id)
        == 0
    )


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"\xff",
    ],
)
def test_import_csv_rejects_empty_or_non_utf8_content(
    db_session: Session,
    content: bytes,
) -> None:
    """Empty and non-UTF-8 files should be rejected."""

    user = create_user(
        db_session,
        email="csv.content@example.com",
    )

    with pytest.raises(InvalidWeightMeasurementCsvError):
        WeightMeasurementCsvImportService(
            db_session,
        ).import_csv(
            user.id,
            content,
        )


def test_import_csv_rejects_oversized_file(
    db_session: Session,
) -> None:
    """Files larger than the configured byte limit should be rejected."""

    user = create_user(
        db_session,
        email="csv.size@example.com",
    )

    with pytest.raises(WeightMeasurementCsvTooLargeError):
        WeightMeasurementCsvImportService(
            db_session,
        ).import_csv(
            user.id,
            b"x" * (MAX_CSV_FILE_SIZE_BYTES + 1),
        )


def test_import_csv_rejects_too_many_rows(
    db_session: Session,
) -> None:
    """The row limit should be enforced before database insertion."""

    user = create_user(
        db_session,
        email="csv.rows@example.com",
    )
    start = datetime(2026, 1, 1, tzinfo=UTC)
    data_rows = [
        f"{(start + timedelta(minutes=index)).isoformat()},74.00"
        for index in range(MAX_CSV_ROWS + 1)
    ]
    content = ("measured_at,weight_kg\n" + "\n".join(data_rows) + "\n").encode()

    with pytest.raises(InvalidWeightMeasurementCsvError):
        WeightMeasurementCsvImportService(
            db_session,
        ).import_csv(
            user.id,
            content,
        )

    assert (
        WeightMeasurementRepository(
            db_session,
        ).count_for_user(user.id)
        == 0
    )


def test_import_csv_rejects_duplicate_times_inside_file(
    db_session: Session,
) -> None:
    """Equivalent timestamps inside one file should be rejected."""

    user = create_user(
        db_session,
        email="csv.internal.duplicate@example.com",
    )
    content = (
        b"measured_at,weight_kg\n2026-08-01T07:00:00+02:00,74.30\n2026-08-01T05:00:00Z,74.00\n"
    )

    with pytest.raises(WeightMeasurementAlreadyExistsError):
        WeightMeasurementCsvImportService(
            db_session,
        ).import_csv(
            user.id,
            content,
        )

    assert (
        WeightMeasurementRepository(
            db_session,
        ).count_for_user(user.id)
        == 0
    )


def test_import_csv_rolls_back_when_database_time_conflicts(
    db_session: Session,
) -> None:
    """An existing timestamp should roll back every new row in the batch."""

    user = create_user(
        db_session,
        email="csv.database.conflict@example.com",
    )
    repository = WeightMeasurementRepository(db_session)
    existing = repository.add(
        WeightMeasurement(
            user_id=user.id,
            measured_at=datetime(
                2026,
                8,
                1,
                7,
                0,
                tzinfo=UTC,
            ),
            weight_kg=Decimal("74.30"),
        ),
    )
    db_session.commit()

    content = b"measured_at,weight_kg\n2026-08-02T07:00:00Z,74.00\n2026-08-01T07:00:00Z,73.90\n"

    with pytest.raises(WeightMeasurementAlreadyExistsError):
        WeightMeasurementCsvImportService(
            db_session,
        ).import_csv(
            user.id,
            content,
        )

    stored = repository.list_for_user(user.id)

    assert len(stored) == 1
    assert stored[0].id == existing.id
    assert stored[0].weight_kg == Decimal("74.30")
