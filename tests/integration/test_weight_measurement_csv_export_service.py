import csv
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from io import StringIO

import pytest
from sqlalchemy.orm import Session

import weight_dynamics.services.weight_measurement_csv as csv_service_module
from weight_dynamics.db.models import User, WeightMeasurement
from weight_dynamics.repositories import (
    UserRepository,
    WeightMeasurementRepository,
)
from weight_dynamics.services import (
    InvalidMeasurementDateRangeError,
    WeightMeasurementCsvExportService,
    WeightMeasurementCsvExportTooLargeError,
)

pytestmark = pytest.mark.integration

BASE_TIME = datetime(2026, 8, 1, 7, 0, tzinfo=UTC)


def create_user(
    session: Session,
    *,
    email: str,
) -> User:
    """Create a user for a CSV export test."""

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
    source: str = "manual",
    note: str | None = None,
) -> WeightMeasurement:
    """Create a measurement for CSV export."""

    return repository.add(
        WeightMeasurement(
            user_id=user.id,
            measured_at=measured_at,
            weight_kg=Decimal(weight_kg),
            source=source,
            note=note,
        ),
    )


def parse_export(
    content: bytes,
) -> list[dict[str, str]]:
    """Decode exported UTF-8 CSV and return its rows."""

    text = content.decode("utf-8-sig")

    return list(
        csv.DictReader(
            StringIO(text),
        ),
    )


def test_export_csv_returns_header_for_empty_history(
    db_session: Session,
) -> None:
    """An empty history should produce a valid header-only CSV file."""

    user = create_user(
        db_session,
        email="csv.export.empty@example.com",
    )

    content = WeightMeasurementCsvExportService(
        db_session,
    ).export_csv(user.id)

    assert content.startswith(b"\xef\xbb\xbf")
    assert content.decode("utf-8-sig") == ("measured_at,weight_kg,source,note\n")
    assert parse_export(content) == []


def test_export_csv_filters_isolates_and_orders_measurements(
    db_session: Session,
) -> None:
    """Export should contain only filtered user rows in chronological order."""

    user = create_user(
        db_session,
        email="csv.export@example.com",
    )
    other_user = create_user(
        db_session,
        email="csv.export.other@example.com",
    )
    repository = WeightMeasurementRepository(db_session)

    add_measurement(
        repository,
        user=user,
        measured_at=BASE_TIME,
        weight_kg="74.30",
        note="Morning, before breakfast",
    )
    add_measurement(
        repository,
        user=user,
        measured_at=BASE_TIME + timedelta(days=1),
        weight_kg="74.00",
        source="csv",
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
        measured_at=BASE_TIME + timedelta(days=1),
        weight_kg="90.00",
    )
    db_session.commit()

    content = WeightMeasurementCsvExportService(
        db_session,
    ).export_csv(
        user.id,
        measured_from=BASE_TIME,
        measured_to=BASE_TIME + timedelta(days=1),
    )

    assert parse_export(content) == [
        {
            "measured_at": "2026-08-01T07:00:00Z",
            "weight_kg": "74.30",
            "source": "manual",
            "note": "Morning, before breakfast",
        },
        {
            "measured_at": "2026-08-02T07:00:00Z",
            "weight_kg": "74.00",
            "source": "csv",
            "note": "",
        },
    ]


@pytest.mark.parametrize(
    ("index", "note"),
    [
        (0, "=SUM(A1:A2)"),
        (1, "+cmd"),
        (2, "-10+20"),
        (3, "@SUM(A1)"),
        (4, "\t=cmd"),
    ],
)
def test_export_csv_escapes_spreadsheet_formulas(
    db_session: Session,
    index: int,
    note: str,
) -> None:
    """Potential spreadsheet formulas should be exported as text."""

    user = create_user(
        db_session,
        email=f"csv.export.formula.{index}@example.com",
    )
    repository = WeightMeasurementRepository(db_session)

    add_measurement(
        repository,
        user=user,
        measured_at=BASE_TIME,
        weight_kg="74.30",
        note=note,
    )
    db_session.commit()

    rows = parse_export(
        WeightMeasurementCsvExportService(
            db_session,
        ).export_csv(user.id),
    )

    assert rows[0]["note"] == f"'{note}"


def test_export_csv_rejects_reversed_date_range(
    db_session: Session,
) -> None:
    """The export range should use the same rule as history listing."""

    user = create_user(
        db_session,
        email="csv.export.range@example.com",
    )

    with pytest.raises(InvalidMeasurementDateRangeError):
        WeightMeasurementCsvExportService(
            db_session,
        ).export_csv(
            user.id,
            measured_from=BASE_TIME + timedelta(days=1),
            measured_to=BASE_TIME,
        )


def test_export_csv_rejects_too_many_rows(
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An oversized result should require a narrower date range."""

    user = create_user(
        db_session,
        email="csv.export.limit@example.com",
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
    db_session.commit()

    monkeypatch.setattr(
        csv_service_module,
        "MAX_CSV_EXPORT_ROWS",
        1,
    )

    with pytest.raises(WeightMeasurementCsvExportTooLargeError):
        WeightMeasurementCsvExportService(
            db_session,
        ).export_csv(user.id)
