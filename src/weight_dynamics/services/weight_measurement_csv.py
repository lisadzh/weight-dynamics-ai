import csv
from datetime import UTC, datetime
from io import StringIO
from uuid import UUID

from pydantic import ValidationError
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from weight_dynamics.db.models import WeightMeasurement
from weight_dynamics.repositories import WeightMeasurementRepository
from weight_dynamics.schemas import WeightMeasurementCreate
from weight_dynamics.services.weight_measurement import (
    MEASUREMENT_TIME_UNIQUE_CONSTRAINT,
    InvalidMeasurementDateRangeError,
    WeightMeasurementAlreadyExistsError,
)

MAX_CSV_FILE_SIZE_BYTES = 1_000_000
MAX_CSV_ROWS = 1_000

REQUIRED_CSV_COLUMNS = frozenset(
    {
        "measured_at",
        "weight_kg",
    },
)
ALLOWED_CSV_COLUMNS = REQUIRED_CSV_COLUMNS | {
    "note",
}

MAX_CSV_EXPORT_ROWS = 10_000

DANGEROUS_SPREADSHEET_PREFIXES = (
    "=",
    "+",
    "-",
    "@",
)


class InvalidWeightMeasurementCsvError(Exception):
    """Raised when uploaded CSV content is structurally or semantically invalid."""

    def __init__(
        self,
        message: str,
        *,
        row_number: int | None = None,
    ) -> None:
        self.row_number = row_number

        detail = message if row_number is None else f"CSV row {row_number}: {message}"

        super().__init__(detail)


class WeightMeasurementCsvTooLargeError(Exception):
    """Raised when uploaded CSV content exceeds the configured size limit."""


class WeightMeasurementCsvExportTooLargeError(Exception):
    """Raised when an export would contain too many measurements."""


class WeightMeasurementCsvImportService:
    """Validate and atomically import weight measurements from CSV."""

    def __init__(
        self,
        session: Session,
        repository: WeightMeasurementRepository | None = None,
    ) -> None:
        self._session = session
        self._measurements = (
            repository if repository is not None else WeightMeasurementRepository(session)
        )

    def import_csv(
        self,
        user_id: UUID,
        content: bytes,
    ) -> int:
        """Import all valid CSV rows or leave the database unchanged."""

        requests = self._parse_csv(content)
        measurements = [
            WeightMeasurement(
                user_id=user_id,
                measured_at=request.measured_at,
                weight_kg=request.weight_kg,
                source="csv",
                note=request.note,
            )
            for request in requests
        ]

        try:
            self._measurements.add_many(measurements)
            self._session.commit()
        except IntegrityError as exc:
            self._session.rollback()

            if self._is_measurement_time_conflict(exc):
                raise WeightMeasurementAlreadyExistsError from exc

            raise
        except SQLAlchemyError:
            self._session.rollback()
            raise

        return len(measurements)

    @classmethod
    def _parse_csv(
        cls,
        content: bytes,
    ) -> list[WeightMeasurementCreate]:
        if len(content) > MAX_CSV_FILE_SIZE_BYTES:
            raise WeightMeasurementCsvTooLargeError

        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise InvalidWeightMeasurementCsvError(
                "File must use UTF-8 encoding.",
            ) from exc

        if not text.strip():
            raise InvalidWeightMeasurementCsvError(
                "File is empty.",
            )

        try:
            reader = csv.DictReader(
                StringIO(text, newline=""),
                strict=True,
            )
            raw_headers = reader.fieldnames

            if raw_headers is None:
                raise InvalidWeightMeasurementCsvError(
                    "CSV header is missing.",
                )

            headers = [header.strip() for header in raw_headers]

            cls._validate_headers(headers)
            reader.fieldnames = headers

            requests: list[WeightMeasurementCreate] = []
            seen_measurement_times: set[datetime] = set()

            for row_number, row in enumerate(
                reader,
                start=2,
            ):
                if len(requests) >= MAX_CSV_ROWS:
                    raise InvalidWeightMeasurementCsvError(
                        f"File cannot contain more than {MAX_CSV_ROWS} data rows.",
                    )

                if None in row:
                    raise InvalidWeightMeasurementCsvError(
                        "Row contains more values than the header.",
                        row_number=row_number,
                    )

                payload = {
                    key: value.strip() if value is not None else None for key, value in row.items()
                }

                if "note" in payload and not payload["note"]:
                    payload["note"] = None

                try:
                    request = WeightMeasurementCreate.model_validate(
                        payload,
                    )
                except ValidationError as exc:
                    raise InvalidWeightMeasurementCsvError(
                        "Measurement data is invalid.",
                        row_number=row_number,
                    ) from exc

                if request.measured_at in seen_measurement_times:
                    raise WeightMeasurementAlreadyExistsError(
                        f"Duplicate measurement time in CSV row {row_number}.",
                    )

                seen_measurement_times.add(request.measured_at)
                requests.append(request)

        except csv.Error as exc:
            raise InvalidWeightMeasurementCsvError(
                "CSV syntax is invalid.",
            ) from exc

        if not requests:
            raise InvalidWeightMeasurementCsvError(
                "File does not contain any data rows.",
            )

        return requests

    @staticmethod
    def _validate_headers(
        headers: list[str],
    ) -> None:
        if any(not header for header in headers):
            raise InvalidWeightMeasurementCsvError(
                "CSV header contains an empty column name.",
            )

        if len(headers) != len(set(headers)):
            raise InvalidWeightMeasurementCsvError(
                "CSV header contains duplicate columns.",
            )

        header_set = set(headers)

        if not REQUIRED_CSV_COLUMNS.issubset(header_set) or not header_set.issubset(
            ALLOWED_CSV_COLUMNS
        ):
            raise InvalidWeightMeasurementCsvError(
                "CSV header must contain measured_at and weight_kg, with optional note.",
            )

    @staticmethod
    def _is_measurement_time_conflict(
        error: IntegrityError,
    ) -> bool:
        diagnostic = getattr(error.orig, "diag", None)
        constraint_name = getattr(
            diagnostic,
            "constraint_name",
            None,
        )

        return constraint_name == MEASUREMENT_TIME_UNIQUE_CONSTRAINT


class WeightMeasurementCsvExportService:
    """Export a user's weight history as spreadsheet-safe CSV."""

    def __init__(
        self,
        session: Session,
        repository: WeightMeasurementRepository | None = None,
    ) -> None:
        self._measurements = (
            repository if repository is not None else WeightMeasurementRepository(session)
        )

    def export_csv(
        self,
        user_id: UUID,
        *,
        measured_from: datetime | None = None,
        measured_to: datetime | None = None,
    ) -> bytes:
        """Return filtered measurements as chronological UTF-8 CSV."""

        if measured_from is not None and measured_to is not None and measured_from > measured_to:
            raise InvalidMeasurementDateRangeError

        total = self._measurements.count_for_user(
            user_id,
            measured_from=measured_from,
            measured_to=measured_to,
        )

        if total > MAX_CSV_EXPORT_ROWS:
            raise WeightMeasurementCsvExportTooLargeError

        measurements = self._measurements.list_for_user(
            user_id,
            measured_from=measured_from,
            measured_to=measured_to,
            limit=MAX_CSV_EXPORT_ROWS,
        )

        output = StringIO(newline="")
        writer = csv.writer(
            output,
            lineterminator="\n",
        )
        writer.writerow(
            [
                "measured_at",
                "weight_kg",
                "source",
                "note",
            ],
        )

        for measurement in reversed(measurements):
            measured_at = measurement.measured_at.astimezone(UTC).isoformat().replace("+00:00", "Z")
            writer.writerow(
                [
                    measured_at,
                    format(measurement.weight_kg, "f"),
                    measurement.source,
                    self._sanitize_spreadsheet_cell(
                        measurement.note,
                    ),
                ],
            )

        return output.getvalue().encode("utf-8-sig")

    @staticmethod
    def _sanitize_spreadsheet_cell(
        value: str | None,
    ) -> str:
        if value is None:
            return ""

        if value.lstrip().startswith(
            DANGEROUS_SPREADSHEET_PREFIXES,
        ):
            return f"'{value}"

        return value
