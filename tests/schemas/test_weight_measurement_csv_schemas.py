import pytest
from pydantic import ValidationError

from weight_dynamics.schemas import WeightMeasurementCsvImportResponse


def test_csv_import_response_reports_imported_count() -> None:
    """The response should expose the number of imported measurements."""

    response = WeightMeasurementCsvImportResponse(
        imported_count=3,
    )

    assert response.model_dump() == {
        "imported_count": 3,
    }


@pytest.mark.parametrize(
    "imported_count",
    [0, -1],
)
def test_csv_import_response_requires_positive_count(
    imported_count: int,
) -> None:
    """A successful import should contain at least one measurement."""

    with pytest.raises(ValidationError):
        WeightMeasurementCsvImportResponse(
            imported_count=imported_count,
        )


def test_csv_import_response_rejects_unknown_fields() -> None:
    """Unexpected response fields should be rejected."""

    with pytest.raises(ValidationError):
        WeightMeasurementCsvImportResponse.model_validate(
            {
                "imported_count": 2,
                "skipped_count": 1,
            },
        )
