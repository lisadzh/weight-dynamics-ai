from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace
from uuid import uuid4

import pytest
from pydantic import ValidationError

from weight_dynamics.schemas import (
    WeightMeasurementCreate,
    WeightMeasurementResponse,
    WeightMeasurementUpdate,
)


def test_create_normalizes_time_to_utc_and_trims_note() -> None:
    local_timezone = timezone(timedelta(hours=2))

    request = WeightMeasurementCreate(
        measured_at=datetime(
            2026,
            9,
            1,
            8,
            30,
            tzinfo=local_timezone,
        ),
        weight_kg=Decimal("74.35"),
        note="  Morning measurement  ",
    )

    assert request.measured_at == datetime(
        2026,
        9,
        1,
        6,
        30,
        tzinfo=UTC,
    )
    assert request.weight_kg == Decimal("74.35")
    assert request.note == "Morning measurement"


@pytest.mark.parametrize(
    "weight_kg",
    [
        Decimal("19.99"),
        Decimal("500.01"),
    ],
)
def test_create_rejects_weight_outside_allowed_range(
    weight_kg: Decimal,
) -> None:
    with pytest.raises(ValidationError):
        WeightMeasurementCreate(
            measured_at=datetime.now(UTC),
            weight_kg=weight_kg,
        )


def test_create_rejects_time_without_timezone() -> None:
    with pytest.raises(ValidationError):
        WeightMeasurementCreate(
            measured_at=datetime(2026, 9, 1, 8, 30),
            weight_kg=Decimal("74.35"),
        )


def test_create_rejects_future_measurement() -> None:
    with pytest.raises(ValidationError):
        WeightMeasurementCreate(
            measured_at=datetime.now(UTC) + timedelta(days=1),
            weight_kg=Decimal("74.35"),
        )


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("source", "demo"),
        ("user_id", str(uuid4())),
    ],
)
def test_create_rejects_server_managed_fields(
    field_name: str,
    value: object,
) -> None:
    payload: dict[str, object] = {
        "measured_at": datetime.now(UTC),
        "weight_kg": Decimal("74.35"),
    }
    payload[field_name] = value

    with pytest.raises(ValidationError):
        WeightMeasurementCreate(**payload)


def test_create_rejects_blank_note() -> None:
    with pytest.raises(ValidationError):
        WeightMeasurementCreate(
            measured_at=datetime.now(UTC),
            weight_kg=Decimal("74.35"),
            note="   ",
        )


def test_update_requires_at_least_one_field() -> None:
    with pytest.raises(ValidationError):
        WeightMeasurementUpdate()


def test_update_allows_note_to_be_cleared() -> None:
    update = WeightMeasurementUpdate(note=None)

    assert update.model_dump(exclude_unset=True) == {
        "note": None,
    }


@pytest.mark.parametrize(
    "field_name",
    [
        "measured_at",
        "weight_kg",
    ],
)
def test_update_rejects_null_required_fields(
    field_name: str,
) -> None:
    with pytest.raises(ValidationError):
        WeightMeasurementUpdate(
            **{field_name: None},
        )


def test_response_can_be_created_from_database_model() -> None:
    measurement_id = uuid4()
    measured_at = datetime(2026, 9, 1, 6, 30, tzinfo=UTC)
    created_at = datetime.now(UTC)

    database_measurement = SimpleNamespace(
        id=measurement_id,
        measured_at=measured_at,
        weight_kg=Decimal("74.35"),
        source="manual",
        note=None,
        created_at=created_at,
        updated_at=created_at,
    )

    response = WeightMeasurementResponse.model_validate(
        database_measurement,
    )

    assert response.id == measurement_id
    assert response.measured_at == measured_at
    assert response.weight_kg == Decimal("74.35")
    assert response.source == "manual"
