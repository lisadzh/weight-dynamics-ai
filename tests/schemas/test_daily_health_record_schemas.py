from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from uuid import uuid4

import pytest
from pydantic import ValidationError

from weight_dynamics.schemas import (
    DailyHealthRecordCreate,
    DailyHealthRecordListResponse,
    DailyHealthRecordResponse,
    DailyHealthRecordUpdate,
)


def test_create_accepts_valid_health_observations() -> None:
    request = DailyHealthRecordCreate(
        record_date=date.today(),
        calories_kcal=Decimal("2150.50"),
        protein_g=Decimal("125.25"),
        carbohydrates_g=Decimal("240.75"),
        fat_g=Decimal("70.00"),
        water_ml=2300,
        steps=8500,
        active_minutes=45,
        sleep_minutes=480,
        stress_level=2,
        note="Normal day",
    )

    assert request.calories_kcal == Decimal("2150.50")
    assert request.steps == 8500
    assert request.has_observation() is True


def test_create_accepts_single_observation() -> None:
    request = DailyHealthRecordCreate(
        record_date=date.today(),
        steps=5000,
    )

    assert request.steps == 5000
    assert request.calories_kcal is None


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"note": "A note without any health observation"},
    ],
)
def test_create_requires_at_least_one_observation(
    payload: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        DailyHealthRecordCreate(
            record_date=date.today(),
            **payload,
        )


def test_create_defers_future_date_validation_to_service() -> None:
    future_date = date.today() + timedelta(days=1)

    request = DailyHealthRecordCreate(
        record_date=future_date,
        steps=1000,
    )

    assert request.record_date == future_date


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("calories_kcal", Decimal("-0.01")),
        ("calories_kcal", Decimal("20000.01")),
        ("protein_g", Decimal("2000.01")),
        ("carbohydrates_g", Decimal("-0.01")),
        ("fat_g", Decimal("2000.01")),
        ("water_ml", -1),
        ("water_ml", 20001),
        ("steps", -1),
        ("steps", 200001),
        ("active_minutes", 1441),
        ("sleep_minutes", 1441),
        ("stress_level", 0),
        ("stress_level", 6),
    ],
)
def test_create_rejects_out_of_range_observation(
    field_name: str,
    value: object,
) -> None:
    payload: dict[str, object] = {
        "record_date": date.today(),
        "steps": 1000,
        field_name: value,
    }

    with pytest.raises(ValidationError):
        DailyHealthRecordCreate.model_validate(payload)


def test_create_rejects_excess_decimal_precision() -> None:
    with pytest.raises(ValidationError):
        DailyHealthRecordCreate(
            record_date=date.today(),
            calories_kcal=Decimal("1234.567"),
        )


def test_create_rejects_long_note() -> None:
    with pytest.raises(ValidationError):
        DailyHealthRecordCreate(
            record_date=date.today(),
            steps=1000,
            note="x" * 501,
        )


def test_create_rejects_server_controlled_fields() -> None:
    with pytest.raises(ValidationError):
        DailyHealthRecordCreate.model_validate(
            {
                "record_date": date.today(),
                "steps": 1000,
                "user_id": str(uuid4()),
                "source": "manual",
            }
        )


def test_update_accepts_partial_changes() -> None:
    request = DailyHealthRecordUpdate(
        water_ml=2500,
        stress_level=3,
    )

    assert request.water_ml == 2500
    assert request.stress_level == 3
    assert request.model_fields_set == {
        "water_ml",
        "stress_level",
    }


def test_update_accepts_explicit_null() -> None:
    request = DailyHealthRecordUpdate(note=None)

    assert request.note is None
    assert request.model_fields_set == {"note"}


def test_update_rejects_empty_request() -> None:
    with pytest.raises(ValidationError):
        DailyHealthRecordUpdate()


def test_update_defers_future_date_validation_to_service() -> None:
    future_date = date.today() + timedelta(days=1)

    request = DailyHealthRecordUpdate(
        record_date=future_date,
    )

    assert request.record_date == future_date


def test_update_rejects_null_record_date() -> None:
    with pytest.raises(ValidationError):
        DailyHealthRecordUpdate(
            record_date=None,
        )


def test_response_is_created_from_orm_attributes() -> None:
    now = datetime.now(UTC)
    record_id = uuid4()
    user_id = uuid4()

    stored_record = SimpleNamespace(
        id=record_id,
        user_id=user_id,
        record_date=date.today(),
        calories_kcal=Decimal("2000.00"),
        protein_g=None,
        carbohydrates_g=None,
        fat_g=None,
        water_ml=2200,
        steps=9000,
        active_minutes=None,
        sleep_minutes=470,
        stress_level=2,
        source="manual",
        note=None,
        created_at=now,
        updated_at=now,
    )

    response = DailyHealthRecordResponse.model_validate(stored_record)

    assert response.id == record_id
    assert response.user_id == user_id
    assert response.source == "manual"
    assert response.water_ml == 2200


def test_list_response_contains_pagination_metadata() -> None:
    now = datetime.now(UTC)

    record = DailyHealthRecordResponse(
        id=uuid4(),
        user_id=uuid4(),
        record_date=date.today(),
        calories_kcal=None,
        protein_g=None,
        carbohydrates_g=None,
        fat_g=None,
        water_ml=None,
        steps=7500,
        active_minutes=None,
        sleep_minutes=None,
        stress_level=None,
        source="manual",
        note=None,
        created_at=now,
        updated_at=now,
    )

    response = DailyHealthRecordListResponse(
        items=[record],
        total=1,
        limit=50,
        offset=0,
    )

    assert response.items == [record]
    assert response.total == 1
    assert response.limit == 50
    assert response.offset == 0
