from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import attributes, sessionmaker
from sqlalchemy.pool import StaticPool

from weight_dynamics.api.main import app
from weight_dynamics.core.security import create_access_token, hash_password
from weight_dynamics.db.base import Base
from weight_dynamics.db.models import (
    ActivityImport,
    ActivityImportDay,
    DailyHealthRecord,
    SupportSettings,
    User,
    UserProfile,
    WeightMeasurement,
)
from weight_dynamics.db.session import get_db_session

BASE = "/api/v1/admin/users"


@pytest.fixture
def setup():
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )

    def sqlite_foreign_keys(dbapi_connection, _):
        dbapi_connection.execute("PRAGMA foreign_keys=ON")

    def utc_load(target, *_):
        # SQLite drops UTC offsets; PostgreSQL timestamptz keeps them.
        for name in ("created_at", "updated_at", "measured_at", "received_at"):
            value = target.__dict__.get(name)
            if isinstance(value, datetime) and value.tzinfo is None:
                attributes.set_committed_value(target, name, value.replace(tzinfo=UTC))

    time_models = (DailyHealthRecord, WeightMeasurement, ActivityImport)
    event.listen(engine, "connect", sqlite_foreign_keys)
    for model in time_models:
        event.listen(model, "load", utc_load)
        event.listen(model, "refresh", utc_load)
    factory = sessionmaker(engine, expire_on_commit=False)
    Base.metadata.create_all(engine)
    with factory.begin() as session:
        admin = User(email="operator@example.com", password_hash="unused", is_admin=True)
        regular = User(
            email="reader@example.com", password_hash=hash_password("regular-demo-password")
        )
        session.add_all((admin, regular))
        session.flush()
        session.add(
            WeightMeasurement(
                user_id=admin.id, measured_at=datetime.now(UTC), weight_kg=Decimal("74.20")
            )
        )
        session.add(DailyHealthRecord(user_id=admin.id, record_date=date.today(), steps=6000))

    def get_test_db():
        with factory() as session:
            yield session

    def headers(user):
        return {"Authorization": f"Bearer {create_access_token(user.id)}"}

    app.dependency_overrides[get_db_session] = get_test_db
    try:
        with TestClient(app) as client:
            yield client, headers(admin), headers(regular), admin.id, regular.id
    finally:
        app.dependency_overrides.pop(get_db_session)
        for model in time_models:
            event.remove(model, "load", utc_load)
            event.remove(model, "refresh", utc_load)
        engine.dispose()


@pytest.mark.parametrize(
    ("method", "suffix", "body"),
    [
        ("GET", "", None),
        ("POST", "", {"email": "new@example.com", "password": "long-demo-password"}),
        ("PATCH", "/{id}", {"is_active": False}),
        ("GET", "/{id}/weight-measurements", None),
        ("GET", "/{id}/daily-health-records", None),
    ],
)
def test_requires_admin(setup, method, suffix, body):
    client, _, user, admin_id, _ = setup
    path = BASE + suffix.format(id=admin_id)
    args = {"json": body} if body is not None else {}
    assert client.request(method, path, **args).status_code == 401
    assert client.request(method, path, headers=user, **args).status_code == 403


def test_admin_creates_and_deactivates_account(setup):
    client, admin, user, admin_id, user_id = setup
    body = {"email": "  NEW@example.com ", "password": "long-demo-password"}
    assert client.post(BASE, headers=admin, json={**body, "is_admin": True}).status_code == 422
    created = client.post(BASE, headers=admin, json=body)
    assert created.status_code == 201, created.text
    assert created.json()["email"] == "new@example.com"
    assert created.json()["is_admin"] is False
    assert "password_hash" not in created.json()
    assert client.post(BASE, headers=admin, json=body).status_code == 409
    assert client.get(BASE + "?limit=1", headers=admin).json()["total"] == 3
    assert (
        client.patch(f"{BASE}/{admin_id}", headers=admin, json={"is_active": False}).status_code
        == 409
    )
    assert (
        client.patch(f"{BASE}/{user_id}", headers=admin, json={"is_admin": True}).status_code == 422
    )
    assert (
        client.patch(
            f"{BASE}/{user_id}", headers=admin, json={"email": "NEW@example.com"}
        ).status_code
        == 409
    )
    updated = client.patch(
        f"{BASE}/{user_id}",
        headers=admin,
        json={"email": "updated@example.com", "is_active": False},
    )
    assert updated.status_code == 200 and updated.json()["is_active"] is False
    assert client.get("/api/v1/users/me", headers=user).status_code == 401
    assert (
        client.patch(f"{BASE}/{user_id}", headers=admin, json={"is_active": True}).status_code
        == 200
    )
    assert client.get("/api/v1/users/me", headers=user).status_code == 401
    login = client.post(
        "/api/v1/auth/login",
        data={"username": "updated@example.com", "password": "regular-demo-password"},
    )
    assert login.status_code == 200
    new_auth = {"Authorization": f"Bearer {login.json()['access_token']}"}
    assert client.get("/api/v1/users/me", headers=new_auth).status_code == 200
    assert client.get(BASE, headers=new_auth).status_code == 403


@pytest.mark.parametrize("kind", ["weight-measurements", "daily-health-records"])
def test_history_targets_selected_user(setup, kind):
    client, admin, _, _, user_id = setup
    response = client.get(f"{BASE}/{user_id}/{kind}", headers=admin)
    assert response.status_code == 200
    assert response.json()["items"] == [] and response.json()["total"] == 0
    assert response.headers["cache-control"] == "no-store"
    assert client.get(f"{BASE}/{uuid4()}/{kind}", headers=admin).status_code == 404


@pytest.mark.parametrize(("query", "total"), [(" READER ", 1), ("%", 0), ("example.com", 2)])
def test_search_filters_total_without_interpreting_wildcards(setup, query, total):
    client, admin, _, _, _ = setup
    result = client.get(BASE, headers=admin, params={"q": query, "limit": 1})
    assert result.status_code == 200
    assert result.json()["total"] == total
    assert len(result.json()["items"]) == min(total, 1)


@pytest.mark.parametrize(
    ("method", "suffix", "body"),
    [
        ("DELETE", "/{id}", {"confirm_email": "reader@example.com"}),
        ("PATCH", "/{id}/profile", {"display_name": "Reader"}),
        (
            "POST",
            "/{id}/weight-measurements",
            {"measured_at": "2025-01-02T08:00:00Z", "weight_kg": "74.20"},
        ),
        ("PATCH", "/{id}/weight-measurements/{record}", {"weight_kg": "74.40"}),
        ("DELETE", "/{id}/weight-measurements/{record}", None),
        ("POST", "/{id}/daily-health-records", {"record_date": "2025-01-02", "steps": 0}),
        ("PATCH", "/{id}/daily-health-records/{record}", {"steps": 44}),
        ("DELETE", "/{id}/daily-health-records/{record}", None),
        ("GET", "/{id}/activity-imports", None),
        ("GET", "/{id}/activity-imports/{record}/days", None),
        ("DELETE", "/{id}/activity-imports/{record}", None),
    ],
)
def test_ordinary_account_cannot_manage_admin_data(setup, method, suffix, body):
    client, _, user, _, user_id = setup
    path = BASE + suffix.format(id=user_id, record=uuid4())
    args = {"json": body} if body is not None else {}
    assert client.request(method, path, headers=user, **args).status_code == 403


def test_role_hint_and_profile_edit(setup):
    client, admin, user, admin_id, user_id = setup
    access = "/api/v1/admin/access"
    assert client.get(access).status_code == 401
    assert client.get(access, headers=admin).json() == {"is_admin": True}
    assert client.get(access, headers=user).json() == {"is_admin": False}
    body = {"display_name": "Олена", "height_cm": "170.2", "timezone": "Europe/Kyiv"}
    assert client.patch(f"{BASE}/{admin_id}/profile", headers=admin, json=body).status_code == 409
    updated = client.patch(f"{BASE}/{user_id}/profile", headers=admin, json=body)
    assert updated.status_code == 200
    assert updated.json()["display_name"] == "Олена"
    profile = client.get("/api/v1/users/me", headers=user).json()["profile"]
    assert profile["timezone"] == "Europe/Kyiv" and Decimal(profile["height_cm"]) == Decimal(
        "170.2"
    )


@pytest.mark.parametrize(
    ("kind", "body", "updated"),
    [
        (
            "weight-measurements",
            {"measured_at": "2025-01-02T08:00:00Z", "weight_kg": "74.20"},
            {"weight_kg": "75.00"},
        ),
        ("daily-health-records", {"record_date": "2025-01-02", "steps": 0}, {"steps": 44}),
    ],
)
def test_admin_record_lifecycle_and_owner_scope(setup, kind, body, updated):
    client, admin, user, _, user_id = setup
    created = client.post(
        BASE, headers=admin, json={"email": "other@example.com", "password": "other-demo-password"}
    )
    other = created.json()["id"]
    path = f"{BASE}/{user_id}/{kind}"
    made = client.post(path, headers=admin, json=body)
    assert made.status_code == 201, made.text
    record_id = made.json()["id"]
    other_record = f"{BASE}/{other}/{kind}/{record_id}"
    assert client.patch(other_record, headers=admin, json=updated).status_code == 404
    assert client.delete(other_record, headers=admin).status_code == 404
    result = client.patch(f"{path}/{record_id}", headers=admin, json=updated)
    assert result.status_code == 200, result.text
    field, expected = next(iter(updated.items()))
    assert Decimal(str(result.json()[field])) == Decimal(str(expected))
    own = client.get(f"/api/v1/{kind}", headers=user).json()["items"]
    assert len(own) == 1 and own[0]["id"] == record_id
    assert client.delete(f"{path}/{record_id}", headers=admin).status_code == 204
    assert client.get(path, headers=admin).json()["total"] == 0


def activity_csv():
    today = datetime.now(UTC).date()
    return (
        "date,lightly_active_minutes,moderately_active_minutes,very_active_minutes,"
        "sedentary_minutes,available_at,source_kind,source_name,availability_basis\n"
        f"{today - timedelta(days=2)},30,12,0,500,{today - timedelta(days=1)}T08:00:00Z,"
        "synthetic_demo,admin_test,synthetic\n"
    )


def upload_test_activity(client, headers, path):
    return client.post(
        path,
        headers=headers,
        files={"file": ("activity.csv", activity_csv(), "text/csv")},
        data={"timezone_name": "UTC"},
    )


def test_activity_import_read_and_remove(setup):
    client, admin, user, admin_id, user_id = setup
    base = f"{BASE}/{user_id}/activity-imports"
    assert upload_test_activity(client, user, base).status_code == 403
    uploaded = upload_test_activity(client, admin, base)
    assert uploaded.status_code == 201, uploaded.text
    batch = uploaded.json()["id"]
    assert (
        client.get(f"{base}/{batch}/days", headers=admin).json()["items"][0]["very_active_minutes"]
        == 0
    )
    assert (
        client.get(f"{BASE}/{admin_id}/activity-imports/{batch}/days", headers=admin).status_code
        == 404
    )
    assert client.delete(f"{base}/{batch}", headers=admin).status_code == 204
    assert client.get(base, headers=admin).json()["total"] == 0
    assert (
        upload_test_activity(client, admin, base).status_code == 201
    )  # Cascaded days no longer conflict.


def test_delete_requires_deactivation_and_confirmation_then_cascades(setup):
    client, admin, user, admin_id, user_id = setup
    target = f"{BASE}/{user_id}"
    body = {"confirm_email": "reader@example.com"}
    assert (
        client.request("DELETE", f"{BASE}/{admin_id}", headers=admin, json=body).status_code == 409
    )
    assert client.request("DELETE", target, headers=admin, json=body).status_code == 409
    assert (
        client.patch(f"{target}/profile", headers=admin, json={"display_name": "Demo"}).status_code
        == 200
    )
    db = app.dependency_overrides[get_db_session]()
    session = next(db)
    try:
        session.add_all(
            (
                WeightMeasurement(user_id=user_id, measured_at=datetime.now(UTC), weight_kg=72),
                DailyHealthRecord(user_id=user_id, record_date=date.today(), steps=20),
                SupportSettings(user_id=user_id),
            )
        )
        session.commit()
    finally:
        db.close()
    assert upload_test_activity(client, admin, f"{target}/activity-imports").status_code == 201
    assert client.patch(target, headers=admin, json={"is_active": False}).status_code == 200
    assert (
        client.request(
            "DELETE", target, headers=admin, json={"confirm_email": "other@example.com"}
        ).status_code
        == 422
    )
    assert client.request("DELETE", target, headers=admin, json=body).status_code == 204
    assert client.get("/api/v1/users/me", headers=user).status_code == 401
    db = app.dependency_overrides[get_db_session]()
    session = next(db)
    try:
        for model in (
            UserProfile,
            WeightMeasurement,
            DailyHealthRecord,
            ActivityImport,
            ActivityImportDay,
            SupportSettings,
        ):
            assert session.scalar(select(model).where(model.user_id == user_id)) is None
        assert session.get(User, user_id) is None
        assert session.get(User, admin_id) is not None
    finally:
        db.close()


def test_password_reset_revokes_existing_token(setup):
    client, admin, user, _, user_id = setup
    target = f"{BASE}/{user_id}"
    assert client.patch(target, headers=admin, json={"password": " " * 12}).status_code == 422
    result = client.patch(target, headers=admin, json={"password": "updated-demo-password"})
    assert result.status_code == 200 and "password" not in result.json()
    assert client.get("/api/v1/users/me", headers=user).status_code == 401
    assert (
        client.post(
            "/api/v1/auth/login",
            data={"username": "reader@example.com", "password": "updated-demo-password"},
        ).status_code
        == 200
    )
