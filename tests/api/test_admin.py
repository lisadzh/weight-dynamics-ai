from datetime import UTC, date, datetime
from decimal import Decimal
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from weight_dynamics.api.main import app
from weight_dynamics.core.security import create_access_token, hash_password
from weight_dynamics.db.base import Base
from weight_dynamics.db.models import DailyHealthRecord, User, WeightMeasurement
from weight_dynamics.db.session import get_db_session

BASE = "/api/v1/admin/users"


@pytest.fixture
def setup():
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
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
