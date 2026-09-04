from collections.abc import Generator
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from weight_dynamics.api.main import app
from weight_dynamics.core.security import verify_password
from weight_dynamics.db.models import User
from weight_dynamics.db.session import get_db_session
from weight_dynamics.repositories import UserRepository

pytestmark = pytest.mark.integration


@pytest.fixture
def api_client(
    integration_engine: Engine,
) -> Generator[TestClient, None, None]:
    """Provide an API client connected only to the test database."""

    def clear_users() -> None:
        with integration_engine.begin() as connection:
            connection.execute(delete(User))

    def override_db_session() -> Generator[Session, None, None]:
        with Session(
            bind=integration_engine,
            autoflush=False,
            expire_on_commit=False,
        ) as session:
            yield session

    clear_users()
    app.dependency_overrides[get_db_session] = override_db_session

    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.pop(get_db_session, None)
        clear_users()


def test_register_endpoint_creates_user(
    api_client: TestClient,
    integration_engine: Engine,
) -> None:
    plain_password = "secure-api-password"

    response = api_client.post(
        "/api/v1/auth/register",
        json={
            "email": " API.User@Example.com ",
            "password": plain_password,
            "profile": {
                "display_name": "API User",
                "height_cm": 168.5,
                "timezone": "Europe/Warsaw",
            },
        },
    )

    assert response.status_code == 201

    response_data = response.json()

    UUID(response_data["id"])
    assert response_data["email"] == "api.user@example.com"
    assert response_data["is_active"] is True
    assert response_data["profile"]["display_name"] == "API User"
    assert response_data["profile"]["timezone"] == "Europe/Warsaw"
    assert "password" not in response_data
    assert "password_hash" not in response_data

    with Session(integration_engine) as session:
        stored_user = UserRepository(session).get_by_email("api.user@example.com")

        assert stored_user is not None
        assert verify_password(
            plain_password,
            stored_user.password_hash,
        )


def test_register_endpoint_rejects_duplicate_email(
    api_client: TestClient,
) -> None:
    payload = {
        "email": "duplicate-api@example.com",
        "password": "secure-duplicate-password",
    }

    first_response = api_client.post(
        "/api/v1/auth/register",
        json=payload,
    )
    second_response = api_client.post(
        "/api/v1/auth/register",
        json=payload,
    )

    assert first_response.status_code == 201
    assert second_response.status_code == 409
    assert second_response.json() == {
        "detail": "Email is already registered.",
    }


def test_register_endpoint_rejects_invalid_request(
    api_client: TestClient,
    integration_engine: Engine,
) -> None:
    response = api_client.post(
        "/api/v1/auth/register",
        json={
            "email": "invalid-api@example.com",
            "password": "short",
        },
    )

    assert response.status_code == 422

    with Session(integration_engine) as session:
        assert UserRepository(session).get_by_email("invalid-api@example.com") is None
