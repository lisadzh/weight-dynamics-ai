from collections.abc import Generator
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from weight_dynamics.api.main import app
from weight_dynamics.core.security import decode_access_token, verify_password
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


def test_login_endpoint_returns_bearer_token(
    api_client: TestClient,
) -> None:
    password = "secure-login-password"

    register_response = api_client.post(
        "/api/v1/auth/register",
        json={
            "email": "login.api@example.com",
            "password": password,
        },
    )

    assert register_response.status_code == 201

    registered_user_id = UUID(
        register_response.json()["id"],
    )

    login_response = api_client.post(
        "/api/v1/auth/login",
        data={
            "username": " LOGIN.API@example.com ",
            "password": password,
        },
    )

    assert login_response.status_code == 200

    response_data = login_response.json()

    assert response_data["token_type"] == "bearer"
    assert response_data["expires_in"] == 1800
    assert (
        decode_access_token(
            response_data["access_token"],
        )
        == registered_user_id
    )


def test_login_endpoint_rejects_wrong_password(
    api_client: TestClient,
) -> None:
    api_client.post(
        "/api/v1/auth/register",
        json={
            "email": "wrong.login@example.com",
            "password": "correct-login-password",
        },
    )

    response = api_client.post(
        "/api/v1/auth/login",
        data={
            "username": "wrong.login@example.com",
            "password": "incorrect-login-password",
        },
    )

    assert response.status_code == 401
    assert response.json() == {
        "detail": "Incorrect email or password.",
    }
    assert response.headers["www-authenticate"] == "Bearer"


def test_login_endpoint_rejects_unknown_email(
    api_client: TestClient,
) -> None:
    response = api_client.post(
        "/api/v1/auth/login",
        data={
            "username": "unknown.login@example.com",
            "password": "some-secure-password",
        },
    )

    assert response.status_code == 401
    assert response.json() == {
        "detail": "Incorrect email or password.",
    }
    assert response.headers["www-authenticate"] == "Bearer"


def register_and_login(
    api_client: TestClient,
    *,
    email: str,
) -> tuple[UUID, str]:
    """Register a user and return its identifier and access token."""

    password = "secure-current-user-password"

    register_response = api_client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "password": password,
            "profile": {
                "display_name": "Current User",
                "timezone": "Europe/Warsaw",
            },
        },
    )

    assert register_response.status_code == 201

    login_response = api_client.post(
        "/api/v1/auth/login",
        data={
            "username": email,
            "password": password,
        },
    )

    assert login_response.status_code == 200

    return (
        UUID(register_response.json()["id"]),
        login_response.json()["access_token"],
    )


def test_current_user_endpoint_returns_authenticated_user(
    api_client: TestClient,
) -> None:
    user_id, access_token = register_and_login(
        api_client,
        email="current.user@example.com",
    )

    response = api_client.get(
        "/api/v1/users/me",
        headers={
            "Authorization": f"Bearer {access_token}",
        },
    )

    assert response.status_code == 200
    assert UUID(response.json()["id"]) == user_id
    assert response.json()["email"] == "current.user@example.com"
    assert response.json()["profile"]["display_name"] == "Current User"


def test_current_user_endpoint_requires_token(
    api_client: TestClient,
) -> None:
    response = api_client.get("/api/v1/users/me")

    assert response.status_code == 401
    assert response.json() == {
        "detail": "Not authenticated",
    }
    assert response.headers["www-authenticate"] == "Bearer"


def test_current_user_endpoint_rejects_invalid_token(
    api_client: TestClient,
) -> None:
    response = api_client.get(
        "/api/v1/users/me",
        headers={
            "Authorization": "Bearer invalid-token",
        },
    )

    assert response.status_code == 401
    assert response.json() == {
        "detail": "Could not validate credentials.",
    }
    assert response.headers["www-authenticate"] == "Bearer"


def test_current_user_endpoint_rejects_inactive_user(
    api_client: TestClient,
    integration_engine: Engine,
) -> None:
    user_id, access_token = register_and_login(
        api_client,
        email="inactive.token@example.com",
    )

    with Session(integration_engine) as session:
        user = UserRepository(session).get_by_id(user_id)

        assert user is not None

        user.is_active = False
        session.commit()

    response = api_client.get(
        "/api/v1/users/me",
        headers={
            "Authorization": f"Bearer {access_token}",
        },
    )

    assert response.status_code == 401
    assert response.json() == {
        "detail": "Could not validate credentials.",
    }
