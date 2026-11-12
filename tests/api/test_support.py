from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from weight_dynamics.api.dependencies import get_current_user
from weight_dynamics.api.routers import support
from weight_dynamics.db.session import get_db_session
from weight_dynamics.services.support import SupportStateConflictError

BASE = "/api/v1/support"


@pytest.fixture
def setup(monkeypatch):
    app = FastAPI()
    app.include_router(support.router, prefix="/api/v1")
    user = SimpleNamespace(id=uuid4(), profile=SimpleNamespace(timezone="Europe/Berlin"))
    calls = []
    prefs = {"enabled": False, "hidden_tip_ids": [], "revision": 0, "last_shown_at": None}

    class FakeService:
        def __init__(self, session):
            pass

        def preferences(self, owner):
            calls.append(("preferences", owner))
            return prefs

        def update_preferences(self, owner, **kwargs):
            calls.append(("update", owner, kwargs))
            return {**prefs, "enabled": kwargs["enabled"] or False}

        def hide(self, owner, **kwargs):
            calls.append(("hide", owner, kwargs))
            return prefs

        def card(self, owner, **kwargs):
            calls.append(("card", owner, kwargs))
            return {"generated_at": datetime.now(UTC), "preferences": prefs, "status": "disabled"}

        def confirm_view(self, owner, **kwargs):
            raise SupportStateConflictError

    monkeypatch.setattr(support, "SupportService", FakeService)
    app.dependency_overrides[get_db_session] = lambda: SimpleNamespace()
    with TestClient(app) as client:
        yield client, app, user, calls


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("get", "/preferences", None),
        ("patch", "/preferences", {"revision": 0, "enabled": True}),
        ("get", "/card", None),
        ("post", "/hidden-tips", {"tip_id": "start_history", "revision": 0}),
        ("post", "/views", {"offer_token": "token"}),
    ],
)
def test_all_support_routes_require_authentication(setup, method, path, body):
    client, _, _, calls = setup
    args = {"json": body} if body is not None else {}
    assert getattr(client, method)(BASE + path, **args).status_code == 401
    assert not calls


def test_owner_and_timezone_come_from_session_not_client(setup):
    client, app, user, calls = setup
    app.dependency_overrides[get_current_user] = lambda: user
    response = client.get(
        BASE + "/card", params={"source_name": "watch", "source_kind": "synthetic_demo"}
    )
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert calls[-1] == (
        "card",
        user.id,
        {"timezone_name": "Europe/Berlin", "source_name": "watch", "source_kind": "synthetic_demo"},
    )
    assert (
        client.patch(
            BASE + "/preferences", json={"enabled": True, "revision": 0, "user_id": str(uuid4())}
        ).status_code
        == 422
    )
    assert client.post(BASE + "/views", json={"offer_token": "x"}).status_code == 409


@pytest.mark.parametrize(
    "body",
    [
        {"enabled": "yes", "revision": 0},
        {"enabled": True, "revision": True},
        {"enabled": True, "revision": -1},
        {"enabled": True},
        {"revision": 0},
        {"reset_hidden": "yes", "revision": 0},
    ],
)
def test_preference_input_is_strict(setup, body):
    client, app, user, calls = setup
    app.dependency_overrides[get_current_user] = lambda: user
    assert client.patch(BASE + "/preferences", json=body).status_code == 422
    assert not calls


def test_unknown_tip_and_invalid_source_are_rejected(setup):
    client, app, user, calls = setup
    app.dependency_overrides[get_current_user] = lambda: user
    assert (
        client.post(BASE + "/hidden-tips", json={"tip_id": "unknown", "revision": 0}).status_code
        == 422
    )
    assert client.get(BASE + "/card", params={"source_name": " "}).status_code == 422
    assert (
        client.get(BASE + "/card", params={"source_name": "x", "source_kind": "manual"}).status_code
        == 422
    )
    assert not calls
