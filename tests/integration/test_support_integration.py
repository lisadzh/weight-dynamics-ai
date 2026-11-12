from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import UUID

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from weight_dynamics.db.models import SupportSettings, User
from weight_dynamics.services.support import SupportService, SupportStateConflictError

pytestmark = pytest.mark.integration
BASE = "/api/v1/support"


def login(client, email):
    password = "support-integration-test-password"
    assert (
        client.post(
            "/api/v1/auth/register", json={"email": email, "password": password}
        ).status_code
        == 201
    )
    response = client.post("/api/v1/auth/login", data={"username": email, "password": password})
    assert response.status_code == 200
    return {"Authorization": "Bearer " + response.json()["access_token"]}


def test_preferences_views_and_hidden_tips_are_owned_and_persist(api_client, integration_engine):
    first = login(api_client, "support-a@example.com")
    second = login(api_client, "support-b@example.com")
    assert api_client.get(BASE + "/preferences").status_code == 401
    card = api_client.get(BASE + "/card", headers=first)
    assert card.json()["status"] == "disabled"
    with Session(integration_engine) as session:
        assert session.scalar(select(SupportSettings)) is None
    changed = api_client.patch(
        BASE + "/preferences", headers=first, json={"revision": 0, "enabled": True}
    )
    assert changed.json()["revision"] == 1
    assert not api_client.get(BASE + "/preferences", headers=second).json()["enabled"]
    a = api_client.get(BASE + "/card", headers=first).json()
    b = api_client.get(BASE + "/card", headers=first).json()
    assert a["tip"]["id"] == "start_history"
    assert api_client.get(BASE + "/preferences", headers=first).json()["last_shown_at"] is None
    assert (
        api_client.post(
            BASE + "/views", headers=second, json={"offer_token": a["offer_token"]}
        ).status_code
        == 409
    )
    viewed = api_client.post(BASE + "/views", headers=first, json={"offer_token": a["offer_token"]})
    assert viewed.status_code == 200 and viewed.json()["recorded"]
    again = api_client.post(BASE + "/views", headers=first, json={"offer_token": a["offer_token"]})
    assert (
        again.json()["already_recorded"] and again.json()["shown_at"] == viewed.json()["shown_at"]
    )
    assert (
        api_client.post(
            BASE + "/views", headers=first, json={"offer_token": b["offer_token"]}
        ).status_code
        == 409
    )
    assert api_client.get(BASE + "/card", headers=first).json()["status"] == "cooldown"
    hidden = api_client.post(
        BASE + "/hidden-tips", headers=first, json={"tip_id": "start_history", "revision": 1}
    )
    assert hidden.json()["hidden_tip_ids"] == ["start_history"]
    assert (
        api_client.patch(
            BASE + "/preferences", headers=first, json={"revision": 1, "enabled": False}
        ).status_code
        == 409
    )
    reset = api_client.patch(
        BASE + "/preferences", headers=first, json={"revision": 2, "reset_hidden": True}
    )
    assert reset.json()["hidden_tip_ids"] == []
    assert reset.json()["last_shown_at"] == viewed.json()["shown_at"]
    assert api_client.get(BASE + "/card", headers=first).json()["status"] == "cooldown"


def test_concurrent_different_offers_accept_one_view(api_client, integration_engine):
    headers = login(api_client, "support-concurrency@example.com")
    assert (
        api_client.patch(
            BASE + "/preferences", headers=headers, json={"revision": 0, "enabled": True}
        ).status_code
        == 200
    )
    offers = [
        api_client.get(BASE + "/card", headers=headers).json()["offer_token"] for _ in range(2)
    ]
    with Session(integration_engine) as session:
        owner = session.scalar(
            select(User).where(User.email == "support-concurrency@example.com")
        ).id

    gate = Barrier(2)

    def acknowledge(token):
        with Session(integration_engine, expire_on_commit=False) as session:
            gate.wait(timeout=10)
            try:
                return (
                    SupportService(session)
                    .confirm_view(owner, offer_token=token, timezone_name="UTC")
                    .recorded
                )
            except SupportStateConflictError:
                return False

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(acknowledge, offers))
    assert sorted(results) == [False, True]
    with Session(integration_engine) as session:
        row = session.get(SupportSettings, UUID(str(owner)))
        assert row.last_shown_at is not None and row.revision == 1
