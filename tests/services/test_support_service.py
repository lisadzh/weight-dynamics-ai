from contextlib import contextmanager
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from uuid import uuid4

import pytest

from weight_dynamics.data_preparation.application_research_weight import (
    ResearchWeightSnapshotUnavailableError,
)
from weight_dynamics.data_preparation.application_support import build_application_support_context
from weight_dynamics.services.support import SupportService, SupportStateConflictError
from weight_dynamics.services.support_tokens import InvalidSupportOfferError

NOW = datetime(2026, 11, 11, 12, tzinfo=UTC)


class MemorySettings:
    def __init__(self):
        self.rows = {}

    def get(self, user):
        return self.rows.get(user)

    @contextmanager
    def transaction(self, user):
        before = deepcopy(self.rows)
        row = self.rows.setdefault(
            user,
            SimpleNamespace(
                enabled=False,
                hidden_tip_ids=[],
                revision=0,
                last_shown_at=None,
                last_tip_id=None,
                last_offer_id=None,
            ),
        )
        try:
            yield row
        except Exception:
            self.rows = before
            raise


def record(user, age=0, **changes):
    value = SimpleNamespace(
        id=uuid4(),
        user_id=user,
        measured_at=NOW - timedelta(days=age),
        weight_kg=Decimal("74.00"),
        created_at=NOW - timedelta(days=20),
        updated_at=NOW - timedelta(days=20),
    )
    for key, item in changes.items():
        setattr(value, key, item)
    return value


@pytest.fixture
def setup():
    user = uuid4()
    repository = MemorySettings()
    rows = []
    clock = [NOW]
    weights = SimpleNamespace(list_all_for_user=lambda owner: rows if owner == user else [])
    service = SupportService(
        None,
        settings_repository=repository,
        measurement_repository=weights,
        activity_repository=SimpleNamespace(),
        clock=lambda: clock[0],
    )
    return user, service, repository, rows, clock


def enable(user, service):
    return service.update_preferences(user, revision=0, enabled=True, reset_hidden=False)


def test_off_by_default_and_get_does_not_create_settings(setup):
    user, service, repository, _, _ = setup
    assert not service.preferences(user).enabled
    assert service.card(user, timezone_name="UTC").status == "disabled"
    assert repository.rows == {}


def test_read_offer_does_not_start_cooldown_and_confirmation_is_idempotent(setup):
    user, service, repository, _, _ = setup
    enable(user, service)
    a = service.card(user, timezone_name="UTC")
    b = service.card(user, timezone_name="UTC")
    assert a.tip.id == "start_history" and a.offer_token != b.offer_token
    assert repository.get(user).last_shown_at is None
    first = service.confirm_view(user, offer_token=a.offer_token, timezone_name="UTC")
    again = service.confirm_view(user, offer_token=a.offer_token, timezone_name="UTC")
    assert first.recorded and again.already_recorded and not again.recorded
    assert first.shown_at == again.shown_at == NOW
    assert repository.get(user).revision == 1
    with pytest.raises(SupportStateConflictError):
        service.confirm_view(user, offer_token=b.offer_token, timezone_name="UTC")
    assert service.card(user, timezone_name="UTC").status == "cooldown"


def test_cooldown_exact_24_hours_and_reset_does_not_bypass_it(setup):
    user, service, _, _, clock = setup
    enable(user, service)
    card = service.card(user, timezone_name="UTC")
    service.confirm_view(user, offer_token=card.offer_token, timezone_name="UTC")
    service.hide(user, tip_id=card.tip.id, revision=1)
    service.update_preferences(user, revision=2, enabled=None, reset_hidden=True)
    clock[0] = NOW + timedelta(hours=24, microseconds=-1)
    assert service.card(user, timezone_name="UTC").status == "cooldown"
    clock[0] += timedelta(microseconds=1)
    assert service.card(user, timezone_name="UTC").status == "available"


def test_hide_persists_without_replacing_selected_tip_and_is_idempotent(setup):
    user, service, _, _, _ = setup
    enable(user, service)
    result = service.hide(user, tip_id="start_history", revision=1)
    assert result.hidden_tip_ids == ["start_history"]
    assert service.hide(user, tip_id="start_history", revision=1).revision == 2
    assert service.card(user, timezone_name="UTC").status == "hidden"
    service.update_preferences(user, revision=2, enabled=None, reset_hidden=True)
    assert service.card(user, timezone_name="UTC").tip.id == "start_history"


@pytest.mark.parametrize("change", ["disabled", "hidden", "weights", "timezone", "expired"])
def test_pending_offer_cannot_override_changed_context_or_preferences(setup, change):
    user, service, repository, rows, clock = setup
    enable(user, service)
    card = service.card(user, timezone_name="UTC")
    zone = "UTC"
    if change == "disabled":
        service.update_preferences(user, revision=1, enabled=False, reset_hidden=False)
    elif change == "hidden":
        service.hide(user, tip_id="start_history", revision=1)
    elif change == "weights":
        rows.append(record(user))
    elif change == "timezone":
        zone = "Europe/Berlin"
    else:
        clock[0] += timedelta(minutes=5)
    with pytest.raises((SupportStateConflictError, InvalidSupportOfferError)):
        service.confirm_view(user, offer_token=card.offer_token, timezone_name=zone)
    assert repository.get(user).last_shown_at is None


def test_preference_revision_rejects_lost_updates_and_other_users_stay_disabled(setup):
    user, service, _, _, _ = setup
    enable(user, service)
    with pytest.raises(SupportStateConflictError):
        service.update_preferences(user, revision=0, enabled=False, reset_hidden=False)
    assert service.preferences(user).enabled
    assert not service.preferences(uuid4()).enabled


@pytest.mark.parametrize(
    ("ages", "expected"),
    [
        ([], "start_history"),
        ([20], "refresh_history"),
        ([0, 2], "build_history"),
        ([0, 1, 2, 3, 4], "read_forecast"),
    ],
)
def test_real_metadata_selects_expected_card(setup, ages, expected):
    user, service, _, rows, _ = setup
    rows.extend(record(user, age) for age in ages)
    enable(user, service)
    card = service.card(user, timezone_name="Europe/Berlin")
    assert card.tip.id == expected and card.tip.why
    assert card.tip.evidence_role == "design_rationale_only"


def test_adapter_counts_distinct_local_dates_and_excludes_future_availability():
    user = uuid4()
    rows = [
        record(user),
        record(user),
        record(user, 13),
        record(user, 14),
        record(
            user, 1, created_at=NOW + timedelta(seconds=1), updated_at=NOW + timedelta(seconds=1)
        ),
        record(user, measured_at=NOW + timedelta(hours=1)),
    ]
    context = build_application_support_context(rows, user_id=user, cutoff=NOW, timezone_name="UTC")
    assert context.observed_weight_days_14 == 2 and context.latest_weight_age_days == 0
    midnight = record(user, measured_at=datetime(2026, 11, 10, 23, 30, tzinfo=UTC))
    context = build_application_support_context(
        [midnight], user_id=user, cutoff=NOW, timezone_name="Europe/Berlin"
    )
    assert context.latest_weight_age_days == 0


@pytest.mark.parametrize("case", ["owner", "duplicate", "edited", "naive"])
def test_adapter_rejects_unsafe_snapshots(case):
    user = uuid4()
    row = record(user)
    rows, cutoff = [row], NOW
    error = ValueError
    if case == "owner":
        row.user_id = uuid4()
    elif case == "duplicate":
        rows.append(row)
    elif case == "edited":
        row.updated_at = NOW + timedelta(seconds=1)
        error = ResearchWeightSnapshotUnavailableError
    else:
        cutoff = NOW.replace(tzinfo=None)
    with pytest.raises(error):
        build_application_support_context(rows, user_id=user, cutoff=cutoff, timezone_name="UTC")


def test_activity_hint_uses_only_explicit_source_and_category_counts(setup):
    from weight_dynamics.data_preparation.application_research_activity import (
        ApplicationActivitySnapshot,
    )

    user, service, _, rows, _ = setup
    rows.extend(record(user, age) for age in range(5))
    calls = []
    activity_rows = [
        ApplicationActivitySnapshot(
            uuid4(),
            user,
            (NOW - timedelta(days=age)).date(),
            NOW - timedelta(days=age - 1),
            NOW,
            "UTC",
            "synthetic_demo",
            "watch",
            "synthetic",
            (None if age < 4 else 180.0, 20.0, 0.0, 600.0),
        )
        for age in range(1, 8)
    ]

    def snapshots(owner, **kwargs):
        calls.append((owner, kwargs))
        return activity_rows

    service.activity = SimpleNamespace(feature_snapshots=snapshots)
    enable(user, service)
    assert service.card(user, timezone_name="UTC").tip.id == "read_forecast"
    assert not calls
    card = service.card(
        user, timezone_name="UTC", source_name="watch", source_kind="synthetic_demo"
    )
    assert card.tip.id == "activity_gaps"
    assert calls[0][0] == user and calls[0][1]["lag_days"] == 1
    assert calls[0][1]["source_kind"] == "synthetic_demo"
    assert service.confirm_view(user, offer_token=card.offer_token, timezone_name="UTC").recorded
