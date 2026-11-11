from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from weight_dynamics.services.support_policy import (
    COOLDOWN,
    EVIDENCE,
    POLICY_VERSION,
    TIPS,
    SupportContext,
    SupportPreferences,
    select_support_tip,
)

NOW = datetime(2026, 11, 11, 12, tzinfo=UTC)


@pytest.mark.parametrize(
    "context,tip,trigger",
    (
        (SupportContext(0, None), "start_history", "no_history"),
        (SupportContext(0, 20), "refresh_history", "stale_history"),
        (SupportContext(3, 8), "refresh_history", "stale_history"),
        (SupportContext(4, 0), "build_history", "building_history"),
        (SupportContext(5, 0, (0, 7, 7, 7)), "activity_gaps", "activity_missing"),
        (SupportContext(5, 0, (5, 5, 5, 5)), "read_forecast", "history_ready"),
        (SupportContext(5, 0), "read_forecast", "history_ready"),
    ),
)
def test_rule_priorities_and_explanation_codes(context, tip, trigger):
    result = select_support_tip(context, SupportPreferences(), now=NOW)
    assert result.tip.id == tip
    assert result.trigger == trigger
    assert result.reason == "eligible"
    assert result.policy_version == POLICY_VERSION
    assert result.generated_at == NOW


def test_disabled_support_and_hidden_message_do_not_fall_back_to_another_tip():
    context = SupportContext(0, None)
    disabled = select_support_tip(context, SupportPreferences(enabled=False), now=NOW)
    assert disabled.tip is None and disabled.reason == "disabled"
    hidden = select_support_tip(
        context, SupportPreferences(hidden_tip_ids=frozenset({"start_history"})), now=NOW
    )
    assert hidden.tip is None and hidden.reason == "hidden"
    assert hidden.trigger == "no_history"


@pytest.mark.parametrize(
    "elapsed,eligible",
    (
        (timedelta(hours=23, minutes=59), False),
        (COOLDOWN, True),
        (COOLDOWN + timedelta(microseconds=1), True),
        (timedelta(hours=-1), False),
    ),
)
def test_time_based_cooldown_has_inclusive_boundary_and_conservative_future_time(elapsed, eligible):
    prefs = SupportPreferences(last_shown_at=NOW - elapsed)
    result = select_support_tip(SupportContext(5, 0), prefs, now=NOW)
    assert (result.tip is not None) == eligible
    if not eligible:
        assert result.reason == "cooldown"


def test_cooldown_uses_elapsed_time_across_timezone_offsets():
    from datetime import timezone

    same_instant = NOW.astimezone(timezone(timedelta(hours=3)))
    result = select_support_tip(
        SupportContext(5, 0), SupportPreferences(last_shown_at=same_instant), now=NOW
    )
    assert result.tip is None and result.reason == "cooldown"


@pytest.mark.parametrize(
    "context",
    (
        (True, 0),
        (15, 0),
        (2, None),
        (1, 14),
        (0, 0),
        (7, 8),
        (5, -1),
        (5, 0, (8, 7, 7, 7)),
        (5, 0, (True, 7, 7, 7)),
    ),
)
def test_invalid_observation_context_is_rejected(context):
    with pytest.raises((ValueError, TypeError)):
        SupportContext(*context)


def test_policy_is_pure_and_does_not_mark_messages_as_shown():
    prefs = SupportPreferences()
    context = SupportContext(5, 0)
    first = select_support_tip(context, prefs, now=NOW)
    second = select_support_tip(context, prefs, now=NOW)
    assert first == second
    assert prefs.last_shown_at is None
    assert context == SupportContext(5, 0)


def test_all_tip_references_resolve_and_do_not_claim_tested_efficacy():
    ids = [tip.id for tip in TIPS]
    assert len(ids) == len(set(ids))
    references = {item.id: item for item in EVIDENCE}
    assert "smarter2022" in references
    assert references["smarter2022"].evidence_role == "efficacy_limitation"
    for tip in TIPS:
        assert tip.evidence_ids
        assert set(tip.evidence_ids).issubset(references)
        assert tip.evidence_role == "design_rationale_only"


def test_unknown_hidden_tip_ids_are_backward_compatible_and_naive_time_is_rejected():
    prefs = SupportPreferences(hidden_tip_ids=frozenset({"older-catalog-tip"}))
    assert select_support_tip(SupportContext(5, 0), prefs, now=NOW).tip is not None
    with pytest.raises(ValueError, match="timezone-aware"):
        select_support_tip(SupportContext(5, 0), prefs, now=datetime(2026, 11, 11))
    with pytest.raises(ValueError, match="timezone-aware"):
        replace(prefs, last_shown_at=datetime(2026, 11, 11))
