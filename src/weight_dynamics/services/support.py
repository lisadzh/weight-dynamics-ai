import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from uuid import UUID
from zoneinfo import ZoneInfo

from sqlalchemy.orm import Session

from weight_dynamics.data_preparation.application_research_activity import (
    build_application_research_activity_features,
)
from weight_dynamics.data_preparation.application_support import build_application_support_context
from weight_dynamics.repositories import WeightMeasurementRepository
from weight_dynamics.repositories.activity_import import ActivityImportRepository
from weight_dynamics.repositories.support_settings import SupportSettingsRepository
from weight_dynamics.schemas.support import (
    SupportCardResponse,
    SupportEvidenceResponse,
    SupportPreferencesResponse,
    SupportTipResponse,
    SupportViewResponse,
)
from weight_dynamics.services.support_policy import (
    EVIDENCE,
    SupportContext,
    SupportPreferences,
    require_aware,
    select_support_tip,
)
from weight_dynamics.services.support_tokens import (
    TIP_IDS,
    create_support_offer,
    decode_support_offer,
)


class SupportStateConflictError(ValueError):
    pass


def public_preferences(row) -> SupportPreferencesResponse:
    if row is None:
        return SupportPreferencesResponse(
            enabled=False, hidden_tip_ids=[], revision=0, last_shown_at=None
        )
    if (
        type(row.enabled) is not bool
        or type(row.revision) is not int
        or row.revision < 0
        or not isinstance(row.hidden_tip_ids, list)
        or len(row.hidden_tip_ids) > 128
        or any(not isinstance(key, str) or not 1 <= len(key) <= 64 for key in row.hidden_tip_ids)
    ):
        raise ValueError("Invalid stored support settings.")
    if row.last_shown_at is not None:
        require_aware(row.last_shown_at)
    return SupportPreferencesResponse(
        enabled=row.enabled,
        hidden_tip_ids=list(row.hidden_tip_ids),
        revision=row.revision,
        last_shown_at=row.last_shown_at,
    )


def policy_preferences(public: SupportPreferencesResponse) -> SupportPreferences:
    return SupportPreferences(
        public.enabled, frozenset(public.hidden_tip_ids), public.last_shown_at
    )


class SupportService:
    def __init__(
        self,
        session: Session,
        *,
        settings_repository=None,
        measurement_repository=None,
        activity_repository=None,
        clock: Callable[[], datetime] | None = None,
    ):
        self.settings = (
            settings_repository
            if settings_repository is not None
            else SupportSettingsRepository(session)
        )
        self.weights = (
            measurement_repository
            if measurement_repository is not None
            else WeightMeasurementRepository(session)
        )
        self.activity = (
            activity_repository
            if activity_repository is not None
            else ActivityImportRepository(session)
        )
        self.clock = clock if clock is not None else lambda: datetime.now(UTC)

    def preferences(self, user_id: UUID) -> SupportPreferencesResponse:
        return public_preferences(self.settings.get(user_id))

    def update_preferences(
        self, user_id: UUID, *, revision: int, enabled: bool | None, reset_hidden: bool
    ) -> SupportPreferencesResponse:
        with self.settings.transaction(user_id) as row:
            prefs = public_preferences(row)
            if prefs.revision != revision:
                raise SupportStateConflictError
            changed = False
            if enabled is not None and enabled != prefs.enabled:
                row.enabled = enabled
                changed = True
            if reset_hidden and prefs.hidden_tip_ids:
                row.hidden_tip_ids = []
                changed = True
            if changed:
                row.revision += 1
            result = public_preferences(row)
        return result

    def hide(self, user_id: UUID, *, tip_id: str, revision: int) -> SupportPreferencesResponse:
        if tip_id not in TIP_IDS:
            raise ValueError("Unknown support tip.")
        with self.settings.transaction(user_id) as row:
            prefs = public_preferences(row)
            if tip_id not in prefs.hidden_tip_ids:
                if prefs.revision != revision:
                    raise SupportStateConflictError
                row.hidden_tip_ids = sorted(set(prefs.hidden_tip_ids) | {tip_id})
                row.revision += 1
            result = public_preferences(row)
        return result

    def _context(
        self,
        user_id: UUID,
        now: datetime,
        timezone_name: str,
        source_name: str | None,
        source_kind: str | None,
    ) -> SupportContext:
        context = build_application_support_context(
            self.weights.list_all_for_user(user_id),
            user_id=user_id,
            cutoff=now,
            timezone_name=timezone_name,
        )
        if source_name is not None:
            if source_kind not in ("wearable_export", "synthetic_demo") or not source_name.strip():
                raise ValueError("Choose an exact supported activity source.")
            if context.observed_weight_days_14 >= 5 and context.latest_weight_age_days <= 7:
                activity = build_application_research_activity_features(
                    self.activity.feature_snapshots(
                        user_id,
                        cutoff=now,
                        timezone_name=timezone_name,
                        source_name=source_name,
                        source_kind=source_kind,
                        lag_days=1,
                    ),
                    user_id=user_id,
                    cutoff=now,
                    timezone_name=timezone_name,
                    source_name=source_name,
                    source_kind=source_kind,
                    lag_days=1,
                )
                counts = tuple(int(value) for value in activity.features.values[1::2])
                context = SupportContext(
                    context.observed_weight_days_14, context.latest_weight_age_days, counts
                )
        return context

    @staticmethod
    def _fingerprint(context, now, timezone_name, source_name, source_kind):
        value = {
            "context": asdict(context),
            "origin": now.astimezone(ZoneInfo(timezone_name)).date().isoformat(),
            "timezone": timezone_name,
            "source": source_name,
            "kind": source_kind,
        }
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

    @staticmethod
    def _why(context, trigger, source_name):
        if trigger == "no_history":
            return "У доступній історії поки немає дат із вимірюваннями ваги."
        if trigger == "stale_history":
            return f"Останній доступній даті з вагою {context.latest_weight_age_days} дн. Для поточного прогнозу потрібна давність не більше 7 днів."
        if trigger == "building_history":
            return f"За останні 14 днів доступно {context.observed_weight_days_14} дат із вагою; поточний прогноз потребує щонайменше 5."
        if trigger == "activity_missing":
            return f"Для вибраного джерела «{source_name}» є категорія активності з менш ніж 5 спостережуваними днями у вікні."
        return f"Доступно {context.observed_weight_days_14} дат із вагою за 14 днів. Підказка допомагає читати результат без оцінювання ваших дій за одним числом."

    def card(
        self,
        user_id: UUID,
        *,
        timezone_name: str,
        source_name: str | None = None,
        source_kind: str | None = None,
    ) -> SupportCardResponse:
        now = self.clock()
        require_aware(now)
        prefs = self.preferences(user_id)
        preliminary = select_support_tip(
            SupportContext(0, None), policy_preferences(prefs), now=now
        )
        if preliminary.reason in ("disabled", "cooldown"):
            return SupportCardResponse(
                generated_at=now, preferences=prefs, status=preliminary.reason
            )
        context = self._context(user_id, now, timezone_name, source_name, source_kind)
        decision = select_support_tip(context, policy_preferences(prefs), now=now)
        if decision.tip is None:
            return SupportCardResponse(generated_at=now, preferences=prefs, status=decision.reason)
        tip = decision.tip
        token, expires = create_support_offer(
            user_id,
            tip.id,
            self._fingerprint(context, now, timezone_name, source_name, source_kind),
            prefs.revision,
            now=now,
            source_name=source_name,
            source_kind=source_kind,
        )
        references = {item.id: item for item in EVIDENCE}
        return SupportCardResponse(
            generated_at=now,
            preferences=prefs,
            status="available",
            offer_token=token,
            expires_at=expires,
            tip=SupportTipResponse(
                id=tip.id,
                title=tip.title,
                body=tip.body,
                action_label=tip.action_label,
                action_section=tip.action_section,
                why=self._why(context, decision.trigger, source_name),
                evidence=[
                    SupportEvidenceResponse(**asdict(references[key])) for key in tip.evidence_ids
                ],
            ),
        )

    def confirm_view(
        self, user_id: UUID, *, offer_token: str, timezone_name: str
    ) -> SupportViewResponse:
        now = self.clock()
        claims = decode_support_offer(offer_token, user_id, now=now)
        with self.settings.transaction(user_id) as row:
            prefs = public_preferences(row)
            if row.last_offer_id == claims.offer_id and row.last_tip_id == claims.tip_id:
                result = SupportViewResponse(
                    recorded=False, already_recorded=True, shown_at=row.last_shown_at
                )
            else:
                if not prefs.enabled or prefs.revision != claims.revision:
                    raise SupportStateConflictError
                context = self._context(
                    user_id, now, timezone_name, claims.source_name, claims.source_kind
                )
                decision = select_support_tip(context, policy_preferences(prefs), now=now)
                if (
                    decision.tip is None
                    or decision.tip.id != claims.tip_id
                    or claims.context_hash
                    != self._fingerprint(
                        context, now, timezone_name, claims.source_name, claims.source_kind
                    )
                ):
                    raise SupportStateConflictError
                row.last_shown_at = now.astimezone(UTC)
                row.last_tip_id = claims.tip_id
                row.last_offer_id = claims.offer_id
                result = SupportViewResponse(
                    recorded=True, already_recorded=False, shown_at=row.last_shown_at
                )
        return result
