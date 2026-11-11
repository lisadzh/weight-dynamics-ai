"""Versioned rule-based support prototype, not a validated health intervention."""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal

POLICY_VERSION = "support_rules_v1"
COOLDOWN = timedelta(hours=24)


@dataclass(frozen=True, slots=True)
class EvidenceReference:
    id: str
    title: str
    year: int
    url: str
    evidence_role: Literal["design_rationale", "efficacy_limitation"]


EVIDENCE = (
    EvidenceReference(
        "burke2011",
        "Self-monitoring in weight loss: a systematic review of the literature",
        2011,
        "https://pubmed.ncbi.nlm.nih.gov/21185970/",
        "design_rationale",
    ),
    EvidenceReference(
        "nahumshani2018",
        "Just-in-Time Adaptive Interventions in Mobile Health: Key Components and Design Principles",
        2018,
        "https://pubmed.ncbi.nlm.nih.gov/27663578/",
        "design_rationale",
    ),
    EvidenceReference(
        "smarter2022",
        "The Effect of Tailored, Daily, Smartphone Feedback at 12 Months: SMARTER Trial",
        2022,
        "https://pubmed.ncbi.nlm.nih.gov/35787516/",
        "efficacy_limitation",
    ),
)


@dataclass(frozen=True, slots=True)
class SupportTip:
    id: str
    title: str
    body: str
    action_label: str
    action_section: Literal["weight", "forecast"]
    evidence_ids: tuple[str, ...]
    evidence_role: Literal["design_rationale_only"] = "design_rationale_only"


TIPS = (
    SupportTip(
        "start_history",
        "Можна почати з одного запису",
        "Історія може початися з одного фактичного вимірювання. "
        "Оберіть зручний для себе темп ведення записів.",
        "До вимірювань",
        "weight",
        ("burke2011", "nahumshani2018"),
    ),
    SupportTip(
        "refresh_history",
        "Можна продовжити з нового запису",
        "Останнє доступне вимірювання старше за 7 днів. Якщо хочете оновити прогноз, "
        "можна почати з поточного фактичного вимірювання, коли вам зручно. "
        "Пропущені значення не потрібно вигадувати.",
        "До вимірювань",
        "weight",
        ("burke2011", "nahumshani2018"),
    ),
    SupportTip(
        "build_history",
        "Ваша історія поступово наповнюється",
        "Для цієї версії прогнозу потрібні щонайменше п’ять дат із вагою за останні "
        "14 днів. Це технічна умова розрахунку. Додавайте лише фактичні вимірювання.",
        "Переглянути історію",
        "weight",
        ("burke2011", "nahumshani2018"),
    ),
    SupportTip(
        "activity_gaps",
        "Невідоме — не нуль",
        "Частині категорій активності бракує спостережень для середнього. "
        "Перевірка джерела покаже, де є пропуски та які значення доступні для прогнозу.",
        "Перевірити активність",
        "forecast",
        ("nahumshani2018",),
    ),
    SupportTip(
        "read_forecast",
        "Окреме число — частина картини",
        "Прогноз є оцінкою за доступними даними. Перегляньте його разом з історією "
        "ваги та базовим прогнозом. Окреме число не визначає успіх ваших дій.",
        "Переглянути прогноз",
        "forecast",
        ("nahumshani2018",),
    ),
)


@dataclass(frozen=True, slots=True)
class SupportContext:
    observed_weight_days_14: int
    latest_weight_age_days: int | None
    activity_observed_days: tuple[int, int, int, int] | None = None

    def __post_init__(self) -> None:
        if (
            type(self.observed_weight_days_14) is not int
            or not 0 <= self.observed_weight_days_14 <= 14
        ):
            raise ValueError("Observed weight days must be an integer in 0..14.")
        age = self.latest_weight_age_days
        if age is not None and (type(age) is not int or age < 0):
            raise ValueError("Latest weight age must be a nonnegative integer or None.")
        if self.observed_weight_days_14 > 0 and (age is None or age > 13):
            raise ValueError("Recent weight dates disagree with latest weight age.")
        if self.observed_weight_days_14 == 0 and age is not None and age <= 13:
            raise ValueError("A weight date within fourteen days cannot have zero observations.")
        if self.observed_weight_days_14 > 0 and self.observed_weight_days_14 > 14 - age:
            raise ValueError("Too many distinct weight dates for the latest observation age.")
        counts = self.activity_observed_days
        if counts is not None and (
            not isinstance(counts, tuple)
            or len(counts) != 4
            or any(type(value) is not int or not 0 <= value <= 7 for value in counts)
        ):
            raise ValueError("Activity coverage must have four integer counts in 0..7.")


@dataclass(frozen=True, slots=True)
class SupportPreferences:
    enabled: bool = True
    hidden_tip_ids: frozenset[str] = frozenset()
    last_shown_at: datetime | None = None

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise TypeError("Support enabled must be a boolean.")
        if not isinstance(self.hidden_tip_ids, frozenset) or any(
            not isinstance(value, str) for value in self.hidden_tip_ids
        ):
            raise TypeError("Hidden tips must be a frozenset of IDs.")
        if self.last_shown_at is not None:
            require_aware(self.last_shown_at)


@dataclass(frozen=True, slots=True)
class SupportDecision:
    policy_version: str
    generated_at: datetime
    tip: SupportTip | None
    reason: Literal["eligible", "disabled", "cooldown", "hidden"]
    trigger: (
        Literal[
            "no_history", "stale_history", "building_history", "activity_missing", "history_ready"
        ]
        | None
    )


def require_aware(value: datetime) -> None:
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("Support policy timestamps must be timezone-aware.")


def select_support_tip(
    context: SupportContext,
    preferences: SupportPreferences,
    *,
    now: datetime,
) -> SupportDecision:
    """Select at most one static, explainable card; no DB, model, clock read or delivery.

    The calling layer must bind context/preferences to the authenticated account,
    construct trustworthy counts and persist feedback if delivery is implemented.
    The current function does not increment an impression or mark a message shown.
    """
    if not isinstance(context, SupportContext) or not isinstance(preferences, SupportPreferences):
        raise TypeError("Use validated support context and preferences.")
    require_aware(now)
    instant = now.astimezone(UTC)
    if not preferences.enabled:
        return SupportDecision(POLICY_VERSION, instant, None, "disabled", None)
    if preferences.last_shown_at is not None:
        elapsed = instant - preferences.last_shown_at.astimezone(UTC)
        if elapsed < COOLDOWN:
            return SupportDecision(POLICY_VERSION, instant, None, "cooldown", None)
    if context.latest_weight_age_days is None:
        chosen, trigger = TIPS[0], "no_history"
    elif context.latest_weight_age_days > 7:
        chosen, trigger = TIPS[1], "stale_history"
    elif context.observed_weight_days_14 < 5:
        chosen, trigger = TIPS[2], "building_history"
    elif context.activity_observed_days is not None and min(context.activity_observed_days) < 5:
        chosen, trigger = TIPS[3], "activity_missing"
    else:
        chosen, trigger = TIPS[4], "history_ready"
    if chosen.id in preferences.hidden_tip_ids:
        return SupportDecision(POLICY_VERSION, instant, None, "hidden", trigger)
    return SupportDecision(POLICY_VERSION, instant, chosen, "eligible", trigger)
