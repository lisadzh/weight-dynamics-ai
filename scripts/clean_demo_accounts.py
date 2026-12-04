"""Прибрати вибрані зайві акаунти з локальної бази для демонстрації."""

import argparse
from dataclasses import dataclass
from uuid import UUID

from seed_demo_accounts import PERSONAS
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from weight_dynamics.core.config import get_settings
from weight_dynamics.db.models import DailyHealthRecord, User, WeightMeasurement
from weight_dynamics.db.models.activity_import import ActivityImportDay

DEMO_EMAILS = frozenset(persona.email for persona in PERSONAS)


@dataclass(frozen=True)
class Account:
    id: UUID
    email: str
    measurements: int
    diary: int
    activity: int


def require_demo_roster(session: Session) -> None:
    cohort = session.scalars(
        select(User).where(User.email.in_(DEMO_EMAILS), User.is_active, ~User.is_admin)
    ).all()
    if {u.email for u in cohort} != DEMO_EMAILS or any(
        not u.profile or len(u.weight_measurements) < 5 or not u.daily_health_records
        for u in cohort
    ):
        raise ValueError("Спочатку додайте всі п’ять активних демо-акаунтів із записами.")


def account_counts(model):
    return (
        select(model.user_id.label("owner"), func.count().label("total"))
        .group_by(model.user_id)
        .subquery()
    )


def list_candidates(session: Session) -> list[Account]:
    require_demo_roster(session)
    weights = account_counts(WeightMeasurement)
    diary = account_counts(DailyHealthRecord)
    activity = account_counts(ActivityImportDay)
    rows = session.execute(
        select(
            User.id,
            User.email,
            func.coalesce(weights.c.total, 0),
            func.coalesce(diary.c.total, 0),
            func.coalesce(activity.c.total, 0),
        )
        .outerjoin(weights, weights.c.owner == User.id)
        .outerjoin(diary, diary.c.owner == User.id)
        .outerjoin(activity, activity.c.owner == User.id)
        .where(~User.is_admin, User.email.not_in(DEMO_EMAILS))
        .order_by(User.email)
    )
    return [Account(*row) for row in rows]


def delete_selected(session: Session, selected: list[Account]) -> None:
    # Validate the current roster, identities and roles after the user's review.
    require_demo_roster(session)
    if not selected:
        return
    targets = session.scalars(
        select(User).where(User.id.in_([item.id for item in selected])).with_for_update()
    ).all()
    by_id = {user.id: user for user in targets}
    for item in selected:
        user = by_id.get(item.id)
        if user is None or user.email != item.email or user.is_admin or user.email in DEMO_EMAILS:
            raise ValueError("Список або права змінилися. Запустіть перевірку ще раз.")

    # Reject a selection that changed after preview, including new related records.
    current = {item.id: item for item in list_candidates(session)}
    if any(current.get(item.id) != item for item in selected):
        raise ValueError("Кількість записів змінилася після перегляду. Нічого не видалено.")
    for user in targets:
        session.delete(user)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", action="store_true", help="Лише показати список, без змін.")
    args = parser.parse_args()
    settings = get_settings()
    if settings.environment != "local":
        parser.exit(1, "Очищення працює лише в локальному режимі.\n")

    from weight_dynamics.db.session import SessionFactory

    try:
        with SessionFactory() as session:
            candidates = list_candidates(session)
        if not candidates:
            print("Зайвих акаунтів немає.")
            return
        print("П’ять демо-акаунтів та всі адміністратори залишаться в базі.")
        print("Інші акаунти (вимірювання / записи щоденника / дні активності):")
        for index, item in enumerate(candidates, 1):
            print(f"{index}. {item.email} ({item.measurements} / {item.diary} / {item.activity})")
        if args.review:
            return

        raw = input("Номери лише тих акаунтів, які треба видалити (через пробіл; Enter = вихід): ")
        if not raw.strip():
            print("Змін немає.")
            return
        try:
            indices = sorted({int(token) for token in raw.split()})
            if indices[0] < 1 or indices[-1] > len(candidates):
                raise ValueError
        except ValueError:
            parser.exit(1, "Некоректні номери. Змін немає.\n")

        selected = [candidates[i - 1] for i in indices]
        print("Буде видалено разом із пов’язаними записами:")
        for item in selected:
            print(f"  {item.email}")
        if input("Для підтвердження введіть DELETE: ").strip() != "DELETE":
            print("Видалення скасовано.")
            return

        with SessionFactory.begin() as session:
            delete_selected(session, selected)
    except (EOFError, KeyboardInterrupt):
        parser.exit(1, "\nВидалення скасовано.\n")
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")
    except SQLAlchemyError:
        parser.exit(1, "Не вдалося завершити очищення. Перевірте локальну базу.\n")

    print(f"Видалено: {len(selected)}.")


if __name__ == "__main__":
    main()
