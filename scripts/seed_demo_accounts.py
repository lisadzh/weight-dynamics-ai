"""Додати до локальної бази п’ять вигаданих профілів для показу застосунку."""

import argparse
import csv
import hashlib
import io
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from getpass import getpass
from random import Random
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from weight_dynamics.core.config import get_settings
from weight_dynamics.core.security import hash_password
from weight_dynamics.data_preparation.activity_csv import ACTIVITY_CSV_FIELDS
from weight_dynamics.data_preparation.research_activity_features import RESEARCH_ACTIVITY_METRICS
from weight_dynamics.db.models import DailyHealthRecord, User, UserProfile, WeightMeasurement
from weight_dynamics.db.models.activity_import import ActivityImport, ActivityImportDay
from weight_dynamics.db.models.support_settings import SupportSettings
from weight_dynamics.schemas import UserRegisterRequest
from weight_dynamics.schemas.user import UserProfileCreate

HISTORY_DAYS = 28
TIMEZONE = "Europe/Kyiv"
ACTIVITY_SOURCE = "Щоденник активності (демо)"


@dataclass(frozen=True)
class Persona:
    username: str
    name: str
    birth_date: date
    sex: Literal["female", "male"]
    height_cm: int
    start_weight_g: int
    month_change_g: int
    steps: int
    activity: int
    sleep: int
    nutrition: tuple[int, int, int]
    notes: tuple[str, str, str]
    support_enabled: bool

    @property
    def email(self) -> str:
        return f"demo.{self.username}@example.com"


PERSONAS = (
    Persona(
        "iryna",
        "Ірина",
        date(1997, 4, 17),
        "female",
        167,
        68000,
        -230,
        7600,
        40,
        452,
        (97, 226, 73),
        (
            "Живу у Львові, працюю з дому в службі підтримки. Буває, що за цілий день виходжу тільки по хліб.",
            "На обід зварила гречку й встигла пройтися до Стрийського парку, поки було світло.",
            "Після роботи зайшла в магазин пішки. Назад трохи обійшла квартал, бо не хотілося відразу додому.",
        ),
        True,
    ),
    Persona(
        "maksym",
        "Максим",
        date(1993, 10, 4),
        "male",
        182,
        81600,
        380,
        10600,
        60,
        460,
        (122, 298, 93),
        (
            "Працюю в сервісному центрі в Черкасах. Як сухо, їду на роботу велосипедом, а в дощ сідаю на тролейбус.",
            "Зранку поїхав через набережну, там майже нікого не було. Назад повертався коротшою дорогою.",
            "Велосипед сьогодні лишив удома. Після роботи вийшли з собакою до Дніпра.",
        ),
        False,
    ),
    Persona(
        "sofiia",
        "Софія",
        date(2000, 2, 9),
        "female",
        174,
        72700,
        45,
        4900,
        25,
        409,
        (92, 241, 76),
        (
            "Живу в Києві й дописую диплом. На зустрічі з керівницею їжджу на Політех, решту доробляю вдома.",
            "Засиділася над таблицями, а зранку поїхала на консультацію. Від метро пройшлася пішки.",
            "Надіслала чернетку керівниці. Увечері вже не відкривала ноутбук і лягла спати раніше.",
        ),
        True,
    ),
    Persona(
        "andrii",
        "Андрій",
        date(1988, 8, 26),
        "male",
        178,
        79300,
        -310,
        9100,
        45,
        425,
        (115, 267, 89),
        (
            "Працюю на складі у Дніпрі. Коли кілька пізніх змін поспіль, годинник сну збивається. Хочу бачити, скільки насправді сплю.",
            "Зі зміни повернувся пізно, тож зранку не ставив будильник. До магазину вийшов уже після обіду.",
            "Зміна закінчилася раніше. Вийшов із маршрутки на зупинку раніше й пройшовся до дому.",
        ),
        True,
    ),
    Persona(
        "marta",
        "Марта",
        date(1991, 6, 12),
        "female",
        162,
        61500,
        185,
        8500,
        36,
        446,
        (88, 206, 70),
        (
            "Працюю продавчинею в продуктовому біля дому у Вінниці. На зміні весь день на ногах, а у вихідні рухаюся зовсім інакше.",
            "Зранку привезли товар. До обіду то приймала коробки, то підміняла колегу на касі. Поїла вже після другої.",
            "Після вечірньої зміни зайшла на зупинку по дорозі додому, але трамвая довго не було. Пройшлася пішки.",
        ),
        False,
    ),
)


def seed_activity(
    session: Session,
    user: User,
    rows: list[tuple[date, tuple[int, int, int, int]]],
    cutoff: datetime,
) -> None:
    zone = ZoneInfo(TIMEZONE)
    csv_content = io.StringIO(newline="")
    writer = csv.writer(csv_content)
    writer.writerow(ACTIVITY_CSV_FIELDS)
    day_rows = []
    for day, metrics in rows:
        available = datetime.combine(day, time.max, tzinfo=zone).astimezone(UTC)
        writer.writerow(
            (day, *metrics, available.isoformat(), "synthetic_demo", ACTIVITY_SOURCE, "synthetic")
        )
        day_rows.append((day, available, metrics))

    batch = ActivityImport(
        user_id=user.id,
        source_kind="synthetic_demo",
        source_name=ACTIVITY_SOURCE,
        availability_basis="synthetic",
        timezone_name=TIMEZONE,
        received_at=cutoff,
        source_sha256=hashlib.sha256(csv_content.getvalue().encode("utf-8")).hexdigest(),
        source_rows=len(day_rows),
    )
    session.add(batch)
    session.flush()
    session.add_all(
        ActivityImportDay(
            import_id=batch.id,
            user_id=user.id,
            observation_date=day,
            declared_available_at=available,
            **dict(zip(RESEARCH_ACTIVITY_METRICS, metrics, strict=True)),
        )
        for day, available, metrics in day_rows
    )


def seed_accounts(
    session: Session,
    password: str,
    now: datetime,
) -> tuple[list[Persona], list[Persona]]:
    if now.utcoffset() is None:
        raise ValueError("A timezone-aware clock is required.")
    zone = ZoneInfo(TIMEZONE)
    today = now.astimezone(zone).date()
    created, skipped = [], []
    for persona in PERSONAS:
        if session.scalar(select(User.id).where(User.email == persona.email)) is not None:
            skipped.append(persona)
            continue

        profile = UserProfileCreate(
            display_name=f"{persona.name} (демо)",
            birth_date=persona.birth_date,
            biological_sex=persona.sex,
            height_cm=Decimal(persona.height_cm),
            timezone=TIMEZONE,
        )
        request = UserRegisterRequest(email=persona.email, password=password, profile=profile)
        user = User(
            email=str(request.email),
            password_hash=hash_password(request.password.get_secret_value()),
            is_admin=False,
            is_active=True,
            profile=UserProfile(**profile.model_dump()),
        )
        session.add(user)
        session.flush()
        session.add(SupportSettings(user_id=user.id, enabled=persona.support_enabled))

        rng = Random(persona.username)
        activity_rows = []
        notes = dict(zip((0, 16, HISTORY_DAYS - 1), persona.notes, strict=True))
        for i in range(HISTORY_DAYS):
            day = today - timedelta(days=HISTORY_DAYS - i)
            weekend = day.weekday() >= 5
            fluctuation = rng.randint(-16, 16) * 10
            weight_g = (
                persona.start_weight_g
                + persona.month_change_g * i // (HISTORY_DAYS - 1)
                + fluctuation
            )
            steps = persona.steps + rng.randint(-1350, 1500) + (700 if weekend else 0)
            active = persona.activity + rng.randint(-14, 17) + (6 if weekend else 0)
            sleep = persona.sleep + rng.randint(-46, 34) + (21 if weekend else 0)
            protein, carbohydrates, fat = (
                target + rng.randint(-delta, delta)
                for target, delta in zip(persona.nutrition, (11, 24, 10), strict=True)
            )
            session.add_all(
                (
                    WeightMeasurement(
                        user_id=user.id,
                        measured_at=datetime.combine(day, time(8, 10), tzinfo=zone),
                        weight_kg=(Decimal(weight_g) / 1000).quantize(Decimal("0.01")),
                        source="demo",
                        note="Демонстраційне вимірювання" if i == 0 else None,
                    ),
                    DailyHealthRecord(
                        user_id=user.id,
                        record_date=day,
                        calories_kcal=4 * (protein + carbohydrates) + 9 * fat,
                        protein_g=protein,
                        carbohydrates_g=carbohydrates,
                        fat_g=fat,
                        water_ml=1550 + steps // 20 + 50 * rng.randint(-5, 5),
                        steps=steps,
                        active_minutes=active,
                        sleep_minutes=sleep,
                        stress_level=rng.randint(1, 3) if weekend else rng.randint(2, 4),
                        source="demo",
                        note=notes.get(i),
                    ),
                )
            )
            light = 128 + steps // 112 + rng.randint(-14, 14)
            vigorous = 0 if i % 4 != 0 else active // 5
            moderate = active - vigorous
            sedentary = 1440 - light - active - sleep
            activity_rows.append((day, (light, moderate, vigorous, sedentary)))
        seed_activity(session, user, activity_rows, now)
        created.append(persona)
    return created, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if get_settings().environment != "local":
        parser.exit(1, "Цей набір можна додати лише в локальному режимі.\n")

    password = getpass("Пароль для нових демо-акаунтів (від 12 символів): ")
    confirmation = getpass("Повторіть пароль: ")
    if password != confirmation:
        parser.exit(1, "Паролі не збігаються. Нічого не додано.\n")
    try:
        UserRegisterRequest(email=PERSONAS[0].email, password=password)
    except ValidationError:
        parser.exit(1, "Пароль має містити від 12 до 128 символів і не бути порожнім.\n")

    from weight_dynamics.db.session import SessionFactory

    try:
        with SessionFactory.begin() as session:
            created, skipped = seed_accounts(session, password, datetime.now(UTC))
    except SQLAlchemyError:
        parser.exit(
            1, "Не вдалося записати набір. Перевірте, чи запущена БД та застосовані міграції.\n"
        )

    for persona in created:
        print(f"Додано: {persona.name} (демо) · {persona.email}")
    for persona in skipped:
        print(f"Уже є, без змін: {persona.email}")
    if created:
        print(
            f"Для кожного нового профілю: {HISTORY_DAYS} вимірювань, "
            "записів щоденника й днів активності."
        )
        print(f"Назва джерела для прогнозу з активністю: {ACTIVITY_SOURCE}")


if __name__ == "__main__":
    main()
