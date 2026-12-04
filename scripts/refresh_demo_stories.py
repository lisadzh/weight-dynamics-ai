"""Замінити лише попередні стандартні нотатки вигаданих профілів."""

import argparse

from seed_demo_accounts import PERSONAS
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from weight_dynamics.core.config import get_settings
from weight_dynamics.db.models import DailyHealthRecord, User

OLD_NOTES = {
    "iryna": (
        "Після переходу на віддалену роботу хочу зрозуміти, скільки рухаюся у звичайні дні.",
        "Замість короткої перерви пройшлася до парку і назад. Після обіду працювалося легше.",
        "Вийшла по каву пішки ще до першої зустрічі. Сподобалося починати ранок на вулиці.",
    ),
    "maksym": (
        "Знову їжджу велосипедом на роботу. Записую поїздки, щоб згадати, як минув тиждень.",
        "Зранку поїхав довшою дорогою вздовж річки. Назад повернувся вже після дощу.",
        "День без велосипеда. Увечері гуляв із собакою трохи довше, ніж зазвичай.",
    ),
    "sofiia": (
        "Пишу диплом і часто засиджуюся. Хочу бачити, як змінюється мій сон у дні з дедлайнами.",
        "Допізна виправляла розділ. Зранку заварила чай і трохи пройшлася перед роботою.",
        "Здала чернетку, закрила ноутбук раніше й нарешті дочитала книжку.",
    ),
    "andrii": (
        "Працюю позмінно. Записую сон і вимірювання, щоб бачити, що відбувається між змінами.",
        "Після пізньої зміни відклав прогулянку на ранок. Вдень трохи довше поспав.",
        "Зміна закінчилася раніше. Додому пішов пішки через сквер.",
    ),
    "marta": (
        "Працюю в майстерні кераміки. Почала записувати, як відрізняються дні за столом і на ярмарках.",
        "Весь день пакувала чашки до ярмарку. Згадала про обід тільки після останньої коробки.",
        "На ярмарку було людно. Додому пішла через старе місто, щоб трохи побути в тиші.",
    ),
}


def refresh_stories(session: Session) -> int:
    updated = 0
    for persona in PERSONAS:
        replacements = dict(zip(OLD_NOTES[persona.username], persona.notes, strict=True))
        records = session.scalars(
            select(DailyHealthRecord)
            .join(User, User.id == DailyHealthRecord.user_id)
            .where(
                User.email == persona.email,
                ~User.is_admin,
                DailyHealthRecord.source == "demo",
                DailyHealthRecord.note.in_(replacements),
            )
            .with_for_update()
        ).all()
        for record in records:
            record.note = replacements[record.note]
            updated += 1
    return updated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if get_settings().environment != "local":
        parser.exit(1, "Оновлення працює лише в локальному режимі.\n")

    from weight_dynamics.db.session import SessionFactory

    try:
        with SessionFactory.begin() as session:
            count = refresh_stories(session)
    except SQLAlchemyError:
        parser.exit(1, "Не вдалося оновити нотатки. Перевірте локальну базу.\n")
    print(f"Оновлено стандартних демонотаток: {count}.")


if __name__ == "__main__":
    main()
