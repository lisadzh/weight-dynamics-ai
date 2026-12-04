"""Create a fresh, explicitly synthetic demonstration account and recent history."""

import argparse
from datetime import datetime, time, timedelta
from decimal import Decimal
from getpass import getpass
from zoneinfo import ZoneInfo

from pydantic import ValidationError
from sqlalchemy.exc import IntegrityError

from weight_dynamics.core.security import hash_password
from weight_dynamics.db.models import DailyHealthRecord, User, UserProfile, WeightMeasurement
from weight_dynamics.db.session import SessionFactory
from weight_dynamics.repositories import UserRepository
from weight_dynamics.schemas import UserRegisterRequest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("email", help="An unused demo account address, e.g. demo-dec@example.com")
    args = parser.parse_args()
    password = getpass("Demo password (at least 12 characters): ")
    try:
        request = UserRegisterRequest(email=args.email, password=password)
    except ValidationError:
        parser.exit(1, "Invalid email or password. No account was created.\n")
    zone = ZoneInfo("Europe/Kyiv")
    today = datetime.now(zone).date()
    pattern = ("74.30", "74.45", "74.18", "74.29", "74.12", "74.35", "74.16", "74.20")
    try:
        with SessionFactory.begin() as session:
            if UserRepository(session).get_by_email(str(request.email)) is not None:
                parser.exit(1, "This address already exists. Choose a new demo address.\n")
            user = User(
                email=str(request.email),
                password_hash=hash_password(password),
                profile=UserProfile(display_name="Олена (демо)", timezone=zone.key),
            )
            session.add(user)
            session.flush()
            for i, weight in enumerate(pattern):
                day = today - timedelta(days=len(pattern) - i)
                session.add(
                    WeightMeasurement(
                        user_id=user.id,
                        measured_at=datetime.combine(day, time(8), tzinfo=zone),
                        weight_kg=Decimal(weight),
                        source="demo",
                        note="Синтетичний запис для демонстрації",
                    )
                )
                if i >= 4:
                    session.add(
                        DailyHealthRecord(
                            user_id=user.id,
                            record_date=day,
                            steps=6400 + 300 * i,
                            sleep_minutes=430 + 5 * i,
                            source="demo",
                            note="Синтетичний запис для демонстрації",
                        )
                    )
    except IntegrityError:
        parser.exit(1, "Database rejected the demo records. No partial data was saved.\n")
    print("Demo account created: 8 weight measurements and 4 diary records.")


if __name__ == "__main__":
    main()
