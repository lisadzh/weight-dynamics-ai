from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import TYPE_CHECKING
from uuid import UUID

from sqlalchemy import (
    CheckConstraint,
    Date,
    ForeignKey,
    Integer,
    Numeric,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from weight_dynamics.db.base import Base
from weight_dynamics.db.mixins import TimestampMixin, UUIDPrimaryKeyMixin

if TYPE_CHECKING:
    from weight_dynamics.db.models.user import User


class DailyHealthRecord(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Daily health and lifestyle factors reported by a user."""

    __tablename__ = "daily_health_records"
    __table_args__ = (
        CheckConstraint(
            "calories_kcal IS NULL OR calories_kcal BETWEEN 0 AND 20000",
            name="calories_kcal_range",
        ),
        CheckConstraint(
            """
            (protein_g IS NULL OR protein_g BETWEEN 0 AND 2000)
            AND (
                carbohydrates_g IS NULL
                OR carbohydrates_g BETWEEN 0 AND 2000
            )
            AND (fat_g IS NULL OR fat_g BETWEEN 0 AND 2000)
            """,
            name="macronutrients_range",
        ),
        CheckConstraint(
            "water_ml IS NULL OR water_ml BETWEEN 0 AND 20000",
            name="water_ml_range",
        ),
        CheckConstraint(
            "steps IS NULL OR steps BETWEEN 0 AND 200000",
            name="steps_range",
        ),
        CheckConstraint(
            """
            active_minutes IS NULL
            OR active_minutes BETWEEN 0 AND 1440
            """,
            name="active_minutes_range",
        ),
        CheckConstraint(
            """
            sleep_minutes IS NULL
            OR sleep_minutes BETWEEN 0 AND 1440
            """,
            name="sleep_minutes_range",
        ),
        CheckConstraint(
            """
            stress_level IS NULL
            OR stress_level BETWEEN 1 AND 5
            """,
            name="stress_level_range",
        ),
        CheckConstraint(
            "source IN ('manual', 'csv', 'demo', 'device')",
            name="source_values",
        ),
        CheckConstraint(
            """
            calories_kcal IS NOT NULL
            OR protein_g IS NOT NULL
            OR carbohydrates_g IS NOT NULL
            OR fat_g IS NOT NULL
            OR water_ml IS NOT NULL
            OR steps IS NOT NULL
            OR active_minutes IS NOT NULL
            OR sleep_minutes IS NOT NULL
            OR stress_level IS NOT NULL
            """,
            name="has_observation",
        ),
        UniqueConstraint(
            "user_id",
            "record_date",
            name="uq_daily_health_records_user_record_date",
        ),
    )

    user_id: Mapped[UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )
    record_date: Mapped[date] = mapped_column(
        Date,
        nullable=False,
    )
    calories_kcal: Mapped[Decimal | None] = mapped_column(
        Numeric(7, 2),
        nullable=True,
    )
    protein_g: Mapped[Decimal | None] = mapped_column(
        Numeric(6, 2),
        nullable=True,
    )
    carbohydrates_g: Mapped[Decimal | None] = mapped_column(
        Numeric(6, 2),
        nullable=True,
    )
    fat_g: Mapped[Decimal | None] = mapped_column(
        Numeric(6, 2),
        nullable=True,
    )
    water_ml: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )
    steps: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )
    active_minutes: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )
    sleep_minutes: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )
    stress_level: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )
    source: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="manual",
        server_default="manual",
    )
    note: Mapped[str | None] = mapped_column(
        String(500),
        nullable=True,
    )

    user: Mapped[User] = relationship(
        back_populates="daily_health_records",
    )
