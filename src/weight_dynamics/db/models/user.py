from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import TYPE_CHECKING
from uuid import UUID

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    ForeignKey,
    Integer,
    Numeric,
    String,
    false,
    true,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from weight_dynamics.db.base import Base
from weight_dynamics.db.mixins import TimestampMixin, UUIDPrimaryKeyMixin

if TYPE_CHECKING:
    from weight_dynamics.db.models.daily_health_record import DailyHealthRecord
    from weight_dynamics.db.models.weight_measurement import WeightMeasurement


class User(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Application user and owner of personal data."""

    __tablename__ = "users"

    email: Mapped[str] = mapped_column(
        String(320),
        nullable=False,
        unique=True,
        index=True,
    )
    password_hash: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        server_default=true(),
    )

    is_admin: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )

    access_token_version: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )

    profile: Mapped[UserProfile | None] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
        uselist=False,
    )

    weight_measurements: Mapped[list[WeightMeasurement]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="WeightMeasurement.measured_at",
    )

    daily_health_records: Mapped[list[DailyHealthRecord]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="DailyHealthRecord.record_date",
    )


class UserProfile(TimestampMixin, Base):
    """Personal parameters used by analytics and forecasting."""

    __tablename__ = "user_profiles"
    __table_args__ = (
        CheckConstraint(
            "height_cm IS NULL OR height_cm BETWEEN 80 AND 250",
            name="height_cm_range",
        ),
        CheckConstraint(
            """
            biological_sex IS NULL
            OR biological_sex IN (
                'female',
                'male',
                'other',
                'prefer_not_to_say'
            )
            """,
            name="biological_sex_values",
        ),
    )

    user_id: Mapped[UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"),
        primary_key=True,
    )
    display_name: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )
    birth_date: Mapped[date | None] = mapped_column(
        Date,
        nullable=True,
    )
    biological_sex: Mapped[str | None] = mapped_column(
        String(20),
        nullable=True,
    )
    height_cm: Mapped[Decimal | None] = mapped_column(
        Numeric(5, 2),
        nullable=True,
    )
    timezone: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        default="UTC",
        server_default="UTC",
    )

    user: Mapped[User] = relationship(
        back_populates="profile",
    )
