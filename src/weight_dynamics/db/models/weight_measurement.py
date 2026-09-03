from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING
from uuid import UUID

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Numeric,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from weight_dynamics.db.base import Base
from weight_dynamics.db.mixins import TimestampMixin, UUIDPrimaryKeyMixin

if TYPE_CHECKING:
    from weight_dynamics.db.models.user import User


class WeightMeasurement(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """A single body-weight measurement made by a user."""

    __tablename__ = "weight_measurements"
    __table_args__ = (
        CheckConstraint(
            "weight_kg BETWEEN 20 AND 500",
            name="weight_kg_range",
        ),
        CheckConstraint(
            "source IN ('manual', 'csv', 'demo', 'device')",
            name="source_values",
        ),
        UniqueConstraint(
            "user_id",
            "measured_at",
            name="uq_weight_measurements_user_measured_at",
        ),
    )

    user_id: Mapped[UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )
    measured_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )
    weight_kg: Mapped[Decimal] = mapped_column(
        Numeric(5, 2),
        nullable=False,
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
        back_populates="weight_measurements",
    )
