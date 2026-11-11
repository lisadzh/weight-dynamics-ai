from datetime import date, datetime
from uuid import UUID

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from weight_dynamics.db.base import Base
from weight_dynamics.db.mixins import UUIDPrimaryKeyMixin

ACTIVITY_DAY_UNIQUE = "uq_activity_import_days_user_date"


class ActivityImport(UUIDPrimaryKeyMixin, Base):
    """Provenance shared by a user's uploaded activity days."""

    __tablename__ = "activity_imports"
    __table_args__ = (
        UniqueConstraint("id", "user_id", name="uq_activity_imports_id_user"),
        Index("ix_activity_imports_user_received", "user_id", "received_at"),
        CheckConstraint(
            "(source_kind = 'wearable_export' AND availability_basis IN ('recorded', "
            "'import_receipt')) OR "
            "(source_kind = 'synthetic_demo' AND availability_basis = 'synthetic')",
            name="source_basis",
        ),
        CheckConstraint("length(source_sha256) = 64", name="hash_length"),
        CheckConstraint("source_rows BETWEEN 1 AND 4000", name="row_count"),
    )

    user_id: Mapped[UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    source_kind: Mapped[str] = mapped_column(String(20))
    source_name: Mapped[str] = mapped_column(String(120))
    source_sha256: Mapped[str] = mapped_column(String(64))
    availability_basis: Mapped[str] = mapped_column(String(20))
    timezone_name: Mapped[str] = mapped_column(String(64))
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    source_rows: Mapped[int]


class ActivityImportDay(Base):
    """One immutable calendar day; NULL means that the category was unobserved."""

    __tablename__ = "activity_import_days"
    __table_args__ = (
        ForeignKeyConstraint(
            ("import_id", "user_id"),
            ("activity_imports.id", "activity_imports.user_id"),
            ondelete="CASCADE",
        ),
        UniqueConstraint("user_id", "observation_date", name=ACTIVITY_DAY_UNIQUE),
        CheckConstraint(
            "lightly_active_minutes BETWEEN 0 AND 1440 AND "
            "moderately_active_minutes BETWEEN 0 AND 1440 AND "
            "very_active_minutes BETWEEN 0 AND 1440 AND sedentary_minutes BETWEEN 0 AND 1440",
            name="category_ranges",
        ),
        CheckConstraint(
            "coalesce(lightly_active_minutes, 0) + coalesce(moderately_active_minutes, 0) + "
            "coalesce(very_active_minutes, 0) + coalesce(sedentary_minutes, 0) <= 1440",
            name="total_minutes",
        ),
        CheckConstraint(
            "lightly_active_minutes IS NOT NULL OR moderately_active_minutes IS NOT NULL OR "
            "very_active_minutes IS NOT NULL OR sedentary_minutes IS NOT NULL",
            name="has_observation",
        ),
    )

    import_id: Mapped[UUID] = mapped_column(primary_key=True)
    observation_date: Mapped[date] = mapped_column(primary_key=True)
    user_id: Mapped[UUID]
    declared_available_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    lightly_active_minutes: Mapped[float | None]
    moderately_active_minutes: Mapped[float | None]
    very_active_minutes: Mapped[float | None]
    sedentary_minutes: Mapped[float | None]
