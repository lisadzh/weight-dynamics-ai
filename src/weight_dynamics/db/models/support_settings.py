from datetime import datetime
from uuid import UUID

from sqlalchemy import JSON, Boolean, CheckConstraint, DateTime, ForeignKey, String, false, text
from sqlalchemy.orm import Mapped, mapped_column

from weight_dynamics.db.base import Base
from weight_dynamics.db.mixins import TimestampMixin


class SupportSettings(TimestampMixin, Base):
    """User-owned preferences and last acknowledged view; not a research event log."""

    __tablename__ = "support_settings"
    __table_args__ = (
        CheckConstraint("revision >= 0", name="nonnegative_revision"),
        CheckConstraint(
            "(last_shown_at IS NULL AND last_tip_id IS NULL AND last_offer_id IS NULL) OR "
            "(last_shown_at IS NOT NULL AND last_tip_id IS NOT NULL AND last_offer_id IS NOT NULL)",
            name="view_fields_together",
        ),
    )

    user_id: Mapped[UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    enabled: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    hidden_tip_ids: Mapped[list[str]] = mapped_column(
        JSON, default=list, server_default=text("'[]'")
    )
    revision: Mapped[int] = mapped_column(default=0, server_default="0")
    last_shown_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_tip_id: Mapped[str | None] = mapped_column(String(40))
    last_offer_id: Mapped[UUID | None]
