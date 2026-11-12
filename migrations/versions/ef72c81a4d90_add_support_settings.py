"""Add per-user support preferences and last confirmed view.

Revision ID: ef72c81a4d90
Revises: 614d71c421fe
"""

import sqlalchemy as sa
from alembic import op

revision: str = "ef72c81a4d90"
down_revision: str = "614d71c421fe"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "support_settings",
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("enabled", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column("hidden_tip_ids", sa.JSON(), server_default=sa.text("'[]'"), nullable=False),
        sa.Column("revision", sa.Integer(), server_default="0", nullable=False),
        sa.Column("last_shown_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_tip_id", sa.String(40), nullable=True),
        sa.Column("last_offer_id", sa.Uuid(), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.PrimaryKeyConstraint("user_id", name=op.f("pk_support_settings")),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            ondelete="CASCADE",
            name=op.f("fk_support_settings_user_id_users"),
        ),
        sa.CheckConstraint("revision >= 0", name=op.f("ck_support_settings_nonnegative_revision")),
        sa.CheckConstraint(
            "(last_shown_at IS NULL AND last_tip_id IS NULL AND last_offer_id IS NULL) OR "
            "(last_shown_at IS NOT NULL AND last_tip_id IS NOT NULL AND last_offer_id IS NOT NULL)",
            name=op.f("ck_support_settings_view_fields_together"),
        ),
    )


def downgrade() -> None:
    op.drop_table("support_settings")
