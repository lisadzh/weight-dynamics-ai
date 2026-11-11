"""Store imported activity days and file provenance.

Revision ID: 614d71c421fe
Revises: 84bf95b35876
"""

import sqlalchemy as sa
from alembic import op

revision: str = "614d71c421fe"
down_revision: str = "84bf95b35876"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "activity_imports",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("source_kind", sa.String(20), nullable=False),
        sa.Column("source_name", sa.String(120), nullable=False),
        sa.Column("source_sha256", sa.String(64), nullable=False),
        sa.Column("availability_basis", sa.String(20), nullable=False),
        sa.Column("timezone_name", sa.String(64), nullable=False),
        sa.Column("received_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("source_rows", sa.Integer(), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_activity_imports")),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            ondelete="CASCADE",
            name=op.f("fk_activity_imports_user_id_users"),
        ),
        sa.UniqueConstraint("id", "user_id", name="uq_activity_imports_id_user"),
        sa.CheckConstraint(
            "(source_kind = 'wearable_export' AND availability_basis IN ('recorded', "
            "'import_receipt')) OR "
            "(source_kind = 'synthetic_demo' AND availability_basis = 'synthetic')",
            name=op.f("ck_activity_imports_source_basis"),
        ),
        sa.CheckConstraint(
            "length(source_sha256) = 64", name=op.f("ck_activity_imports_hash_length")
        ),
        sa.CheckConstraint(
            "source_rows BETWEEN 1 AND 4000", name=op.f("ck_activity_imports_row_count")
        ),
    )
    op.create_index(
        "ix_activity_imports_user_received",
        "activity_imports",
        ["user_id", "received_at"],
    )

    op.create_table(
        "activity_import_days",
        sa.Column("import_id", sa.Uuid(), nullable=False),
        sa.Column("observation_date", sa.Date(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("declared_available_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("lightly_active_minutes", sa.Float(), nullable=True),
        sa.Column("moderately_active_minutes", sa.Float(), nullable=True),
        sa.Column("very_active_minutes", sa.Float(), nullable=True),
        sa.Column("sedentary_minutes", sa.Float(), nullable=True),
        sa.PrimaryKeyConstraint(
            "import_id", "observation_date", name=op.f("pk_activity_import_days")
        ),
        sa.ForeignKeyConstraint(
            ["import_id", "user_id"],
            ["activity_imports.id", "activity_imports.user_id"],
            ondelete="CASCADE",
            name=op.f("fk_activity_import_days_import_id_activity_imports"),
        ),
        sa.UniqueConstraint(
            "user_id", "observation_date", name="uq_activity_import_days_user_date"
        ),
        sa.CheckConstraint(
            "lightly_active_minutes BETWEEN 0 AND 1440 AND "
            "moderately_active_minutes BETWEEN 0 AND 1440 AND "
            "very_active_minutes BETWEEN 0 AND 1440 AND sedentary_minutes BETWEEN 0 AND 1440",
            name=op.f("ck_activity_import_days_category_ranges"),
        ),
        sa.CheckConstraint(
            "coalesce(lightly_active_minutes, 0) + coalesce(moderately_active_minutes, 0) + "
            "coalesce(very_active_minutes, 0) + coalesce(sedentary_minutes, 0) <= 1440",
            name=op.f("ck_activity_import_days_total_minutes"),
        ),
        sa.CheckConstraint(
            "lightly_active_minutes IS NOT NULL OR moderately_active_minutes IS NOT NULL OR "
            "very_active_minutes IS NOT NULL OR sedentary_minutes IS NOT NULL",
            name=op.f("ck_activity_import_days_has_observation"),
        ),
    )


def downgrade() -> None:
    op.drop_table("activity_import_days")
    op.drop_index("ix_activity_imports_user_received", table_name="activity_imports")
    op.drop_table("activity_imports")
