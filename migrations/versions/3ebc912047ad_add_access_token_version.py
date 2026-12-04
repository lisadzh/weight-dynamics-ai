"""Invalidate old access tokens when account access changes."""

import sqlalchemy as sa
from alembic import op

revision = "3ebc912047ad"
down_revision = "2d9a5c4b8f31"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "users", sa.Column("access_token_version", sa.Integer(), server_default="0", nullable=False)
    )


def downgrade() -> None:
    op.drop_column("users", "access_token_version")
