"""Add the administrator flag with a non-privileged default."""

import sqlalchemy as sa
from alembic import op

revision = "2d9a5c4b8f31"
down_revision = "ef72c81a4d90"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "users", sa.Column("is_admin", sa.Boolean(), server_default=sa.false(), nullable=False)
    )


def downgrade() -> None:
    op.drop_column("users", "is_admin")
