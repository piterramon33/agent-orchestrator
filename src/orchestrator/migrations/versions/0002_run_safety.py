"""Run safety: who started a run, approval expiry, token usage, and the tool-execution ledger.

Revision ID: 0002
Revises: 0001
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

JSONType = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def upgrade() -> None:
    with op.batch_alter_table("runs") as batch:  # batch mode keeps SQLite working too
        batch.add_column(sa.Column("created_by", sa.String(128), nullable=True))
        batch.add_column(
            sa.Column("approval_expires_at", sa.DateTime(timezone=True), nullable=True)
        )
        batch.add_column(sa.Column("usage", JSONType, nullable=True))

    op.create_table(
        "tool_executions",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column(
            "run_id", sa.String(36), sa.ForeignKey("runs.id", ondelete="CASCADE"), nullable=False
        ),
        sa.Column("tool_use_id", sa.String(128), nullable=False),
        sa.Column("tool", sa.String(128), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("result", JSONType, nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.UniqueConstraint("run_id", "tool_use_id", name="uq_tool_executions_run_id_tool_use_id"),
    )
    op.create_index("ix_tool_executions_run_id", "tool_executions", ["run_id"])


def downgrade() -> None:
    op.drop_table("tool_executions")
    with op.batch_alter_table("runs") as batch:
        batch.drop_column("usage")
        batch.drop_column("approval_expires_at")
        batch.drop_column("created_by")
