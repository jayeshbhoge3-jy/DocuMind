"""chunk_embedding_metadata

Revision ID: 0004
Revises: 0003
Create Date: 2026-11-29 16:10:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "chunks",
        sa.Column("embedding_dim", sa.Integer(), server_default="0", nullable=False),
    )
    op.create_check_constraint(
        "ck_chunks_embedding_dim_nonneg",
        "chunks",
        "embedding_dim >= 0",
    )
    op.create_index(
        "ix_chunks_ws_model_dim",
        "chunks",
        ["workspace_id", "embedding_model", "embedding_dim"],
        unique=False,
    )

    op.add_column(
        "workspaces",
        sa.Column("active_embedding_model", sa.Text(), nullable=True),
    )
    op.add_column(
        "workspaces",
        sa.Column("active_embedding_version", sa.Text(), nullable=True),
    )
    op.add_column(
        "workspaces",
        sa.Column("active_embedding_dim", sa.Integer(), nullable=True),
    )
    op.create_check_constraint(
        "ck_workspaces_active_embedding_dim_pos",
        "workspaces",
        "active_embedding_dim IS NULL OR active_embedding_dim > 0",
    )


def downgrade() -> None:
    op.drop_constraint("ck_workspaces_active_embedding_dim_pos", "workspaces", type_="check")
    op.drop_column("workspaces", "active_embedding_dim")
    op.drop_column("workspaces", "active_embedding_version")
    op.drop_column("workspaces", "active_embedding_model")

    op.drop_index("ix_chunks_ws_model_dim", table_name="chunks")
    op.drop_constraint("ck_chunks_embedding_dim_nonneg", "chunks", type_="check")
    op.drop_column("chunks", "embedding_dim")
