"""worker_leases_and_active_job_guard

Revision ID: 0003
Revises: 0002
Create Date: 2026-11-29 15:25:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("ingestion_jobs", sa.Column("locked_by", sa.Text(), nullable=True))
    op.add_column(
        "ingestion_jobs",
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
    )

    # Preflight reconciliation: preserve the highest-priority active job per (document_id, kind)
    # and mark any pre-existing duplicate active jobs failed before enforcing unique index.
    op.execute(
        sa.text(
            """
            WITH ranked AS (
                SELECT id,
                       ROW_NUMBER() OVER (
                           PARTITION BY document_id, kind
                           ORDER BY (state = 'running') DESC, created_at DESC, id DESC
                       ) AS rn
                FROM ingestion_jobs
                WHERE state IN ('queued', 'running')
            )
            UPDATE ingestion_jobs
            SET    state = 'failed',
                   finished_at = now(),
                   locked_at = NULL,
                   error_code = 'DUPLICATE_JOB_RECONCILED',
                   error_detail = 'Superseded during migration 0003 preflight'
            WHERE  id IN (SELECT id FROM ranked WHERE rn > 1)
            """
        )
    )

    op.create_index(
        "ix_jobs_running_lease",
        "ingestion_jobs",
        ["state", "lease_expires_at"],
        unique=False,
        postgresql_where=sa.text("state = 'running'"),
    )
    op.create_index(
        "uq_jobs_active_doc_kind",
        "ingestion_jobs",
        ["document_id", "kind"],
        unique=True,
        postgresql_where=sa.text("state IN ('queued', 'running')"),
    )


def downgrade() -> None:
    op.drop_index("uq_jobs_active_doc_kind", table_name="ingestion_jobs")
    op.drop_index("ix_jobs_running_lease", table_name="ingestion_jobs")
    op.drop_column("ingestion_jobs", "lease_expires_at")
    op.drop_column("ingestion_jobs", "locked_by")
