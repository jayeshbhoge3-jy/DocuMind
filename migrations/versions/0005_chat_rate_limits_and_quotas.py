"""chat_rate_limits_and_quotas

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-02 14:30:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TRIGGER_FUNCTION_SQL = """
CREATE OR REPLACE FUNCTION enforce_token_reservation_transition()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
BEGIN
    IF NEW.reservation_id IS DISTINCT FROM OLD.reservation_id
       OR NEW.user_id IS DISTINCT FROM OLD.user_id
       OR NEW.usage_date IS DISTINCT FROM OLD.usage_date
       OR NEW.idempotency_key IS DISTINCT FROM OLD.idempotency_key
       OR NEW.created_at IS DISTINCT FROM OLD.created_at THEN
        RAISE EXCEPTION 'Immutable identity keys on token_reservations cannot change (%)'
            , OLD.reservation_id;
    END IF;

    IF OLD.status = 'reserved' THEN
        IF NEW.status NOT IN ('reserved', 'dispatched', 'released') THEN
            RAISE EXCEPTION 'Invalid token_reservation transition: reserved -> %', NEW.status;
        END IF;
        IF NEW.status = 'dispatched' AND NEW.reserved_tokens > OLD.reserved_tokens THEN
            RAISE EXCEPTION 'Pre-dispatch tightening cannot exceed original reservation (% > %)',
                NEW.reserved_tokens, OLD.reserved_tokens;
        END IF;
        IF NEW.status = 'released' AND NEW.reserved_tokens <> OLD.reserved_tokens THEN
            RAISE EXCEPTION 'Released reservation must preserve reserved_tokens (% <> %)',
                NEW.reserved_tokens, OLD.reserved_tokens;
        END IF;
        RETURN NEW;
    END IF;

    IF OLD.status = 'dispatched' THEN
        IF NEW.status NOT IN ('dispatched', 'settled') THEN
            RAISE EXCEPTION 'Invalid token_reservation transition: dispatched -> %', NEW.status;
        END IF;
        IF NEW.reserved_tokens <> OLD.reserved_tokens
           OR NEW.dispatched_at IS DISTINCT FROM OLD.dispatched_at THEN
            RAISE EXCEPTION 'reserved_tokens and dispatched_at are immutable after dispatch';
        END IF;
        RETURN NEW;
    END IF;

    IF OLD.status = 'settled' THEN
        IF NEW.status <> 'settled' THEN
            RAISE EXCEPTION 'Terminal settled reservation cannot transition to %', NEW.status;
        END IF;
        IF NEW.reserved_tokens <> OLD.reserved_tokens
           OR NEW.dispatched_at IS DISTINCT FROM OLD.dispatched_at
           OR NEW.expires_at IS DISTINCT FROM OLD.expires_at
           OR NEW.resolved_at IS DISTINCT FROM OLD.resolved_at THEN
            RAISE EXCEPTION 'Settled reservation reserve/timestamps are immutable';
        END IF;
        IF NEW.actual_tokens IS NULL
           OR OLD.actual_tokens IS NULL
           OR NEW.actual_tokens < OLD.actual_tokens THEN
            RAISE EXCEPTION 'Settled actual_tokens must be monotonically non-decreasing (% < %)',
                NEW.actual_tokens, OLD.actual_tokens;
        END IF;
        RETURN NEW;
    END IF;

    IF OLD.status = 'released' THEN
        IF NEW.status <> 'released'
           OR NEW.reserved_tokens <> OLD.reserved_tokens
           OR NEW.actual_tokens IS DISTINCT FROM OLD.actual_tokens
           OR NEW.dispatched_at IS DISTINCT FROM OLD.dispatched_at
           OR NEW.expires_at IS DISTINCT FROM OLD.expires_at
           OR NEW.resolved_at IS DISTINCT FROM OLD.resolved_at
           OR NEW.resolution_reason IS DISTINCT FROM OLD.resolution_reason THEN
            RAISE EXCEPTION 'Terminal released reservation is completely immutable';
        END IF;
        RETURN NEW;
    END IF;

    RAISE EXCEPTION 'Unknown token_reservation status: %', OLD.status;
END;
$$;
"""

_CREATE_TRIGGER_SQL = """
CREATE TRIGGER trg_token_reservations_enforce_transition
BEFORE UPDATE ON token_reservations
FOR EACH ROW
EXECUTE FUNCTION enforce_token_reservation_transition();
"""


def upgrade() -> None:
    op.create_table(
        "chat_rate_limits",
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("window_start", sa.DateTime(timezone=True), nullable=False),
        sa.Column("request_count", sa.Integer(), server_default="0", nullable=False),
        sa.CheckConstraint("request_count >= 0", name="ck_chat_rate_limits_count_nonneg"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("user_id", "window_start"),
    )
    op.create_index(
        "ix_chat_rate_limits_window", "chat_rate_limits", ["window_start"], unique=False
    )

    op.create_table(
        "daily_token_usage",
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("usage_date", sa.Date(), nullable=False),
        sa.Column("used_tokens", sa.BigInteger(), server_default="0", nullable=False),
        sa.Column("reserved_tokens", sa.BigInteger(), server_default="0", nullable=False),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("used_tokens >= 0", name="ck_daily_token_usage_used_nonneg"),
        sa.CheckConstraint("reserved_tokens >= 0", name="ck_daily_token_usage_reserved_nonneg"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("user_id", "usage_date"),
    )

    op.create_table(
        "token_reservations",
        sa.Column(
            "reservation_id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("usage_date", sa.Date(), nullable=False),
        sa.Column("idempotency_key", sa.Text(), nullable=False),
        sa.Column("reserved_tokens", sa.Integer(), nullable=False),
        sa.Column("actual_tokens", sa.Integer(), nullable=True),
        sa.Column("status", sa.Text(), server_default="reserved", nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("dispatched_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("resolved_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("resolution_reason", sa.Text(), nullable=True),
        sa.CheckConstraint(
            "length(trim(idempotency_key)) > 0",
            name="ck_token_reservations_idempotency_key_nonempty",
        ),
        sa.CheckConstraint("reserved_tokens > 0", name="ck_token_reservations_reserved_pos"),
        sa.CheckConstraint(
            "actual_tokens IS NULL OR actual_tokens >= 0",
            name="ck_token_reservations_actual_nonneg",
        ),
        sa.CheckConstraint(
            "status IN ('reserved', 'dispatched', 'settled', 'released')",
            name="ck_token_reservations_status",
        ),
        sa.CheckConstraint(
            "(status != 'dispatched' OR (dispatched_at IS NOT NULL "
            "AND resolved_at IS NULL AND actual_tokens IS NULL)) "
            "AND (status != 'reserved' OR (dispatched_at IS NULL "
            "AND resolved_at IS NULL AND actual_tokens IS NULL))",
            name="ck_token_reservations_dispatched_ts",
        ),
        sa.CheckConstraint(
            "status != 'released' OR (dispatched_at IS NULL AND actual_tokens = 0)",
            name="ck_token_reservations_no_release_after_dispatch",
        ),
        sa.CheckConstraint(
            "(status NOT IN ('settled', 'released') OR resolved_at IS NOT NULL) "
            "AND (status != 'settled' OR (dispatched_at IS NOT NULL "
            "AND actual_tokens IS NOT NULL AND actual_tokens >= 0))",
            name="ck_token_reservations_terminal_resolved",
        ),
        sa.ForeignKeyConstraint(
            ["user_id", "usage_date"],
            ["daily_token_usage.user_id", "daily_token_usage.usage_date"],
            name="fk_token_reservations_daily_usage",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("reservation_id"),
        sa.UniqueConstraint(
            "user_id",
            "usage_date",
            "idempotency_key",
            name="uq_token_reservations_user_date_idempotency",
        ),
    )
    op.create_index(
        "ix_token_reservations_active_user_date",
        "token_reservations",
        ["user_id", "usage_date", "expires_at"],
        unique=False,
        postgresql_where=sa.text("status IN ('reserved', 'dispatched')"),
    )
    op.create_index(
        "ix_token_reservations_active_expiry",
        "token_reservations",
        ["expires_at"],
        unique=False,
        postgresql_where=sa.text("status IN ('reserved', 'dispatched')"),
    )

    op.execute(sa.text(_TRIGGER_FUNCTION_SQL))
    op.execute(sa.text(_CREATE_TRIGGER_SQL))

    op.create_table(
        "http_idempotency_keys",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("workspace_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("operation", sa.Text(), nullable=False),
        sa.Column("usage_date", sa.Date(), nullable=False),
        sa.Column("idempotency_key", sa.Text(), nullable=False),
        sa.Column("request_fingerprint", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column(
            "lease_token",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("lease_generation", sa.Integer(), server_default="1", nullable=False),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "dispatch_started",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
        sa.Column("reservation_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("response_status", sa.Integer(), nullable=True),
        sa.Column("response_body", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("operation IN ('chat')", name="ck_http_idempotency_op"),
        sa.CheckConstraint(
            "status IN ('in_progress', 'completed', 'failed', 'abandoned')",
            name="ck_http_idempotency_status",
        ),
        sa.CheckConstraint("lease_generation >= 1", name="ck_http_idempotency_gen_pos"),
        sa.CheckConstraint(
            "length(trim(idempotency_key)) > 0 AND length(idempotency_key) <= 128",
            name="ck_http_idempotency_key_len",
        ),
        sa.CheckConstraint(
            "status != 'completed' OR (response_status = 200 AND response_body IS NOT NULL)",
            name="ck_http_idempotency_completed_payload",
        ),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["workspace_id"], ["workspaces.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["reservation_id"],
            ["token_reservations.reservation_id"],
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "user_id",
            "workspace_id",
            "operation",
            "usage_date",
            "idempotency_key",
            name="uq_http_idempotency_scope",
        ),
    )
    op.create_index(
        "ix_http_idempotency_lease_active",
        "http_idempotency_keys",
        ["lease_expires_at"],
        unique=False,
        postgresql_where=sa.text("status = 'in_progress'"),
    )
    op.create_index(
        "ix_http_idempotency_retention",
        "http_idempotency_keys",
        ["expires_at"],
        unique=False,
        postgresql_where=sa.text("status IN ('completed', 'failed', 'abandoned')"),
    )

    # 4-step deterministic backfill for existing messages
    op.add_column("messages", sa.Column("seq", sa.Integer(), nullable=True))
    op.add_column("messages", sa.Column("prompt_tokens", sa.Integer(), nullable=True))
    op.add_column("messages", sa.Column("completion_tokens", sa.Integer(), nullable=True))

    op.execute(
        sa.text(
            """
            WITH ordered AS (
                SELECT id,
                       ROW_NUMBER() OVER (
                           PARTITION BY conversation_id
                           ORDER BY created_at ASC, id ASC
                       ) AS computed_seq
                FROM messages
            )
            UPDATE messages
            SET seq = ordered.computed_seq
            FROM ordered
            WHERE messages.id = ordered.id
              AND messages.seq IS NULL
            """
        )
    )

    op.alter_column("messages", "seq", existing_type=sa.Integer(), nullable=False)
    op.create_check_constraint("ck_messages_seq_pos", "messages", "seq >= 1")
    op.create_check_constraint(
        "ck_messages_prompt_tokens_nonneg",
        "messages",
        "prompt_tokens IS NULL OR prompt_tokens >= 0",
    )
    op.create_check_constraint(
        "ck_messages_completion_tokens_nonneg",
        "messages",
        "completion_tokens IS NULL OR completion_tokens >= 0",
    )
    op.create_unique_constraint("uq_messages_conv_seq", "messages", ["conversation_id", "seq"])


def downgrade() -> None:
    op.drop_constraint("uq_messages_conv_seq", "messages", type_="unique")
    op.drop_constraint("ck_messages_completion_tokens_nonneg", "messages", type_="check")
    op.drop_constraint("ck_messages_prompt_tokens_nonneg", "messages", type_="check")
    op.drop_constraint("ck_messages_seq_pos", "messages", type_="check")
    op.drop_column("messages", "completion_tokens")
    op.drop_column("messages", "prompt_tokens")
    op.drop_column("messages", "seq")

    op.drop_index("ix_http_idempotency_retention", table_name="http_idempotency_keys")
    op.drop_index("ix_http_idempotency_lease_active", table_name="http_idempotency_keys")
    op.drop_table("http_idempotency_keys")

    op.execute(
        sa.text(
            "DROP TRIGGER IF EXISTS trg_token_reservations_enforce_transition ON token_reservations"
        )
    )
    op.execute(sa.text("DROP FUNCTION IF EXISTS enforce_token_reservation_transition()"))

    op.drop_index("ix_token_reservations_active_expiry", table_name="token_reservations")
    op.drop_index("ix_token_reservations_active_user_date", table_name="token_reservations")
    op.drop_table("token_reservations")

    op.drop_table("daily_token_usage")

    op.drop_index("ix_chat_rate_limits_window", table_name="chat_rate_limits")
    op.drop_table("chat_rate_limits")
