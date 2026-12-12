"""SQLAlchemy 2.0 ORM models for DocuMind (PostgreSQL source of truth, PRD §4)."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any
from uuid import UUID

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column

from documind.storage.database import Base


class UserModel(Base):
    """Registered user account."""

    __tablename__ = "users"
    __table_args__ = (
        CheckConstraint("status IN ('active', 'disabled')", name="ck_users_status"),
        Index("uq_users_email_lower", func.lower(text("email")), unique=True),
    )

    id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    email: Mapped[str] = mapped_column(Text, nullable=False)
    password_hash: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default="active")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class WorkspaceModel(Base):
    """Tenant workspace scoping documents, indexes, and conversations."""

    __tablename__ = "workspaces"
    __table_args__ = (
        CheckConstraint("length(trim(name)) > 0", name="ck_workspaces_name_nonempty"),
        CheckConstraint(
            "active_embedding_dim IS NULL OR active_embedding_dim > 0",
            name="ck_workspaces_active_embedding_dim_pos",
        ),
        Index("ix_workspaces_owner", "owner_id"),
    )

    id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    owner_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )
    name: Mapped[str] = mapped_column(Text, nullable=False)
    index_version: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    active_embedding_model: Mapped[str | None] = mapped_column(Text, nullable=True)
    active_embedding_version: Mapped[str | None] = mapped_column(Text, nullable=True)
    active_embedding_dim: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class MembershipModel(Base):
    """Workspace membership linking users to workspaces with roles."""

    __tablename__ = "memberships"
    __table_args__ = (
        CheckConstraint("role IN ('owner', 'member')", name="ck_memberships_role"),
        Index("ix_memberships_user", "user_id"),
    )

    workspace_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("workspaces.id", ondelete="CASCADE"),
        primary_key=True,
    )
    user_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        primary_key=True,
    )
    role: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class DocumentModel(Base):
    """Uploaded file or ingested URL scoped to a workspace."""

    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint("kind IN ('pdf', 'docx', 'url')", name="ck_documents_kind"),
        CheckConstraint(
            "status IN ('queued', 'processing', 'indexed', 'failed', 'deleting', 'deleted')",
            name="ck_documents_status",
        ),
        UniqueConstraint("id", "workspace_id", name="uq_documents_id_workspace"),
        Index(
            "documents_dedupe",
            "workspace_id",
            "sha256",
            unique=True,
            postgresql_where=text("deleted_at IS NULL"),
        ),
        Index("ix_documents_ws_status", "workspace_id", "status"),
    )

    id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    workspace_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False
    )
    uploader_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )
    kind: Mapped[str] = mapped_column(Text, nullable=False)
    filename: Mapped[str | None] = mapped_column(Text, nullable=True)
    source_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    size_bytes: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    sha256: Mapped[str] = mapped_column(Text, nullable=False)
    storage_key: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default="queued")
    error_code: Mapped[str | None] = mapped_column(Text, nullable=True)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class ChunkModel(Base):
    """Deterministic text chunk with composite FK enforcing workspace consistency."""

    __tablename__ = "chunks"
    __table_args__ = (
        ForeignKeyConstraint(
            ["document_id", "workspace_id"],
            ["documents.id", "documents.workspace_id"],
            ondelete="CASCADE",
            name="fk_chunks_document_workspace",
        ),
        UniqueConstraint("document_id", "chunk_index", "chunker_version", name="uq_chunks_doc_ver"),
        CheckConstraint("embedding_dim >= 0", name="ck_chunks_embedding_dim_nonneg"),
        Index("chunks_ws", "workspace_id"),
        Index("ix_chunks_ws_model_dim", "workspace_id", "embedding_model", "embedding_dim"),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    document_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), nullable=False)
    workspace_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    page: Mapped[int | None] = mapped_column(Integer, nullable=True)
    heading: Mapped[str | None] = mapped_column(Text, nullable=True)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    content_hash: Mapped[str] = mapped_column(Text, nullable=False)
    chunker_version: Mapped[str] = mapped_column(Text, nullable=False)
    embedding_model: Mapped[str] = mapped_column(Text, nullable=False)
    embedding_dim: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")


class IngestionJobModel(Base):
    """PostgreSQL-backed background job queue entry."""

    __tablename__ = "ingestion_jobs"
    __table_args__ = (
        CheckConstraint("kind IN ('ingest', 'delete', 'reindex')", name="ck_jobs_kind"),
        CheckConstraint(
            "state IN ('queued', 'running', 'succeeded', 'failed', 'dead')",
            name="ck_jobs_state",
        ),
        Index("jobs_ready", "state", "run_after"),
        Index("ix_jobs_document", "document_id"),
        Index(
            "ix_jobs_running_lease",
            "state",
            "lease_expires_at",
            postgresql_where=text("state = 'running'"),
        ),
        Index(
            "uq_jobs_active_doc_kind",
            "document_id",
            "kind",
            unique=True,
            postgresql_where=text("state IN ('queued', 'running')"),
        ),
    )

    id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    document_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    kind: Mapped[str] = mapped_column(Text, nullable=False, server_default="ingest")
    state: Mapped[str] = mapped_column(Text, nullable=False, server_default="queued")
    stage: Mapped[str | None] = mapped_column(Text, nullable=True)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    max_attempts: Mapped[int] = mapped_column(Integer, nullable=False, server_default="3")
    run_after: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    locked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    locked_by: Mapped[str | None] = mapped_column(Text, nullable=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    error_code: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_detail: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class ConversationModel(Base):
    """Workspace- and user-scoped conversation thread."""

    __tablename__ = "conversations"
    __table_args__ = (Index("ix_conversations_ws_user", "workspace_id", "user_id"),)

    id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    workspace_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False
    )
    user_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    title: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class MessageModel(Base):
    """Individual user question or assistant answer within a conversation."""

    __tablename__ = "messages"
    __table_args__ = (
        CheckConstraint("role IN ('user', 'assistant')", name="ck_messages_role"),
        CheckConstraint("seq >= 1", name="ck_messages_seq_pos"),
        CheckConstraint(
            "prompt_tokens IS NULL OR prompt_tokens >= 0",
            name="ck_messages_prompt_tokens_nonneg",
        ),
        CheckConstraint(
            "completion_tokens IS NULL OR completion_tokens >= 0",
            name="ck_messages_completion_tokens_nonneg",
        ),
        UniqueConstraint("conversation_id", "seq", name="uq_messages_conv_seq"),
        Index("ix_messages_conv_created", "conversation_id", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    conversation_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False
    )
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    role: Mapped[str] = mapped_column(Text, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    citations: Mapped[dict[str, Any] | list[dict[str, Any]] | None] = mapped_column(
        JSONB, nullable=True
    )
    prompt_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    completion_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    trace_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    prompt_version: Mapped[str | None] = mapped_column(Text, nullable=True)
    pipeline_version: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class FeedbackModel(Base):
    """User rating bound to an assistant message."""

    __tablename__ = "feedback"
    __table_args__ = (
        CheckConstraint("rating IN ('up', 'down')", name="ck_feedback_rating"),
        UniqueConstraint("message_id", "user_id", name="uq_feedback_message_user"),
    )

    id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    message_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("messages.id", ondelete="CASCADE"), nullable=False
    )
    user_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    rating: Mapped[str] = mapped_column(Text, nullable=False)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class ChatRateLimitModel(Base):
    """Per-user per-UTC-minute PostgreSQL chat request counter."""

    __tablename__ = "chat_rate_limits"
    __table_args__ = (
        CheckConstraint("request_count >= 0", name="ck_chat_rate_limits_count_nonneg"),
        Index("ix_chat_rate_limits_window", "window_start"),
    )

    user_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        primary_key=True,
    )
    window_start: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        primary_key=True,
    )
    request_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")


class DailyTokenUsageModel(Base):
    """Per-user UTC daily token ledger tracking settled usage and active holds."""

    __tablename__ = "daily_token_usage"
    __table_args__ = (
        CheckConstraint("used_tokens >= 0", name="ck_daily_token_usage_used_nonneg"),
        CheckConstraint("reserved_tokens >= 0", name="ck_daily_token_usage_reserved_nonneg"),
    )

    user_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        primary_key=True,
    )
    usage_date: Mapped[date] = mapped_column(Date, primary_key=True)
    used_tokens: Mapped[int] = mapped_column(BigInteger, nullable=False, server_default="0")
    reserved_tokens: Mapped[int] = mapped_column(BigInteger, nullable=False, server_default="0")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class TokenReservationModel(Base):
    """Four-state admission reservation ledger enforced by DB CHECKs and trigger FSM."""

    __tablename__ = "token_reservations"
    __table_args__ = (
        ForeignKeyConstraint(
            ["user_id", "usage_date"],
            ["daily_token_usage.user_id", "daily_token_usage.usage_date"],
            ondelete="CASCADE",
            name="fk_token_reservations_daily_usage",
        ),
        UniqueConstraint(
            "user_id",
            "usage_date",
            "idempotency_key",
            name="uq_token_reservations_user_date_idempotency",
        ),
        CheckConstraint(
            "length(trim(idempotency_key)) > 0",
            name="ck_token_reservations_idempotency_key_nonempty",
        ),
        CheckConstraint("reserved_tokens > 0", name="ck_token_reservations_reserved_pos"),
        CheckConstraint(
            "actual_tokens IS NULL OR actual_tokens >= 0",
            name="ck_token_reservations_actual_nonneg",
        ),
        CheckConstraint(
            "status IN ('reserved', 'dispatched', 'settled', 'released')",
            name="ck_token_reservations_status",
        ),
        CheckConstraint(
            "(status != 'dispatched' OR (dispatched_at IS NOT NULL "
            "AND resolved_at IS NULL AND actual_tokens IS NULL)) "
            "AND (status != 'reserved' OR (dispatched_at IS NULL "
            "AND resolved_at IS NULL AND actual_tokens IS NULL))",
            name="ck_token_reservations_dispatched_ts",
        ),
        CheckConstraint(
            "status != 'released' OR (dispatched_at IS NULL AND actual_tokens = 0)",
            name="ck_token_reservations_no_release_after_dispatch",
        ),
        CheckConstraint(
            "(status NOT IN ('settled', 'released') OR resolved_at IS NOT NULL) "
            "AND (status != 'settled' OR (dispatched_at IS NOT NULL "
            "AND actual_tokens IS NOT NULL AND actual_tokens >= 0))",
            name="ck_token_reservations_terminal_resolved",
        ),
        Index(
            "ix_token_reservations_active_user_date",
            "user_id",
            "usage_date",
            "expires_at",
            postgresql_where=text("status IN ('reserved', 'dispatched')"),
        ),
        Index(
            "ix_token_reservations_active_expiry",
            "expires_at",
            postgresql_where=text("status IN ('reserved', 'dispatched')"),
        ),
    )

    reservation_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    user_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), nullable=False)
    usage_date: Mapped[date] = mapped_column(Date, nullable=False)
    idempotency_key: Mapped[str] = mapped_column(Text, nullable=False)
    reserved_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    actual_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default="reserved")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    dispatched_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    resolution_reason: Mapped[str | None] = mapped_column(Text, nullable=True)


class HttpIdempotencyKeyModel(Base):
    """Leased PostgreSQL HTTP-level idempotency claim and crash-recovery ledger."""

    __tablename__ = "http_idempotency_keys"
    __table_args__ = (
        UniqueConstraint(
            "user_id",
            "workspace_id",
            "operation",
            "usage_date",
            "idempotency_key",
            name="uq_http_idempotency_scope",
        ),
        CheckConstraint("operation IN ('chat')", name="ck_http_idempotency_op"),
        CheckConstraint(
            "status IN ('in_progress', 'completed', 'failed', 'abandoned')",
            name="ck_http_idempotency_status",
        ),
        CheckConstraint("lease_generation >= 1", name="ck_http_idempotency_gen_pos"),
        CheckConstraint(
            "length(trim(idempotency_key)) > 0 AND length(idempotency_key) <= 128",
            name="ck_http_idempotency_key_len",
        ),
        CheckConstraint(
            "status != 'completed' OR (response_status = 200 AND response_body IS NOT NULL)",
            name="ck_http_idempotency_completed_payload",
        ),
        Index(
            "ix_http_idempotency_lease_active",
            "lease_expires_at",
            postgresql_where=text("status = 'in_progress'"),
        ),
        Index(
            "ix_http_idempotency_retention",
            "expires_at",
            postgresql_where=text("status IN ('completed', 'failed', 'abandoned')"),
        ),
    )

    id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    user_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    workspace_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False
    )
    operation: Mapped[str] = mapped_column(Text, nullable=False)
    usage_date: Mapped[date] = mapped_column(Date, nullable=False)
    idempotency_key: Mapped[str] = mapped_column(Text, nullable=False)
    request_fingerprint: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    lease_token: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), nullable=False, server_default=text("gen_random_uuid()")
    )
    lease_generation: Mapped[int] = mapped_column(Integer, nullable=False, server_default="1")
    lease_expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    dispatch_started: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false")
    )
    reservation_id: Mapped[UUID | None] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("token_reservations.reservation_id", ondelete="SET NULL"),
        nullable=True,
    )
    response_status: Mapped[int | None] = mapped_column(Integer, nullable=True)
    response_body: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
