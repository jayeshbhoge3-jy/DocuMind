"""Pure domain models (DTOs) with zero framework or ORM imports."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Literal
from uuid import UUID

UserStatus = Literal["active", "disabled"]
MembershipRole = Literal["owner", "member"]
DocumentKind = Literal["pdf", "docx", "url"]
DocumentStatus = Literal["queued", "processing", "indexed", "failed", "deleting", "deleted"]
RerankerState = Literal["loading", "ready", "failed"]
ReservationStatus = Literal["reserved", "dispatched", "settled", "released"]
HttpIdempotencyStatus = Literal["in_progress", "completed", "failed", "abandoned"]
FeedbackRating = Literal["up", "down"]


@dataclass(frozen=True)
class UserDTO:
    """Public user representation (never includes password hash)."""

    id: UUID
    email: str
    status: str
    created_at: datetime


@dataclass(frozen=True)
class UserAuthDTO:
    """Internal authentication user record (never exposed by API schemas)."""

    id: UUID
    email: str
    password_hash: str
    status: str
    created_at: datetime


@dataclass(frozen=True)
class WorkspaceDTO:
    """Workspace representation scoped to an authorized member."""

    id: UUID
    owner_id: UUID
    name: str
    index_version: int
    created_at: datetime
    role: str
    active_embedding_model: str | None = None
    active_embedding_version: str | None = None
    active_embedding_dim: int | None = None


@dataclass(frozen=True)
class DocumentDTO:
    """Document metadata and ingestion status."""

    id: UUID
    workspace_id: UUID
    uploader_id: UUID
    kind: str
    filename: str | None
    source_url: str | None
    size_bytes: int | None
    sha256: str
    storage_key: str
    status: str
    error_code: str | None
    deleted_at: datetime | None
    created_at: datetime
    latest_stage: str | None = None
    latest_error_detail: str | None = None


@dataclass(frozen=True)
class IngestionJobDTO:
    """PostgreSQL background job queue record."""

    id: UUID
    document_id: UUID
    kind: str
    state: str
    stage: str | None
    attempts: int
    max_attempts: int
    run_after: datetime
    locked_at: datetime | None
    locked_by: str | None
    lease_expires_at: datetime | None
    error_code: str | None
    error_detail: str | None
    created_at: datetime
    finished_at: datetime | None


@dataclass(frozen=True)
class ExtractedSection:
    """A normalized page or section extracted from a document."""

    text: str
    page: int | None = None
    heading: str | None = None
    top_level_section: str | None = None


@dataclass(frozen=True)
class ChunkDraft:
    """Deterministic chunk ready for PostgreSQL persistence."""

    id: UUID
    document_id: UUID
    workspace_id: UUID
    chunk_index: int
    content: str
    page: int | None
    heading: str | None
    token_count: int
    content_hash: str
    chunker_version: str
    embedding_model: str = "pending"
    embedding_dim: int = 0


@dataclass(frozen=True)
class ReconciliationReportDTO:
    """Summary of PostgreSQL vs ChromaDB workspace reconciliation."""

    workspace_id: UUID
    collection_name: str
    pg_chunk_count: int
    chroma_vector_count: int
    orphans_deleted: int
    missing_documents_requeued: int
    retired_collections_deleted: int = 0


@dataclass(frozen=True)
class FusedHitDTO:
    """Candidate chunk produced by Reciprocal Rank Fusion with source diagnostics."""

    chunk_id: UUID
    rrf_score: float
    dense_rank: int | None = None
    dense_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None


@dataclass(frozen=True)
class VerifiedChunkDTO:
    """Authoritative PostgreSQL chunk with joined document provenance."""

    id: UUID
    document_id: UUID
    workspace_id: UUID
    chunk_index: int
    content: str
    page: int | None
    heading: str | None
    filename: str | None
    source_url: str | None
    token_count: int
    chunker_version: str


@dataclass(frozen=True)
class HybridSearchHitDTO:
    """Verified retrieval hit combining PostgreSQL provenance and RRF attribution."""

    chunk: VerifiedChunkDTO
    rrf_score: float
    dense_rank: int | None = None
    dense_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None


@dataclass(frozen=True)
class HybridSearchResultDTO:
    """Complete hybrid retrieval response with branch timing and degradation diagnostics."""

    hits: list[HybridSearchHitDTO]
    degraded_branches: list[str]
    dense_candidates: int
    bm25_candidates: int
    fused_candidates: int
    latency_ms: float
    index_version: int | None = None
    dense_ms: float = 0.0
    bm25_ms: float = 0.0
    pg_verify_ms: float = 0.0
    bm25_cache_hit: bool | None = None
    bm25_rebuild_ms: float | None = None


@dataclass(frozen=True)
class RerankedHitDTO:
    """Verified retrieval hit with optional cross-encoder raw score and display normalization."""

    chunk: VerifiedChunkDTO
    rrf_score: float
    dense_rank: int | None = None
    dense_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    rerank_score: float | None = None
    rerank_score_normalized: float | None = None
    rerank_rank: int | None = None
    passed_min_score: bool | None = None


@dataclass(frozen=True)
class ContextPassageDTO:
    """Citation-numbered verified passage prepared for Phase 6 context assembly."""

    citation_index: int
    chunk_id: UUID
    document_id: UUID
    workspace_id: UUID
    filename: str | None
    source_url: str | None
    page: int | None
    heading: str | None
    content: str
    token_count: int
    score: float


@dataclass(frozen=True)
class RerankedSearchResultDTO:
    """Complete retrieval and optional reranking output with evidence gate diagnostics."""

    hits: list[RerankedHitDTO]
    context_passages: list[ContextPassageDTO]
    degraded_branches: list[str]
    dense_candidates: int
    bm25_candidates: int
    fused_candidates: int
    rerank_candidates: int
    reranked: bool
    reranker_model: str
    reranker_state: RerankerState
    has_relevant_evidence: bool
    latency_ms: float
    rerank_latency_ms: float
    index_version: int | None = None
    dense_ms: float = 0.0
    bm25_ms: float = 0.0
    pg_verify_ms: float = 0.0
    bm25_cache_hit: bool | None = None
    bm25_rebuild_ms: float | None = None
    top_rerank_score: float | None = None
    rerank_min_score: float | None = None


@dataclass(frozen=True)
class LLMUsageDTO:
    """Provider-reported or fallback token usage counts for a completion call."""

    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None


@dataclass(frozen=True)
class LLMCompletionDTO:
    """Structured completion output paired with optional provider token usage."""

    content: str
    usage: LLMUsageDTO
    model: str
    finish_reason: str | None = None


@dataclass(frozen=True)
class LLMStreamChunkDTO:
    """Single streaming completion delta paired with optional provider usage."""

    delta: str = ""
    usage: LLMUsageDTO | None = None
    finish_reason: str | None = None
    model: str = ""


ChatStreamStage = Literal["rewriting", "retrieving", "reranking", "generating"]
ChatStreamEventType = Literal["meta", "status", "token", "citations", "error", "done"]


@dataclass(frozen=True)
class ChatStreamEventDTO:
    """Single structured Server-Sent Event frame produced by streaming RAG chat."""

    event: ChatStreamEventType
    data: dict[str, Any]


@dataclass(frozen=True)
class CitationDTO:
    """Grounded citation linking a response index [n] to a verified chunk."""

    citation_index: int
    chunk_id: UUID
    document_id: UUID
    filename: str | None = None
    source_url: str | None = None
    page: int | None = None
    heading: str | None = None


@dataclass(frozen=True)
class FeedbackDTO:
    """Public user feedback record attached to an assistant message (omits trace_id)."""

    id: UUID
    message_id: UUID
    rating: FeedbackRating
    reason: str | None
    created_at: datetime


@dataclass(frozen=True)
class FeedbackSubmissionDTO:
    """Internal repository upsert output pairing public feedback with trace correlation."""

    feedback: FeedbackDTO
    conversation_id: UUID
    trace_id: str | None = None


@dataclass(frozen=True)
class DeletedFeedbackDTO:
    """Internal repository deletion metadata used for downstream withdrawal correlation."""

    id: UUID
    message_id: UUID
    conversation_id: UUID
    created_at: datetime
    trace_id: str | None = None


@dataclass(frozen=True)
class ConversationMessageDTO:
    """Persisted ordered conversation turn message."""

    id: UUID
    conversation_id: UUID
    seq: int
    role: Literal["user", "assistant"]
    content: str
    citations: list[CitationDTO]
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    trace_id: str | None = None
    prompt_version: str | None = None
    pipeline_version: str | None = None
    created_at: datetime | None = None
    feedback: FeedbackDTO | None = None


@dataclass(frozen=True)
class ConversationSummaryDTO:
    """Workspace- and user-scoped conversation summary metadata."""

    id: UUID
    workspace_id: UUID
    user_id: UUID
    title: str | None
    message_count: int
    snapshot_max_seq: int
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class TokenReservationDTO:
    """PostgreSQL-backed quota reservation ledger record."""

    reservation_id: UUID
    user_id: UUID
    usage_date: date
    idempotency_key: str
    reserved_tokens: int
    actual_tokens: int | None
    status: ReservationStatus
    created_at: datetime
    dispatched_at: datetime | None
    expires_at: datetime
    resolved_at: datetime | None
    resolution_reason: str | None
    idempotent_replay: bool = False


@dataclass(frozen=True)
class HttpIdempotencyClaimDTO:
    """Leased PostgreSQL HTTP-level idempotency claim record."""

    id: UUID
    user_id: UUID
    workspace_id: UUID
    operation: str
    usage_date: date
    idempotency_key: str
    request_fingerprint: str
    status: HttpIdempotencyStatus
    lease_token: UUID
    lease_generation: int
    lease_expires_at: datetime
    dispatch_started: bool
    reservation_id: UUID | None
    response_status: int | None
    response_body: dict[str, Any] | None
    created_at: datetime
    expires_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class ChatResultDTO:
    """Complete grounded RAG generation result returned by ChatService."""

    conversation_id: UUID
    message_id: UUID
    answer: str
    insufficient_evidence: bool
    citations: list[CitationDTO]
    warnings: list[str]
    degraded_branches: list[str]
    snapshot_max_seq: int
    prompt_version: str
    pipeline_version: str
    latency_ms: float
    trace_id: str | None = None
