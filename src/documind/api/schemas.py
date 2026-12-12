"""Pydantic API request and response schemas."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

from documind.domain.models import FeedbackRating


class RegisterRequest(BaseModel):
    """User registration payload."""

    email: EmailStr
    password: str = Field(min_length=8, max_length=128)


class LoginRequest(BaseModel):
    """User login payload."""

    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class UserResponse(BaseModel):
    """Public user representation (never exposes password hashes)."""

    id: UUID
    email: str
    status: str
    created_at: datetime


class CreateWorkspaceRequest(BaseModel):
    """Workspace creation payload."""

    name: str = Field(min_length=1, max_length=120)

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: str) -> str:
        trimmed = v.strip()
        if not trimmed:
            msg = "Workspace name cannot be blank"
            raise ValueError(msg)
        return trimmed


class WorkspaceResponse(BaseModel):
    """Workspace metadata scoped to an authorized member."""

    id: UUID
    owner_id: UUID
    name: str
    index_version: int
    role: str
    created_at: datetime


class DocumentResponse(BaseModel):
    """Document metadata and ingestion status."""

    id: UUID
    workspace_id: UUID
    kind: str
    filename: str | None
    size_bytes: int | None
    status: str
    stage: str | None = None
    error_code: str | None = None
    error_detail: str | None = None
    created_at: datetime


class DocumentUploadItemResponse(BaseModel):
    """Accepted document + initial job reference."""

    document_id: UUID
    job_id: UUID
    filename: str
    kind: str
    size_bytes: int
    status: str


class DocumentUploadErrorItem(BaseModel):
    """Per-file rejection detail in a multi-file upload batch."""

    filename: str
    code: str
    message: str


class DocumentUploadBatchResponse(BaseModel):
    """202 Accepted response for single or multi-file document uploads."""

    documents: list[DocumentUploadItemResponse]
    errors: list[DocumentUploadErrorItem] = Field(default_factory=list)


class DocumentListResponse(BaseModel):
    """Paginated workspace document listing."""

    items: list[DocumentResponse]
    total: int
    limit: int
    offset: int


class DocumentDownloadResponse(BaseModel):
    """Short-lived pre-signed attachment download URL."""

    url: str
    expires_in_seconds: int
    filename: str | None


class DocumentDeleteResponse(BaseModel):
    """202 Accepted response for idempotent document deletion."""

    document_id: UUID
    job_id: UUID
    status: str


class WorkspaceReindexResponse(BaseModel):
    """202 Accepted response for workspace embedding/chunker re-indexing."""

    workspace_id: UUID
    queued_documents: int
    job_ids: list[UUID]


class HybridSearchRequest(BaseModel):
    """Workspace hybrid search request payload."""

    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=40)
    rerank: bool = Field(default=False)

    @field_validator("query")
    @classmethod
    def validate_query_non_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            msg = "Query must not be blank."
            raise ValueError(msg)
        return stripped


class HybridSearchHitResponse(BaseModel):
    """Verified retrieval hit with source provenance and RRF/rerank diagnostics."""

    chunk_id: UUID
    document_id: UUID
    workspace_id: UUID
    chunk_index: int
    filename: str | None
    source_url: str | None
    page: int | None
    heading: str | None
    content: str
    token_count: int
    chunker_version: str
    rrf_score: float
    dense_rank: int | None = None
    dense_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    rerank_score: float | None = None
    rerank_score_normalized: float | None = None
    rerank_rank: int | None = None


class ContextPassageResponse(BaseModel):
    """Citation-numbered passage formatted cleanly for downstream Phase 6 RAG."""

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


class HybridSearchResponse(BaseModel):
    """Response envelope for hybrid retrieval and optional Phase 5 cross-encoder reranking."""

    workspace_id: UUID
    hits: list[HybridSearchHitResponse]
    degraded_branches: list[str]
    dense_candidates: int
    bm25_candidates: int
    fused_candidates: int
    latency_ms: float
    reranked: bool = False
    rerank_candidates: int = 0
    reranker_model: str = ""
    reranker_state: str = "ready"
    has_relevant_evidence: bool = True
    rerank_latency_ms: float = 0.0
    context_passages: list[ContextPassageResponse] = Field(default_factory=list)


class ChatRequest(BaseModel):
    """Non-streaming grounded RAG chat request payload."""

    question: str = Field(..., min_length=1, max_length=2000)
    conversation_id: UUID | None = None

    @field_validator("question")
    @classmethod
    def validate_question_bounds(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            msg = "Question must not be blank."
            raise ValueError(msg)
        if len(trimmed) > 2000:
            msg = "Question must be at most 2000 characters."
            raise ValueError(msg)
        if len(trimmed.encode("utf-8")) > 4096:
            msg = "Question must be at most 4096 UTF-8 bytes."
            raise ValueError(msg)
        return trimmed


class CitationResponse(BaseModel):
    """Grounded citation metadata linking an answer reference [n] to a verified chunk."""

    citation_index: int
    chunk_id: UUID
    document_id: UUID
    filename: str | None = None
    source_url: str | None = None
    page: int | None = None
    heading: str | None = None


class ChatResponse(BaseModel):
    """Response envelope for non-streaming RAG chat generation."""

    conversation_id: UUID
    message_id: UUID
    answer: str
    insufficient_evidence: bool
    citations: list[CitationResponse] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    degraded_branches: list[str] = Field(default_factory=list)
    snapshot_max_seq: int
    prompt_version: str
    pipeline_version: str
    latency_ms: float
    trace_id: str | None = None


class ConversationSummaryResponse(BaseModel):
    """Summary metadata for a user's workspace conversation."""

    id: UUID
    workspace_id: UUID
    title: str | None = None
    message_count: int
    snapshot_max_seq: int
    created_at: datetime
    updated_at: datetime


class ConversationListResponse(BaseModel):
    """Paginated list of workspace conversations scoped to the current user."""

    items: list[ConversationSummaryResponse]
    total: int | None = None
    limit: int | None = None
    offset: int | None = None


class FeedbackResponse(BaseModel):
    """Public feedback representation returned by feedback and conversation endpoints."""

    id: UUID
    message_id: UUID
    rating: FeedbackRating
    reason: str | None = None
    created_at: datetime


class MessageResponse(BaseModel):
    """Ordered message item returned when reading a conversation thread."""

    id: UUID
    seq: int
    role: str
    content: str
    citations: list[CitationResponse] = Field(default_factory=list)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    trace_id: str | None = None
    prompt_version: str | None = None
    pipeline_version: str | None = None
    created_at: datetime
    feedback: FeedbackResponse | None = None


class ConversationDetailResponse(BaseModel):
    """Full workspace conversation thread ordered strictly by seq ASC."""

    id: UUID
    workspace_id: UUID
    title: str | None = None
    snapshot_max_seq: int
    messages: list[MessageResponse] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


class StreamMetaEvent(BaseModel):
    """Initial SSE metadata frame emitted prior to pipeline execution."""

    request_id: str
    mode: str = "stream"
    trace_id: str | None = None


class ChatStreamCitationsEvent(BaseModel):
    """Authoritative post-stream citations and optional validation-rewritten answer."""

    citations: list[CitationResponse] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    insufficient_evidence: bool
    final_answer: str | None = None


class ChatStreamErrorEvent(BaseModel):
    """Structured terminal SSE error frame emitted on in-stream failures."""

    code: str
    message: str
    retry_after: int | None = None


class ChatStreamDoneEvent(BaseModel):
    """Final SSE metadata frame emitted after atomic PostgreSQL persistence."""

    conversation_id: UUID
    message_id: UUID
    snapshot_max_seq: int
    prompt_version: str
    pipeline_version: str
    latency_ms: float
    trace_id: str | None = None


class FeedbackRequest(BaseModel):
    """Strict payload for submitting or updating feedback on an assistant message."""

    model_config = ConfigDict(extra="forbid")

    rating: FeedbackRating
    reason: str | None = None

    @field_validator("reason")
    @classmethod
    def validate_reason_bounds(cls, value: str | None) -> str | None:
        if value is None:
            return None
        trimmed = value.strip()
        if not trimmed:
            return None
        if len(trimmed) > 1000:
            msg = "Feedback reason must be at most 1000 characters."
            raise ValueError(msg)
        if len(trimmed.encode("utf-8")) > 4096:
            msg = "Feedback reason must be at most 4096 UTF-8 bytes."
            raise ValueError(msg)
        return trimmed
