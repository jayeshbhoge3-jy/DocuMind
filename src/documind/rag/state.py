"""Typed LangGraph state definition for grounded RAG generation (Phase 6 §2.1, §5)."""

from __future__ import annotations

from typing import TypedDict
from uuid import UUID

from documind.domain.models import (
    CitationDTO,
    ContextPassageDTO,
    ConversationMessageDTO,
)


class RagState(TypedDict, total=False):
    """State passed cleanly across LangGraph RAG nodes."""

    # Request & conversation context
    workspace_id: UUID
    user_id: UUID
    conversation_id: UUID | None
    question: str
    history: list[ConversationMessageDTO]
    snapshot_max_seq: int
    trace_id: str | None
    request_id: str | None
    pipeline_version: str | None
    llm_provider: str | None

    # Tunables & model policy
    context_k: int
    max_history_turns: int
    max_history_bytes: int
    max_question_chars: int
    max_question_bytes: int
    max_context_bytes: int
    max_tokens: int
    strict_citations: bool
    model: str
    timeout_seconds: float

    # Query rewriting (Phase 7 §4, Slice 7.1)
    rewrite_enabled: bool
    rewrite_model: str
    rewrite_timeout_seconds: float
    rewrite_max_tokens: int
    rewrite_key: str
    search_query: str
    rewrite_applied: bool
    rewrite_fallback_reason: str | None

    # Retrieval outputs & diagnostics
    context_passages: list[ContextPassageDTO]
    has_relevant_evidence: bool
    degraded_branches: list[str]
    reranked: bool
    reranker_model: str
    reranker_state: str
    index_version: int | None
    dense_ms: float
    bm25_ms: float
    pg_verify_ms: float
    bm25_cache_hit: bool | None
    bm25_rebuild_ms: float | None
    retrieval_ms: float
    rerank_ms: float
    top_rerank_score: float | None
    rerank_min_score: float | None

    # Rewrite & stage timing telemetry
    rewrite_ms: float
    rewrite_prompt_tokens: int | None
    rewrite_completion_tokens: int | None
    rewrite_total_tokens: int | None
    llm_ms: float
    validate_ms: float

    # Prompt & dispatch telemetry
    messages: list[dict[str, str]]
    tight_reserve_tokens: int

    # Generation & citation validation outputs
    raw_answer: str
    answer: str
    insufficient_evidence: bool
    citations: list[CitationDTO]
    warnings: list[str]
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    fallback_tokens: int | None
    provider_usage_missing: bool
