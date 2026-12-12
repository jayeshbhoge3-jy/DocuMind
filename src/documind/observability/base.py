"""Observability abstractions, strict metadata allowlist, and No-Op fallback (Slice 8.2.1)."""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from datetime import datetime
from typing import Any, Literal, Protocol, runtime_checkable
from uuid import UUID

ObservationLevel = Literal["DEBUG", "DEFAULT", "WARNING", "ERROR"]

_ACTIVE_TRACE_DEPTH: ContextVar[int] = ContextVar("documind_active_trace_depth", default=0)


def has_active_trace() -> bool:
    """Return True if an outer ObservabilityTracer trace is active in this async context."""
    return _ACTIVE_TRACE_DEPTH.get() > 0


def enter_active_trace() -> Any:
    """Mark an active outer trace in the current ContextVar scope."""
    return _ACTIVE_TRACE_DEPTH.set(_ACTIVE_TRACE_DEPTH.get() + 1)


def exit_active_trace(token: Any) -> None:
    """Restore previous trace depth cleanly without propagating token mismatch errors."""
    try:
        _ACTIVE_TRACE_DEPTH.reset(token)
    except ValueError:
        return


_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_MAX_METADATA_STR_LEN = 256
_MAX_METADATA_LIST_LEN = 20
_MAX_METADATA_LIST_ITEM_LEN = 128

# Explicit allowlist of non-PII, non-content operational keys safe to export to Langfuse.
# Raw prompts, questions, search queries, document chunks, filenames, answers, URLs,
# headers, cookies, emails, and credentials are intentionally excluded.
ALLOWED_TRACE_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "documind_trace_id",
        "request_id",
        "workspace_id",
        "conversation_id",
        "message_id",
        "document_id",
        "job_id",
        "pipeline_version",
        "prompt_version",
        "index_version",
        "mode",
        "stage",
        "llm_provider",
        "model",
        "rewrite_model",
        "embedding_provider",
        "embedding_model",
        "embedding_dim",
        "reranker_provider",
        "reranker_model",
        "reranker_state",
        "job_kind",
        "kind",
        "question_len",
        "question_hmac",
        "snapshot_max_seq",
        "history_turns",
        "rewrite_enabled",
        "rewrite_applied",
        "rewrite_fallback_reason",
        "dense_candidates",
        "bm25_candidates",
        "fused_candidates",
        "verified_candidates",
        "rerank_candidates",
        "returned_hits",
        "reranked",
        "context_k",
        "context_passages_count",
        "context_chars_total",
        "has_relevant_evidence",
        "strict_citations",
        "citation_count",
        "insufficient_evidence",
        "answer_modified",
        "bm25_cache_hit",
        "deleted_old_vectors",
        "chunk_count",
        "chunk_size",
        "chunk_overlap",
        "chunker_version",
        "rechunked",
        "attempts",
        "max_attempts",
        "provider_usage_missing",
        "finish_reason",
        "workspace_activated",
        "degraded_branches",
        "warnings",
        "status",
        "abort_reason",
        "error_code",
        "error_type",
        "dense_ms",
        "bm25_ms",
        "pg_verify_ms",
        "bm25_rebuild_ms",
        "rerank_ms",
        "rewrite_ms",
        "retrieval_ms",
        "ttft_ms",
        "stream_ms",
        "llm_ms",
        "validate_ms",
        "settle_ms",
        "persist_ms",
        "pre_flight_ms",
        "pre_gen_ms",
        "latency_ms",
        "extract_ms",
        "chunk_ms",
        "embed_ms",
        "index_ms",
        "delete_ms",
        "total_ms",
        "top_rerank_score",
        "rerank_min_score",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "rewrite_prompt_tokens",
        "rewrite_completion_tokens",
        "rewrite_total_tokens",
        "estimated_cost_usd",
    }
)


def to_w3c_trace_id(trace_id: str | UUID) -> str:
    """Convert a UUID or UUIDv4 string cleanly to a 32-lowercase-hex W3C trace ID."""
    if isinstance(trace_id, UUID):
        return trace_id.hex
    cleaned = str(trace_id).strip()
    if not cleaned:
        msg = "trace_id must not be empty"
        raise ValueError(msg)
    return UUID(cleaned).hex


def _clean_str(value: str, *, max_len: int) -> str:
    stripped = _CONTROL_CHARS_RE.sub("", value).strip()
    return stripped[:max_len]


def _sanitize_scalar(value: Any, *, str_limit: int) -> str | int | float | bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, str):
        return _clean_str(value, max_len=str_limit)
    return None


def sanitize_trace_metadata(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    """Filter and bound metadata strictly to non-sensitive allowlisted operational keys."""
    if not metadata:
        return {}

    cleaned: dict[str, Any] = {}
    for key, raw_value in metadata.items():
        if key not in ALLOWED_TRACE_METADATA_KEYS or raw_value is None:
            continue

        if isinstance(raw_value, Sequence) and not isinstance(raw_value, (str, bytes, bytearray)):
            items: list[str | int | float | bool] = []
            for item in raw_value[:_MAX_METADATA_LIST_LEN]:
                scalar = _sanitize_scalar(item, str_limit=_MAX_METADATA_LIST_ITEM_LEN)
                if scalar is not None:
                    items.append(scalar)
            cleaned[key] = items
            continue

        scalar = _sanitize_scalar(raw_value, str_limit=_MAX_METADATA_STR_LEN)
        if scalar is not None:
            cleaned[key] = scalar

    return cleaned


def sanitize_usage_details(usage: Mapping[str, Any] | None) -> dict[str, int] | None:
    """Normalize non-negative token usage counts into Langfuse `usage_details` format."""
    if not usage:
        return None

    key_map = {
        "input": "input",
        "prompt_tokens": "input",
        "input_tokens": "input",
        "output": "output",
        "completion_tokens": "output",
        "output_tokens": "output",
        "total": "total",
        "total_tokens": "total",
    }
    normalized: dict[str, int] = {}
    for src_key, dst_key in key_map.items():
        val = usage.get(src_key)
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            normalized.setdefault(dst_key, val)
    return normalized or None


def sanitize_cost_details(cost_usd: float | None) -> dict[str, float] | None:
    """Normalize explicit finite USD cost into Langfuse `cost_details` format."""
    if cost_usd is None or isinstance(cost_usd, bool):
        return None
    val = float(cost_usd)
    if not math.isfinite(val) or val < 0.0:
        return None
    return {"total": round(val, 8)}


@runtime_checkable
class ObservationSpan(Protocol):
    """Safe handle representing an active trace, span, or generation observation."""

    def update(
        self,
        *,
        metadata: Mapping[str, Any] | None = None,
        level: ObservationLevel | None = None,
        status_message: str | None = None,
        model: str | None = None,
        usage_details: Mapping[str, Any] | None = None,
        cost_details: Mapping[str, float] | None = None,
    ) -> None:
        """Record sanitized attributes onto this observation without throwing."""
        ...

    def end(self) -> None:
        """Close the observation explicitly when needed."""
        ...


@runtime_checkable
class ObservabilityTracer(Protocol):
    """Domain-boundary tracing port isolating DocuMind from external SDK specifics."""

    @property
    def enabled(self) -> bool:
        """Return True when active span export is enabled."""
        ...

    def start_trace(
        self,
        *,
        name: str,
        trace_id: str | UUID,
        metadata: Mapping[str, Any] | None = None,
        version: str | None = None,
    ) -> AbstractContextManager[ObservationSpan]:
        """Start a root trace bound deterministically to an existing trace ID."""
        ...

    def start_span(
        self,
        *,
        name: str,
        metadata: Mapping[str, Any] | None = None,
        level: ObservationLevel | None = None,
    ) -> AbstractContextManager[ObservationSpan]:
        """Start a nested stage span under the current trace context."""
        ...

    def start_generation(
        self,
        *,
        name: str,
        model: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        usage_details: Mapping[str, Any] | None = None,
        cost_details: Mapping[str, float] | None = None,
    ) -> AbstractContextManager[ObservationSpan]:
        """Start a nested LLM generation observation under the current trace context."""
        ...

    def record_score(
        self,
        *,
        name: str,
        value: float | str,
        trace_id: str | UUID,
        score_id: str | None = None,
        data_type: Literal["NUMERIC", "CATEGORICAL"] = "NUMERIC",
        timestamp: datetime | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Record a sanitized diagnostic score bound to an existing trace ID."""
        ...

    async def delete_score(
        self,
        *,
        score_id: str,
        flush_first: bool = True,
    ) -> bool:
        """Attempt best-effort bounded deletion of a diagnostic score."""
        ...

    async def aclose(self) -> None:
        """Flush buffered telemetry and shut down exporter resources safely."""
        ...


class NoOpSpan:
    """Zero-overhead No-Op span handle."""

    def update(
        self,
        *,
        metadata: Mapping[str, Any] | None = None,
        level: ObservationLevel | None = None,
        status_message: str | None = None,
        model: str | None = None,
        usage_details: Mapping[str, Any] | None = None,
        cost_details: Mapping[str, float] | None = None,
    ) -> None:
        return

    def end(self) -> None:
        return


NOOP_SPAN = NoOpSpan()


@contextmanager
def _noop_cm() -> Iterator[ObservationSpan]:
    yield NOOP_SPAN


class NoOpTracer:
    """Default zero-overhead observability tracer performing zero I/O."""

    @property
    def enabled(self) -> bool:
        return False

    def start_trace(
        self,
        *,
        name: str,
        trace_id: str | UUID,
        metadata: Mapping[str, Any] | None = None,
        version: str | None = None,
    ) -> AbstractContextManager[ObservationSpan]:
        return _noop_cm()

    def start_span(
        self,
        *,
        name: str,
        metadata: Mapping[str, Any] | None = None,
        level: ObservationLevel | None = None,
    ) -> AbstractContextManager[ObservationSpan]:
        return _noop_cm()

    def start_generation(
        self,
        *,
        name: str,
        model: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        usage_details: Mapping[str, Any] | None = None,
        cost_details: Mapping[str, float] | None = None,
    ) -> AbstractContextManager[ObservationSpan]:
        return _noop_cm()

    def record_score(
        self,
        *,
        name: str,
        value: float | str,
        trace_id: str | UUID,
        score_id: str | None = None,
        data_type: Literal["NUMERIC", "CATEGORICAL"] = "NUMERIC",
        timestamp: datetime | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        return

    async def delete_score(
        self,
        *,
        score_id: str,
        flush_first: bool = True,
    ) -> bool:
        return False

    async def aclose(self) -> None:
        return


NOOP_TRACER = NoOpTracer()
