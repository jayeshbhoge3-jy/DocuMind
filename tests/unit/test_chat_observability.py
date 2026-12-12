"""Unit tests for Slice 8.2.2 ChatService streaming & non-streaming lifecycle tracing."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import pytest
from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import documind.api.app as app_module
from documind.core.errors import ServiceUnavailableError
from documind.core.settings import Settings
from documind.core.telemetry import build_pipeline_version
from documind.domain.fakes import (
    FakeEmbedder,
    FakeLexicalIndex,
    FakeLLM,
    FakeReranker,
    FakeVectorStore,
)
from documind.domain.models import (
    ChatStreamEventDTO,
    ConversationMessageDTO,
    HttpIdempotencyClaimDTO,
    LLMStreamChunkDTO,
    LLMUsageDTO,
    TokenReservationDTO,
    VerifiedChunkDTO,
)
from documind.domain.ports import VectorItem
from documind.observability import LangfuseTracer, ObservabilityTracer
from documind.rag.prompts import PROMPT_VERSION
from documind.retrieval.hybrid import HybridRetriever
from documind.retrieval.vector_store import make_collection_name
from documind.services.chat_service import ChatService
from documind.services.retrieval_service import RetrievalService
from documind.storage.repositories import DocumentRepository

WS_A = UUID("11111111-1111-1111-1111-111111111111")
WS_B = UUID("22222222-2222-2222-2222-222222222222")
USER_1 = UUID("33333333-3333-3333-3333-333333333333")
DOC_A = UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
DOC_B = UUID("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")
CHUNK_A = UUID("00000000-0000-0000-0000-000000000001")
CHUNK_B = UUID("00000000-0000-0000-0000-000000000002")


def _dummy_session_factory() -> Any:
    @asynccontextmanager
    async def _factory() -> AsyncIterator[object]:
        yield object()

    return _factory


def _make_settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "_env_file": None,
        "database_url": "postgresql+asyncpg://u:p@localhost:5433/db",
        "jwt_secret": "a9B2#xK8!mP4$qL7@zW1^nR5&vT3*cY6",
        "embedding_provider": "fake",
        "llm_provider": "fake",
        "reranker_provider": "fake",
        "llm_rewrite_enabled": False,
        "langfuse_enabled": True,
        "langfuse_public_key": "pk-lf-chat-unit",
        "langfuse_secret_key": "sk-lf-chat-unit",
    }
    base.update(overrides)
    return Settings(**base)


def _make_langfuse_tracer(
    exporter: InMemorySpanExporter,
    *,
    settings: Settings | None = None,
) -> LangfuseTracer:
    cfg = settings or _make_settings(langfuse_public_key=f"pk-lf-chat-{uuid4().hex[:8]}")
    return LangfuseTracer.from_settings(
        cfg,
        span_exporter=exporter,
        tracer_provider=TracerProvider(),
    )


def _span_meta(span: ReadableSpan) -> dict[str, Any]:
    out: dict[str, Any] = {}
    prefix = "langfuse.observation.metadata."
    for key, val in (span.attributes or {}).items():
        if key.startswith(prefix):
            short_key = key[len(prefix) :]
            if isinstance(val, str):
                try:
                    out[short_key] = json.loads(val)
                except json.JSONDecodeError:
                    out[short_key] = val
            else:
                out[short_key] = val
    return out


class _FakeConversationRepo:
    def __init__(self, history: list[ConversationMessageDTO] | None = None) -> None:
        self.history = list(history or [])
        self.persisted_turns: list[dict[str, Any]] = []

    async def load_snapshot(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        conversation_id: UUID | None,
        max_history_messages: int,
        max_history_bytes: int,
    ) -> tuple[list[ConversationMessageDTO], int]:
        _ = (workspace_id, user_id, conversation_id, max_history_messages, max_history_bytes)
        max_seq = max((m.seq for m in self.history), default=0)
        return list(self.history), max_seq

    async def persist_turn(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        conversation_id: UUID | None,
        question: str,
        answer: str,
        citations: list[Any],
        prompt_tokens: int | None,
        completion_tokens: int | None,
        prompt_version: str,
        pipeline_version: str,
        trace_id: str | None = None,
        http_claim_proof: tuple[UUID, UUID, int, Any] | None = None,
    ) -> tuple[UUID, UUID, UUID, int]:
        conv_id = conversation_id or uuid4()
        user_msg_id = uuid4()
        assistant_msg_id = uuid4()
        final_seq = len(self.history) + 2
        self.persisted_turns.append(
            {
                "workspace_id": workspace_id,
                "user_id": user_id,
                "conversation_id": conv_id,
                "assistant_msg_id": assistant_msg_id,
                "question": question,
                "answer": answer,
                "citations": list(citations),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "prompt_version": prompt_version,
                "pipeline_version": pipeline_version,
                "trace_id": trace_id,
            }
        )
        if http_claim_proof is not None:
            _cid, _ltok, _lgen, build_body = http_claim_proof
            body = build_body(conv_id, assistant_msg_id)
            if self._on_complete is not None:
                self._on_complete(_cid, body)
        return conv_id, user_msg_id, assistant_msg_id, final_seq

    _on_complete: Any = None


class _FakeQuotaRepo:
    def __init__(self) -> None:
        self.reservations: dict[UUID, TokenReservationDTO] = {}
        self.by_key: dict[str, TokenReservationDTO] = {}
        self.settled_calls: list[tuple[UUID, int, str]] = []
        self.conservative_calls: list[tuple[UUID, str]] = []
        self.released_calls: list[tuple[UUID, str]] = []

    async def check_and_increment_chat_rate_limit(
        self, *, user_id: UUID, limit_per_min: int
    ) -> None:
        _ = (user_id, limit_per_min)

    async def reserve_quota(
        self,
        *,
        user_id: UUID,
        usage_date: Any,
        idempotency_key: str,
        reserve_tokens: int,
        daily_token_cap: int,
        pre_dispatch_ttl_seconds: int,
    ) -> TokenReservationDTO:
        _ = daily_token_cap
        existing = self.by_key.get(idempotency_key)
        if existing is not None:
            return replace(existing, idempotent_replay=True)
        now = datetime.now(UTC)
        dto = TokenReservationDTO(
            reservation_id=uuid4(),
            user_id=user_id,
            usage_date=usage_date,
            idempotency_key=idempotency_key,
            reserved_tokens=reserve_tokens,
            actual_tokens=None,
            status="reserved",
            created_at=now,
            dispatched_at=None,
            expires_at=now + timedelta(seconds=pre_dispatch_ttl_seconds),
            resolved_at=None,
            resolution_reason=None,
        )
        self.reservations[dto.reservation_id] = dto
        self.by_key[idempotency_key] = dto
        return dto

    async def mark_dispatched(
        self,
        *,
        reservation_id: UUID,
        tight_reserve_tokens: int,
        daily_token_cap: int,
        dispatch_ttl_seconds: int,
        http_lease_expires_at: datetime | None,
        completion_safety_seconds: float,
    ) -> tuple[TokenReservationDTO, datetime]:
        _ = (daily_token_cap, http_lease_expires_at, completion_safety_seconds)
        now = datetime.now(UTC)
        cur = self.reservations[reservation_id]
        updated = replace(
            cur,
            reserved_tokens=tight_reserve_tokens,
            status="dispatched",
            dispatched_at=now,
            expires_at=now + timedelta(seconds=dispatch_ttl_seconds),
        )
        self.reservations[reservation_id] = updated
        self.by_key[updated.idempotency_key] = updated
        return updated, now

    async def settle_reservation(
        self,
        *,
        reservation_id: UUID,
        actual_tokens: int,
        reason: str,
    ) -> tuple[TokenReservationDTO, bool]:
        self.settled_calls.append((reservation_id, actual_tokens, reason))
        cur = self.reservations[reservation_id]
        updated = replace(
            cur,
            status="settled",
            actual_tokens=actual_tokens,
            resolved_at=datetime.now(UTC),
            resolution_reason=reason,
        )
        self.reservations[reservation_id] = updated
        self.by_key[updated.idempotency_key] = updated
        return updated, False

    async def settle_conservative(
        self, *, reservation_id: UUID, reason: str
    ) -> TokenReservationDTO:
        self.conservative_calls.append((reservation_id, reason))
        cur = self.reservations[reservation_id]
        updated = replace(
            cur,
            status="settled",
            actual_tokens=cur.reserved_tokens,
            resolved_at=datetime.now(UTC),
            resolution_reason=reason,
        )
        self.reservations[reservation_id] = updated
        self.by_key[updated.idempotency_key] = updated
        return updated

    async def release_reservation(
        self, *, reservation_id: UUID, reason: str
    ) -> TokenReservationDTO:
        self.released_calls.append((reservation_id, reason))
        cur = self.reservations[reservation_id]
        updated = replace(
            cur,
            status="released",
            actual_tokens=0,
            resolved_at=datetime.now(UTC),
            resolution_reason=reason,
        )
        self.reservations[reservation_id] = updated
        self.by_key[updated.idempotency_key] = updated
        return updated

    async def release_reservation_by_key(
        self, *, user_id: UUID, usage_date: Any, idempotency_key: str, reason: str
    ) -> None:
        _ = (user_id, usage_date)
        cur = self.by_key.get(idempotency_key)
        if cur is not None:
            await self.release_reservation(reservation_id=cur.reservation_id, reason=reason)


class _FakeIdempotencyRepo:
    def __init__(self, *, renew_ok: bool = True) -> None:
        self.claims: dict[str, HttpIdempotencyClaimDTO] = {}
        self.claims_by_id: dict[UUID, HttpIdempotencyClaimDTO] = {}
        self.failed_claims: list[UUID] = []
        self.fenced_claims: list[UUID] = []
        self.renew_ok = renew_ok

    def mark_completed(self, claim_id: UUID, body: dict[str, Any]) -> None:
        cur = self.claims_by_id[claim_id]
        updated = replace(
            cur,
            status="completed",
            response_status=200,
            response_body=body,
            updated_at=datetime.now(UTC),
        )
        self.claims[updated.idempotency_key] = updated
        self.claims_by_id[claim_id] = updated

    async def acquire_or_lookup_claim(
        self,
        *,
        user_id: UUID,
        workspace_id: UUID,
        usage_date: Any,
        idempotency_key: str,
        request_fingerprint: str,
        pre_dispatch_lease_seconds: int,
        quota_repo: Any = None,
    ) -> tuple[HttpIdempotencyClaimDTO, str]:
        _ = quota_repo
        existing = self.claims.get(idempotency_key)
        if existing is not None and existing.status == "completed":
            return existing, "replay_completed"
        now = datetime.now(UTC)
        dto = HttpIdempotencyClaimDTO(
            id=uuid4(),
            user_id=user_id,
            workspace_id=workspace_id,
            operation="chat",
            usage_date=usage_date,
            idempotency_key=idempotency_key,
            request_fingerprint=request_fingerprint,
            status="in_progress",
            lease_token=uuid4(),
            lease_generation=1,
            lease_expires_at=now + timedelta(seconds=pre_dispatch_lease_seconds),
            dispatch_started=False,
            reservation_id=None,
            response_status=None,
            response_body=None,
            created_at=now,
            expires_at=now + timedelta(hours=24),
            updated_at=now,
        )
        self.claims[idempotency_key] = dto
        self.claims_by_id[dto.id] = dto
        return dto, "acquired"

    async def link_reservation(
        self, *, claim_id: UUID, lease_token: UUID, lease_generation: int, reservation_id: UUID
    ) -> bool:
        _ = (lease_token, lease_generation)
        cur = self.claims_by_id[claim_id]
        updated = replace(cur, reservation_id=reservation_id)
        self.claims[updated.idempotency_key] = updated
        self.claims_by_id[claim_id] = updated
        return True

    async def renew_pre_dispatch_lease(
        self,
        *,
        claim_id: UUID,
        lease_token: UUID,
        lease_generation: int,
        rolling_lease_seconds: int,
        max_lifetime_seconds: int,
    ) -> bool:
        _ = (claim_id, lease_token, lease_generation, rolling_lease_seconds, max_lifetime_seconds)
        return self.renew_ok

    async def begin_dispatch(
        self,
        *,
        claim_id: UUID,
        lease_token: UUID,
        lease_generation: int,
        reservation_id: UUID,
        dispatch_lease_seconds: int,
        max_lifetime_seconds: int,
        llm_timeout_seconds: float,
        completion_safety_seconds: float,
    ) -> tuple[datetime, datetime] | None:
        _ = (
            lease_token,
            lease_generation,
            reservation_id,
            max_lifetime_seconds,
            llm_timeout_seconds,
            completion_safety_seconds,
        )
        if not self.renew_ok:
            return None
        now = datetime.now(UTC)
        exp = now + timedelta(seconds=dispatch_lease_seconds)
        cur = self.claims_by_id[claim_id]
        updated = replace(cur, dispatch_started=True, lease_expires_at=exp)
        self.claims[updated.idempotency_key] = updated
        self.claims_by_id[claim_id] = updated
        return exp, now

    async def mark_failed(
        self, *, claim_id: UUID, lease_token: UUID, lease_generation: int
    ) -> None:
        _ = (lease_token, lease_generation)
        self.failed_claims.append(claim_id)
        cur = self.claims_by_id[claim_id]
        updated = replace(cur, status="failed")
        self.claims[updated.idempotency_key] = updated
        self.claims_by_id[claim_id] = updated

    async def fence_expired_claim(
        self, *, claim_id: UUID, lease_token: UUID, lease_generation: int
    ) -> None:
        _ = (lease_token, lease_generation)
        self.fenced_claims.append(claim_id)


async def _build_chat_stack(
    *,
    monkeypatch: pytest.MonkeyPatch,
    tracer: ObservabilityTracer,
    workspace_id: UUID = WS_A,
    doc_id: UUID = DOC_A,
    chunk_id: UUID = CHUNK_A,
    chunk_text: str = "CANARY_CHUNK_BODY Enterprise SLA responds in 15 minutes.",
    filename: str = "CANARY_SECRET_DOC.pdf",
    llm: Any | None = None,
    rewrite_llm: Any | None = None,
    settings: Settings | None = None,
    history: list[ConversationMessageDTO] | None = None,
    renew_ok: bool = True,
) -> tuple[ChatService, _FakeConversationRepo, _FakeQuotaRepo, _FakeIdempotencyRepo]:
    cfg = settings or _make_settings()
    embedder = FakeEmbedder(dim=8)
    vector_store = FakeVectorStore()
    lexical = FakeLexicalIndex()
    q_vec = (await embedder.embed([chunk_text]))[0]
    col = make_collection_name(workspace_id, model_id=embedder.model, dim=embedder.dim)
    await vector_store.upsert(
        str(workspace_id),
        [VectorItem(id=str(chunk_id), embedding=q_vec, metadata={"document_id": str(doc_id)})],
        collection_name=col,
    )
    lexical.seed(str(workspace_id), {str(chunk_id): chunk_text})

    async def _fake_active_emb(
        _self: DocumentRepository, workspace_id: UUID
    ) -> tuple[str, str, int]:
        _ = workspace_id
        return (embedder.model, "v1", embedder.dim)

    async def _fake_verify(
        _self: DocumentRepository, workspace_id: UUID, chunk_ids: list[UUID]
    ) -> list[VerifiedChunkDTO]:
        return [
            VerifiedChunkDTO(
                id=cid,
                document_id=doc_id,
                workspace_id=workspace_id,
                chunk_index=0,
                content=chunk_text,
                page=1,
                heading="CANARY_HEADING",
                filename=filename,
                source_url=None,
                token_count=12,
                chunker_version="v1",
            )
            for cid in chunk_ids
            if cid == chunk_id
        ]

    async def _fake_index_version(_self: DocumentRepository, workspace_id: UUID) -> int:
        _ = workspace_id
        return 1

    monkeypatch.setattr(DocumentRepository, "get_workspace_active_embedding", _fake_active_emb)
    monkeypatch.setattr(DocumentRepository, "verify_active_chunks_with_source", _fake_verify)
    monkeypatch.setattr(DocumentRepository, "get_workspace_index_version", _fake_index_version)

    hybrid = HybridRetriever(
        session_factory=_dummy_session_factory(),
        embedder=embedder,
        vector_store=vector_store,
        lexical_index=lexical,
        tracer=tracer,
    )
    retrieval_service = RetrievalService(
        hybrid_retriever=hybrid,
        reranker=FakeReranker(scores={str(chunk_id): 2.5}),
        reranker_model_name="fake",
        rerank_min_score=None,
        tracer=tracer,
    )
    conv_repo = _FakeConversationRepo(history=history)
    quota_repo = _FakeQuotaRepo()
    idem_repo = _FakeIdempotencyRepo(renew_ok=renew_ok)
    conv_repo._on_complete = idem_repo.mark_completed
    answer_llm = llm or FakeLLM(responses=["Grounded answer: CANARY_ANSWER SLA is 15m [1]."])
    service = ChatService(
        settings=cfg,
        retrieval_service=retrieval_service,
        llm=answer_llm,
        rewrite_llm=rewrite_llm,
        conversation_repo=conv_repo,  # type: ignore[arg-type]
        quota_repo=quota_repo,  # type: ignore[arg-type]
        idempotency_repo=idem_repo,  # type: ignore[arg-type]
        pipeline_version=build_pipeline_version(cfg, prompt_version=PROMPT_VERSION),
        tracer=tracer,
    )
    return service, conv_repo, quota_repo, idem_repo


def _assert_no_canaries(spans: list[ReadableSpan], canaries: list[str]) -> None:
    for span in spans:
        blob = json.dumps(
            {
                "name": span.name,
                "status": span.status.description,
                "attributes": dict(span.attributes or {}),
                "events": [
                    {"name": e.name, "attrs": dict(e.attributes or {})} for e in span.events
                ],
            },
            default=str,
        )
        for canary in canaries:
            assert canary not in blob, f"Canary {canary!r} leaked in span {span.name}: {blob}"


async def test_streaming_chat_lifecycle_spans_trace_id_and_privacy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exporter = InMemorySpanExporter()
    tracer = _make_langfuse_tracer(exporter)
    canary_q = "CANARY_STREAM_Q SLA response?"
    canary_chunk = "CANARY_STREAM_CHUNK SLA guarantees 15 minutes."
    canary_ans = "CANARY_STREAM_ANS Guaranteed 15m [1]."
    canary_file = "CANARY_STREAM_FILE.pdf"

    service, conv_repo, quota_repo, _idem = await _build_chat_stack(
        monkeypatch=monkeypatch,
        tracer=tracer,
        chunk_text=canary_chunk,
        filename=canary_file,
        llm=FakeLLM(responses=[canary_ans]),
    )
    ctx = await service.prepare_chat_stream(
        workspace_id=WS_A,
        user_id=USER_1,
        question=canary_q,
        idempotency_key="stream-key-1",
        request_id="req-stream-1",
    )
    events: list[ChatStreamEventDTO] = []
    await service.run_prepared_stream(ctx, emit_event=events.append)
    await service.aclose()
    await tracer.aclose()

    event_types = [e.event for e in events]
    assert event_types[0] == "meta"
    assert event_types[-2:] == ["citations", "done"]
    assert "token" in event_types
    assert events[0].data["trace_id"] == ctx.trace_id
    assert events[-1].data["trace_id"] == ctx.trace_id
    assert conv_repo.persisted_turns[0]["trace_id"] == ctx.trace_id
    assert len(quota_repo.settled_calls) == 1

    spans = exporter.get_finished_spans()
    names = {s.name for s in spans}
    assert {
        "rag.chat.stream",
        "chat.pre_flight",
        "rag.hybrid_retrieval",
        "retrieval.dense",
        "retrieval.bm25",
        "retrieval.rrf_verify",
        "retrieval.rerank",
        "rag.context_build",
        "rag.generation",
        "rag.citations",
        "chat.settlement",
        "chat.persistence",
    }.issubset(names)

    expected_w3c = UUID(ctx.trace_id).hex
    assert all(format(s.context.trace_id, "032x") == expected_w3c for s in spans)

    all_span_ids = {s.context.span_id for s in spans}
    root = next(s for s in spans if s.name == "rag.chat.stream")
    assert root.parent is None or root.parent.span_id not in all_span_ids
    root_meta = _span_meta(root)
    assert root_meta["status"] == "completed"
    assert root_meta["documind_trace_id"] == ctx.trace_id
    assert isinstance(root_meta.get("ttft_ms"), (int, float))
    assert isinstance(root_meta.get("pre_flight_ms"), (int, float))
    assert isinstance(root_meta.get("settle_ms"), (int, float))
    assert isinstance(root_meta.get("persist_ms"), (int, float))

    gen_span = next(s for s in spans if s.name == "rag.generation")
    assert (gen_span.attributes or {}).get("langfuse.observation.type") == "generation"
    assert gen_span.parent is not None and gen_span.parent.span_id == root.context.span_id

    _assert_no_canaries(
        spans,
        [canary_q, canary_chunk, canary_ans, canary_file, "CANARY_HEADING", "sk-lf-chat-unit"],
    )


async def test_non_streaming_chat_lifecycle_spans_and_trace_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exporter = InMemorySpanExporter()
    tracer = _make_langfuse_tracer(exporter)
    canary_q = "CANARY_SYNC_Q SLA response?"
    canary_chunk = "CANARY_SYNC_CHUNK Enterprise response SLA."
    canary_ans = "CANARY_SYNC_ANS Enterprise response [1]."

    service, conv_repo, quota_repo, _idem = await _build_chat_stack(
        monkeypatch=monkeypatch,
        tracer=tracer,
        chunk_text=canary_chunk,
        llm=FakeLLM(responses=[canary_ans]),
    )
    result = await service.chat(
        workspace_id=WS_A,
        user_id=USER_1,
        question=canary_q,
        idempotency_key="sync-key-1",
        request_id="req-sync-1",
    )
    await service.aclose()
    await tracer.aclose()

    assert result.trace_id is not None
    assert conv_repo.persisted_turns[0]["trace_id"] == result.trace_id
    assert len(quota_repo.settled_calls) == 1

    spans = exporter.get_finished_spans()
    names = {s.name for s in spans}
    assert {
        "rag.chat",
        "chat.pre_flight",
        "rag.hybrid_retrieval",
        "retrieval.rerank",
        "rag.context_build",
        "rag.generation",
        "rag.citations",
        "chat.settlement",
        "chat.persistence",
    }.issubset(names)
    expected_w3c = UUID(result.trace_id).hex
    assert all(format(s.context.trace_id, "032x") == expected_w3c for s in spans)

    all_span_ids = {s.context.span_id for s in spans}
    root = next(s for s in spans if s.name == "rag.chat")
    assert root.parent is None or root.parent.span_id not in all_span_ids
    gen_span = next(s for s in spans if s.name == "rag.generation")
    assert gen_span.parent is not None and gen_span.parent.span_id == root.context.span_id
    assert _span_meta(root)["status"] == "completed"
    _assert_no_canaries(spans, [canary_q, canary_chunk, canary_ans, "sk-lf-chat-unit"])


async def test_completed_idempotency_replay_emits_zero_traces_and_zero_llm_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exporter = InMemorySpanExporter()
    tracer = _make_langfuse_tracer(exporter)
    llm = FakeLLM(responses=["First answer [1]."])

    service, _conv, _quota, _idem = await _build_chat_stack(
        monkeypatch=monkeypatch,
        tracer=tracer,
        llm=llm,
    )

    # Non-streaming initial + replay
    first_sync = await service.chat(
        workspace_id=WS_A,
        user_id=USER_1,
        question="What is SLA?",
        idempotency_key="sync-replay-k",
        request_id="req-1",
    )
    tracer._client.flush()
    assert len(exporter.get_finished_spans()) > 0
    exporter.clear()
    calls_before = llm.call_count

    second_sync = await service.chat(
        workspace_id=WS_A,
        user_id=USER_1,
        question="What is SLA?",
        idempotency_key="sync-replay-k",
        request_id="req-2",
    )
    tracer._client.flush()
    assert second_sync.trace_id == first_sync.trace_id
    assert llm.call_count == calls_before
    assert len(exporter.get_finished_spans()) == 0

    # Streaming initial + replay
    ctx1 = await service.prepare_chat_stream(
        workspace_id=WS_A,
        user_id=USER_1,
        question="Stream SLA?",
        idempotency_key="stream-replay-k",
        request_id="req-s1",
    )
    ev1: list[ChatStreamEventDTO] = []
    await service.run_prepared_stream(ctx1, emit_event=ev1.append)
    tracer._client.flush()
    assert len(exporter.get_finished_spans()) > 0
    exporter.clear()
    calls_before_stream = llm.call_count

    ctx2 = await service.prepare_chat_stream(
        workspace_id=WS_A,
        user_id=USER_1,
        question="Stream SLA?",
        idempotency_key="stream-replay-k",
        request_id="req-s2",
    )
    assert ctx2.replay_result is not None
    ev2: list[ChatStreamEventDTO] = []
    await service.run_prepared_stream(ctx2, emit_event=ev2.append)
    tracer._client.flush()
    assert llm.call_count == calls_before_stream
    assert len(exporter.get_finished_spans()) == 0
    assert ev2[0].data["trace_id"] == ctx1.trace_id
    assert ev2[-1].data["trace_id"] == ctx1.trace_id

    await service.aclose()
    await tracer.aclose()


async def test_stream_cancellation_shutdown_provider_error_and_lease_loss_close_spans_safely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Mid-stream client cancellation
    exp_cancel = InMemorySpanExporter()
    tracer_cancel = _make_langfuse_tracer(exp_cancel)

    cancel_holder: dict[str, Any] = {}

    class _CancelMidStreamLLM(FakeLLM):
        async def stream_with_usage(
            self,
            messages: list[dict[str, str]],
            *,
            model: str = "fake",
            timeout: float = 20.0,
            max_tokens: int | None = None,
            idle_timeout: float | None = None,
        ) -> AsyncIterator[LLMStreamChunkDTO]:
            _ = (messages, max_tokens, timeout, idle_timeout)
            yield LLMStreamChunkDTO(delta="Partial ", model=model)
            cancel_holder["ctx"].disconnect_event.set()
            raise asyncio.CancelledError

    svc_cancel, conv_cancel, quota_cancel, _ = await _build_chat_stack(
        monkeypatch=monkeypatch,
        tracer=tracer_cancel,
        llm=_CancelMidStreamLLM(),
    )
    ctx_c = await svc_cancel.prepare_chat_stream(
        workspace_id=WS_A,
        user_id=USER_1,
        question="Cancel me?",
        idempotency_key="k-cancel",
        request_id="r-cancel",
    )
    cancel_holder["ctx"] = ctx_c
    with pytest.raises(asyncio.CancelledError):
        await svc_cancel.run_prepared_stream(ctx_c, emit_event=lambda _e: None)
    await svc_cancel.aclose()
    await tracer_cancel.aclose()

    assert conv_cancel.persisted_turns == []
    assert len(quota_cancel.conservative_calls) == 1
    root_c = next(s for s in exp_cancel.get_finished_spans() if s.name == "rag.chat.stream")
    assert _span_meta(root_c)["status"] == "aborted"
    assert _span_meta(root_c)["abort_reason"] == "client_cancelled"

    # 2. Shutdown while active stream waits
    exp_sd = InMemorySpanExporter()
    tracer_sd = _make_langfuse_tracer(exp_sd)
    stream_started = asyncio.Event()

    class _SlowLLM(FakeLLM):
        async def stream_with_usage(
            self,
            messages: list[dict[str, str]],
            *,
            model: str = "fake",
            timeout: float = 20.0,
            max_tokens: int | None = None,
            idle_timeout: float | None = None,
        ) -> AsyncIterator[LLMStreamChunkDTO]:
            _ = (messages, max_tokens, timeout, idle_timeout)
            yield LLMStreamChunkDTO(delta="Wait ", model=model)
            stream_started.set()
            await asyncio.sleep(5.0)
            yield LLMStreamChunkDTO(delta="done", usage=LLMUsageDTO(1, 1, 2), model="fake")

    svc_sd, conv_sd, _, _ = await _build_chat_stack(
        monkeypatch=monkeypatch, tracer=tracer_sd, llm=_SlowLLM()
    )
    ctx_sd = await svc_sd.prepare_chat_stream(
        workspace_id=WS_A,
        user_id=USER_1,
        question="Slow question?",
        idempotency_key="k-sd",
        request_id="r-sd",
    )
    ev_sd: list[ChatStreamEventDTO] = []
    run_task = asyncio.create_task(svc_sd.run_prepared_stream(ctx_sd, emit_event=ev_sd.append))
    await stream_started.wait()
    await svc_sd.aclose()
    await run_task
    await tracer_sd.aclose()

    assert conv_sd.persisted_turns == []
    assert any(e.event == "error" and e.data["code"] == "LLM_UNAVAILABLE" for e in ev_sd)
    root_sd = next(s for s in exp_sd.get_finished_spans() if s.name == "rag.chat.stream")
    assert _span_meta(root_sd)["status"] == "aborted"
    assert _span_meta(root_sd)["abort_reason"] == "shutdown"

    # 3. Provider error mid-stream
    exp_err = InMemorySpanExporter()
    tracer_err = _make_langfuse_tracer(exp_err)

    class _FailMidStreamLLM(FakeLLM):
        async def stream_with_usage(
            self,
            messages: list[dict[str, str]],
            *,
            model: str = "fake",
            timeout: float = 20.0,
            max_tokens: int | None = None,
            idle_timeout: float | None = None,
        ) -> AsyncIterator[LLMStreamChunkDTO]:
            _ = (messages, max_tokens, timeout, idle_timeout)
            yield LLMStreamChunkDTO(delta="Half ", model=model)
            raise ServiceUnavailableError("provider boom", code="LLM_UNAVAILABLE")

    svc_err, conv_err, quota_err, _ = await _build_chat_stack(
        monkeypatch=monkeypatch, tracer=tracer_err, llm=_FailMidStreamLLM()
    )
    ctx_e = await svc_err.prepare_chat_stream(
        workspace_id=WS_A,
        user_id=USER_1,
        question="Fail me?",
        idempotency_key="k-err",
        request_id="r-err",
    )
    ev_err: list[ChatStreamEventDTO] = []
    await svc_err.run_prepared_stream(ctx_e, emit_event=ev_err.append)
    await svc_err.aclose()
    await tracer_err.aclose()

    assert conv_err.persisted_turns == []
    assert len(quota_err.conservative_calls) == 1
    assert ev_err[-1].event == "error" and ev_err[-1].data["code"] == "LLM_UNAVAILABLE"
    root_err = next(s for s in exp_err.get_finished_spans() if s.name == "rag.chat.stream")
    assert _span_meta(root_err)["status"] == "error"
    assert _span_meta(root_err)["error_code"] == "LLM_UNAVAILABLE"

    # 4. Lease loss at dispatch fence
    exp_lease = InMemorySpanExporter()
    tracer_lease = _make_langfuse_tracer(exp_lease)
    svc_lease, conv_lease, _, idem_lease = await _build_chat_stack(
        monkeypatch=monkeypatch, tracer=tracer_lease
    )
    ctx_l = await svc_lease.prepare_chat_stream(
        workspace_id=WS_A,
        user_id=USER_1,
        question="Lease loss?",
        idempotency_key="k-lease",
        request_id="r-lease",
    )
    idem_lease.renew_ok = False
    ev_lease: list[ChatStreamEventDTO] = []
    await svc_lease.run_prepared_stream(ctx_l, emit_event=ev_lease.append)
    await svc_lease.aclose()
    await tracer_lease.aclose()

    assert conv_lease.persisted_turns == []
    assert ev_lease[-1].event == "error"
    assert ev_lease[-1].data["code"] == "IDEMPOTENCY_CLAIM_ABANDONED"
    root_l = next(s for s in exp_lease.get_finished_spans() if s.name == "rag.chat.stream")
    assert _span_meta(root_l)["status"] == "error"
    assert _span_meta(root_l)["error_code"] == "IDEMPOTENCY_CLAIM_ABANDONED"


async def test_broken_langfuse_client_does_not_affect_chat_or_sse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _BrokenClient:
        def start_as_current_observation(self, **_kwargs: Any) -> Any:
            raise RuntimeError("langfuse connection refused")

        def flush(self) -> None:
            raise RuntimeError("flush failed")

        def shutdown(self) -> None:
            raise RuntimeError("shutdown failed")

    tracer = LangfuseTracer(client=_BrokenClient(), flush_timeout_seconds=0.1)
    service, conv_repo, quota_repo, _ = await _build_chat_stack(
        monkeypatch=monkeypatch, tracer=tracer
    )
    ctx = await service.prepare_chat_stream(
        workspace_id=WS_A,
        user_id=USER_1,
        question="Resilient stream?",
        idempotency_key="k-broken-lf",
        request_id="r-broken-lf",
    )
    events: list[ChatStreamEventDTO] = []
    await service.run_prepared_stream(ctx, emit_event=events.append)
    sync_res = await service.chat(
        workspace_id=WS_A,
        user_id=USER_1,
        question="Resilient sync?",
        idempotency_key="k-broken-lf-sync",
        request_id="r-broken-lf-sync",
    )
    await service.aclose()
    await tracer.aclose()

    assert events[-1].event == "done"
    assert events[-1].data["trace_id"] == ctx.trace_id
    assert sync_res.trace_id is not None
    assert len(conv_repo.persisted_turns) == 2
    assert len(quota_repo.settled_calls) == 2


async def test_concurrent_chat_turns_preserve_trace_isolation_and_privacy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exporter = InMemorySpanExporter()
    cfg = _make_settings(llm_rewrite_enabled=True)
    tracer = _make_langfuse_tracer(exporter, settings=cfg)

    history = [
        ConversationMessageDTO(
            id=uuid4(),
            conversation_id=uuid4(),
            seq=1,
            role="user",
            content="CANARY_HIST_U Tell me about SLA",
            citations=[],
        ),
        ConversationMessageDTO(
            id=uuid4(),
            conversation_id=uuid4(),
            seq=2,
            role="assistant",
            content="CANARY_HIST_A Enterprise SLA covers response.",
            citations=[],
        ),
    ]
    canary_rw = "CANARY_REWRITTEN_FOLLOWUP Enterprise SLA"
    rw_llm = FakeLLM(responses=[canary_rw])

    embedder = FakeEmbedder(dim=8)
    vector_store = FakeVectorStore()
    lexical = FakeLexicalIndex()
    text_a = "CANARY_WS_A Enterprise SLA is 15 minutes."
    text_b = "CANARY_WS_B Billing cycles run monthly."
    col_a = make_collection_name(WS_A, model_id=embedder.model, dim=embedder.dim)
    col_b = make_collection_name(WS_B, model_id=embedder.model, dim=embedder.dim)
    vec_a = (await embedder.embed([text_a]))[0]
    vec_b = (await embedder.embed([text_b]))[0]
    await vector_store.upsert(
        str(WS_A),
        [VectorItem(id=str(CHUNK_A), embedding=vec_a, metadata={"document_id": str(DOC_A)})],
        collection_name=col_a,
    )
    await vector_store.upsert(
        str(WS_B),
        [VectorItem(id=str(CHUNK_B), embedding=vec_b, metadata={"document_id": str(DOC_B)})],
        collection_name=col_b,
    )
    lexical.seed(str(WS_A), {str(CHUNK_A): text_a})
    lexical.seed(str(WS_B), {str(CHUNK_B): text_b})

    async def _fake_active_emb(
        _self: DocumentRepository, workspace_id: UUID
    ) -> tuple[str, str, int]:
        _ = workspace_id
        return (embedder.model, "v1", embedder.dim)

    async def _fake_verify(
        _self: DocumentRepository, workspace_id: UUID, chunk_ids: list[UUID]
    ) -> list[VerifiedChunkDTO]:
        mapping = {
            (WS_A, CHUNK_A): (DOC_A, text_a, "DOC_A_SECRET.pdf"),
            (WS_B, CHUNK_B): (DOC_B, text_b, "DOC_B_SECRET.pdf"),
        }
        out: list[VerifiedChunkDTO] = []
        for cid in chunk_ids:
            item = mapping.get((workspace_id, cid))
            if item is not None:
                doc_id, body, fname = item
                out.append(
                    VerifiedChunkDTO(
                        id=cid,
                        document_id=doc_id,
                        workspace_id=workspace_id,
                        chunk_index=0,
                        content=body,
                        page=1,
                        heading=None,
                        filename=fname,
                        source_url=None,
                        token_count=10,
                        chunker_version="v1",
                    )
                )
        return out

    async def _fake_index_version(_self: DocumentRepository, workspace_id: UUID) -> int:
        _ = workspace_id
        return 1

    monkeypatch.setattr(DocumentRepository, "get_workspace_active_embedding", _fake_active_emb)
    monkeypatch.setattr(DocumentRepository, "verify_active_chunks_with_source", _fake_verify)
    monkeypatch.setattr(DocumentRepository, "get_workspace_index_version", _fake_index_version)

    hybrid = HybridRetriever(
        session_factory=_dummy_session_factory(),
        embedder=embedder,
        vector_store=vector_store,
        lexical_index=lexical,
        tracer=tracer,
    )
    retrieval = RetrievalService(
        hybrid_retriever=hybrid,
        reranker=FakeReranker(scores={str(CHUNK_A): 2.5, str(CHUNK_B): 2.5}),
        reranker_model_name="fake",
        rerank_min_score=None,
        tracer=tracer,
    )
    conv_repo = _FakeConversationRepo(history=history)
    quota_repo = _FakeQuotaRepo()
    idem_repo = _FakeIdempotencyRepo()
    conv_repo._on_complete = idem_repo.mark_completed

    service = ChatService(
        settings=cfg,
        retrieval_service=retrieval,
        llm=FakeLLM(responses=["Answer one [1].", "Answer two [1]."]),
        rewrite_llm=rw_llm,
        conversation_repo=conv_repo,  # type: ignore[arg-type]
        quota_repo=quota_repo,  # type: ignore[arg-type]
        idempotency_repo=idem_repo,  # type: ignore[arg-type]
        pipeline_version=build_pipeline_version(cfg, prompt_version=PROMPT_VERSION),
        tracer=tracer,
    )

    ctx_stream = await service.prepare_chat_stream(
        workspace_id=WS_A,
        user_id=USER_1,
        question="What about it CANARY_FOLLOWUP_Q?",
        idempotency_key="conc-stream",
        request_id="req-c-stream",
    )
    stream_events: list[ChatStreamEventDTO] = []

    sync_res, _ = await asyncio.gather(
        service.chat(
            workspace_id=WS_B,
            user_id=USER_1,
            question="CANARY_SYNC_B Billing cycle?",
            idempotency_key="conc-sync",
            request_id="req-c-sync",
        ),
        service.run_prepared_stream(ctx_stream, emit_event=stream_events.append),
    )
    await service.aclose()
    await tracer.aclose()

    assert sync_res.trace_id is not None
    assert sync_res.trace_id != ctx_stream.trace_id

    spans = exporter.get_finished_spans()
    t_stream = UUID(ctx_stream.trace_id).hex
    t_sync = UUID(sync_res.trace_id).hex
    stream_spans = [s for s in spans if format(s.context.trace_id, "032x") == t_stream]
    sync_spans = [s for s in spans if format(s.context.trace_id, "032x") == t_sync]
    assert len(stream_spans) >= 8
    assert len(sync_spans) >= 7
    assert any(s.name == "rag.rewrite" for s in stream_spans)

    for s in stream_spans:
        ws = _span_meta(s).get("workspace_id")
        if ws is not None:
            assert ws == str(WS_A)
    for s in sync_spans:
        ws = _span_meta(s).get("workspace_id")
        if ws is not None:
            assert ws == str(WS_B)

    _assert_no_canaries(
        spans,
        [
            "CANARY_HIST_U",
            "CANARY_HIST_A",
            canary_rw,
            text_a,
            text_b,
            "DOC_A_SECRET.pdf",
            "DOC_B_SECRET.pdf",
            "CANARY_FOLLOWUP_Q",
            "CANARY_SYNC_B",
        ],
    )


async def test_fastapi_lifespan_wires_and_closes_tracer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _make_settings()
    exporter = InMemorySpanExporter()
    tracer = _make_langfuse_tracer(exporter, settings=settings)

    async def _noop_init(_url: str, **_kwargs: Any) -> None:
        return None

    async def _noop_close() -> None:
        return None

    async def _fake_reconcile_claims(_self: Any, **_kwargs: Any) -> list[Any]:
        return []

    async def _fake_reconcile_expired(_self: Any) -> tuple[int, int]:
        return 0, 0

    class _ClosableFakeVectorStore(FakeVectorStore):
        async def aclose(self) -> None:
            return None

    monkeypatch.setattr(app_module, "get_settings", lambda: settings)
    monkeypatch.setattr(app_module, "init_db", _noop_init)
    monkeypatch.setattr(app_module, "close_db", _noop_close)
    monkeypatch.setattr(app_module, "get_session_factory", _dummy_session_factory)
    monkeypatch.setattr(app_module, "build_embedder", lambda _s: FakeEmbedder(dim=8))
    monkeypatch.setattr(app_module, "build_vector_store", lambda _s: _ClosableFakeVectorStore())
    monkeypatch.setattr(app_module, "build_reranker", lambda _s: FakeReranker())
    monkeypatch.setattr(app_module, "build_llm", lambda _s: FakeLLM())
    monkeypatch.setattr(app_module, "build_rewrite_llm", lambda _s: None)
    monkeypatch.setattr(app_module, "build_tracer", lambda _s: tracer)
    monkeypatch.setattr(
        app_module.HttpIdempotencyRepository, "reconcile_abandoned_claims", _fake_reconcile_claims
    )
    monkeypatch.setattr(
        app_module.UsageQuotaRepository, "reconcile_expired", _fake_reconcile_expired
    )

    app = app_module.create_app()
    tid = str(uuid4())
    async with app_module.lifespan(app):
        assert app.state.tracer is tracer
        assert app.state.chat_service._tracer is tracer
        assert app.state.chat_service._retrieval_service._tracer is tracer
        assert app.state.chat_service._retrieval_service._hybrid_retriever._tracer is tracer
        with tracer.start_trace(name="lifespan.check", trace_id=tid):
            pass

    assert tracer.enabled is False
    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "lifespan.check"
    assert format(spans[0].context.trace_id, "032x") == UUID(tid).hex
    assert otel_trace.get_tracer_provider() is not None


async def test_sync_and_stream_chat_rewrite_parity_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    history = [
        ConversationMessageDTO(
            id=uuid4(),
            conversation_id=uuid4(),
            seq=1,
            role="user",
            content="Tell me about the Enterprise SLA.",
            citations=[],
        ),
        ConversationMessageDTO(
            id=uuid4(),
            conversation_id=uuid4(),
            seq=2,
            role="assistant",
            content="Enterprise SLA covers response guarantees.",
            citations=[],
        ),
    ]
    rewritten_query = "Enterprise SLA response time window"
    follow_up = "How long does it take?"
    chunk_body = "Enterprise SLA response time window is 15 minutes."

    seen_queries: dict[str, list[str]] = {"sync": [], "stream": []}
    orig_retrieve = RetrievalService.retrieve_and_rerank

    # Run sync chat() with rewrite enabled
    sync_exporter = InMemorySpanExporter()
    sync_tracer = _make_langfuse_tracer(
        sync_exporter, settings=_make_settings(llm_rewrite_enabled=True)
    )
    sync_rw_llm = FakeLLM(responses=[rewritten_query])
    sync_service, _, sync_quota, _ = await _build_chat_stack(
        monkeypatch=monkeypatch,
        tracer=sync_tracer,
        chunk_text=chunk_body,
        settings=_make_settings(llm_rewrite_enabled=True),
        history=history,
        rewrite_llm=sync_rw_llm,
        llm=FakeLLM(responses=["Enterprise SLA responds in 15 minutes [1]."]),
    )

    async def _spy_sync(self: RetrievalService, **kwargs: Any) -> Any:
        seen_queries["sync"].append(str(kwargs["query"]))
        return await orig_retrieve(self, **kwargs)

    monkeypatch.setattr(RetrievalService, "retrieve_and_rerank", _spy_sync)
    sync_res = await sync_service.chat(
        workspace_id=WS_A,
        user_id=USER_1,
        question=follow_up,
        idempotency_key="parity-sync-on",
        request_id="req-parity-sync-on",
    )
    await sync_service.aclose()
    await sync_tracer.aclose()

    # Run streaming prepare_chat_stream() + run_prepared_stream() with rewrite enabled
    stream_exporter = InMemorySpanExporter()
    stream_tracer = _make_langfuse_tracer(
        stream_exporter, settings=_make_settings(llm_rewrite_enabled=True)
    )
    stream_rw_llm = FakeLLM(responses=[rewritten_query])
    stream_service, stream_conv, stream_quota, _ = await _build_chat_stack(
        monkeypatch=monkeypatch,
        tracer=stream_tracer,
        chunk_text=chunk_body,
        settings=_make_settings(llm_rewrite_enabled=True),
        history=history,
        rewrite_llm=stream_rw_llm,
        llm=FakeLLM(responses=["Enterprise SLA responds in 15 minutes [1]."]),
    )

    async def _spy_stream(self: RetrievalService, **kwargs: Any) -> Any:
        seen_queries["stream"].append(str(kwargs["query"]))
        return await orig_retrieve(self, **kwargs)

    monkeypatch.setattr(RetrievalService, "retrieve_and_rerank", _spy_stream)
    ctx = await stream_service.prepare_chat_stream(
        workspace_id=WS_A,
        user_id=USER_1,
        question=follow_up,
        idempotency_key="parity-stream-on",
        request_id="req-parity-stream-on",
    )
    events: list[ChatStreamEventDTO] = []
    await stream_service.run_prepared_stream(ctx, emit_event=events.append)
    await stream_service.aclose()
    await stream_tracer.aclose()

    # Both paths rewrite identically and forward the rewritten query to retrieval
    assert len(sync_rw_llm.calls) == 1
    assert len(stream_rw_llm.calls) == 1
    assert seen_queries["sync"] == [rewritten_query]
    assert seen_queries["stream"] == [rewritten_query]

    # Both produce grounded answers with matching citations
    assert sync_res.insufficient_evidence is False
    assert len(sync_res.citations) == 1
    assert len(stream_conv.persisted_turns[0]["citations"]) == 1
    assert any(e.event == "done" for e in events)
    citations_events = [e for e in events if e.event == "citations"]
    assert len(citations_events) == 1
    assert len(citations_events[0].data["citations"]) == 1

    # Both create and settle a separate rw: quota reservation cleanly
    sync_rw_res = [r for k, r in sync_quota.by_key.items() if k.startswith("rw:")]
    stream_rw_res = [r for k, r in stream_quota.by_key.items() if k.startswith("rw:")]
    assert len(sync_rw_res) == 1 and sync_rw_res[0].status == "settled"
    assert len(stream_rw_res) == 1 and stream_rw_res[0].status == "settled"
    assert sync_rw_res[0].resolution_reason == stream_rw_res[0].resolution_reason

    # Both emit rag.rewrite span with rewrite_applied=True and rewrite telemetry on root span
    sync_rw_spans = [s for s in sync_exporter.get_finished_spans() if s.name == "rag.rewrite"]
    stream_rw_spans = [s for s in stream_exporter.get_finished_spans() if s.name == "rag.rewrite"]
    assert len(sync_rw_spans) == 1
    assert len(stream_rw_spans) == 1
    assert _span_meta(sync_rw_spans[0]).get("rewrite_applied") is True
    assert _span_meta(stream_rw_spans[0]).get("rewrite_applied") is True

    sync_root = next(s for s in sync_exporter.get_finished_spans() if s.name == "rag.chat")
    assert isinstance(_span_meta(sync_root).get("rewrite_prompt_tokens"), int)
    assert isinstance(_span_meta(sync_root).get("rewrite_completion_tokens"), int)
    assert isinstance(_span_meta(sync_root).get("rewrite_ms"), (int, float))


async def test_sync_and_stream_chat_skip_rewrite_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    history = [
        ConversationMessageDTO(
            id=uuid4(),
            conversation_id=uuid4(),
            seq=1,
            role="user",
            content="Tell me about the Enterprise SLA.",
            citations=[],
        ),
    ]
    follow_up = "How long does it take?"
    chunk_body = "How long does it take is answered as 15 minutes."

    seen_queries: dict[str, list[str]] = {"sync": [], "stream": []}
    orig_retrieve = RetrievalService.retrieve_and_rerank

    # Sync with rewrite disabled
    sync_exporter = InMemorySpanExporter()
    sync_tracer = _make_langfuse_tracer(
        sync_exporter, settings=_make_settings(llm_rewrite_enabled=False)
    )
    sync_rw_llm = FakeLLM(responses=["MUST_NOT_BE_USED"])
    sync_service, _, sync_quota, _ = await _build_chat_stack(
        monkeypatch=monkeypatch,
        tracer=sync_tracer,
        chunk_text=chunk_body,
        settings=_make_settings(llm_rewrite_enabled=False),
        history=history,
        rewrite_llm=sync_rw_llm,
        llm=FakeLLM(responses=["It takes 15 minutes [1]."]),
    )

    async def _spy_sync(self: RetrievalService, **kwargs: Any) -> Any:
        seen_queries["sync"].append(str(kwargs["query"]))
        return await orig_retrieve(self, **kwargs)

    monkeypatch.setattr(RetrievalService, "retrieve_and_rerank", _spy_sync)
    sync_res = await sync_service.chat(
        workspace_id=WS_A,
        user_id=USER_1,
        question=follow_up,
        idempotency_key="parity-sync-off",
        request_id="req-parity-sync-off",
    )
    await sync_service.aclose()
    await sync_tracer.aclose()

    # Stream with rewrite disabled
    stream_exporter = InMemorySpanExporter()
    stream_tracer = _make_langfuse_tracer(
        stream_exporter, settings=_make_settings(llm_rewrite_enabled=False)
    )
    stream_rw_llm = FakeLLM(responses=["MUST_NOT_BE_USED"])
    stream_service, stream_conv, stream_quota, _ = await _build_chat_stack(
        monkeypatch=monkeypatch,
        tracer=stream_tracer,
        chunk_text=chunk_body,
        settings=_make_settings(llm_rewrite_enabled=False),
        history=history,
        rewrite_llm=stream_rw_llm,
        llm=FakeLLM(responses=["It takes 15 minutes [1]."]),
    )

    async def _spy_stream(self: RetrievalService, **kwargs: Any) -> Any:
        seen_queries["stream"].append(str(kwargs["query"]))
        return await orig_retrieve(self, **kwargs)

    monkeypatch.setattr(RetrievalService, "retrieve_and_rerank", _spy_stream)
    ctx = await stream_service.prepare_chat_stream(
        workspace_id=WS_A,
        user_id=USER_1,
        question=follow_up,
        idempotency_key="parity-stream-off",
        request_id="req-parity-stream-off",
    )
    events: list[ChatStreamEventDTO] = []
    await stream_service.run_prepared_stream(ctx, emit_event=events.append)
    await stream_service.aclose()
    await stream_tracer.aclose()

    assert sync_rw_llm.calls == []
    assert stream_rw_llm.calls == []
    assert seen_queries["sync"] == [follow_up]
    assert seen_queries["stream"] == [follow_up]
    assert [k for k in sync_quota.by_key if k.startswith("rw:")] == []
    assert [k for k in stream_quota.by_key if k.startswith("rw:")] == []
    assert [s for s in sync_exporter.get_finished_spans() if s.name == "rag.rewrite"] == []
    assert [s for s in stream_exporter.get_finished_spans() if s.name == "rag.rewrite"] == []
    assert sync_res.insufficient_evidence is False


async def test_sync_chat_settles_rewrite_reservation_conservatively_on_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = asyncio.Event()

    class _BlockingRewriteLLM:
        async def complete(self, *_args: Any, **_kwargs: Any) -> Any:
            started.set()
            await asyncio.Event().wait()

        async def complete_with_usage(self, *_args: Any, **_kwargs: Any) -> Any:
            started.set()
            await asyncio.Event().wait()

        async def stream(self, *_args: Any, **_kwargs: Any) -> Any:
            started.set()
            await asyncio.Event().wait()
            yield  # pragma: no cover

    history = [
        ConversationMessageDTO(
            id=uuid4(),
            conversation_id=uuid4(),
            seq=1,
            role="user",
            content="Tell me about the Enterprise SLA.",
            citations=[],
        ),
    ]
    exporter = InMemorySpanExporter()
    tracer = _make_langfuse_tracer(exporter, settings=_make_settings(llm_rewrite_enabled=True))
    service, _, quota_repo, _ = await _build_chat_stack(
        monkeypatch=monkeypatch,
        tracer=tracer,
        settings=_make_settings(llm_rewrite_enabled=True),
        history=history,
        rewrite_llm=_BlockingRewriteLLM(),
    )

    task = asyncio.create_task(
        service.chat(
            workspace_id=WS_A,
            user_id=USER_1,
            question="How long does it take?",
            idempotency_key="sync-rw-cancel",
            request_id="req-sync-rw-cancel",
        )
    )
    await asyncio.wait_for(started.wait(), timeout=2.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await service.aclose()
    await tracer.aclose()

    rw_res = [r for k, r in quota_repo.by_key.items() if k.startswith("rw:")]
    assert len(rw_res) == 1
    assert rw_res[0].status == "settled"
    assert rw_res[0].resolution_reason in {"rewrite_cancelled", "rewrite_aborted_conservative"}
