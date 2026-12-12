"""Chat orchestration service coordinating idempotency, quotas, RAG graph, and turns."""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any, Protocol
from uuid import UUID, uuid4

from documind.core.errors import (
    ConflictError,
    DocuMindError,
    LeaseLostError,
    ServiceUnavailableError,
)
from documind.core.logging import get_logger
from documind.core.settings import Settings
from documind.core.telemetry import (
    build_pipeline_version,
    compute_question_hmac,
    estimate_llm_cost_usd,
    estimate_turn_llm_cost_usd,
)
from documind.domain.fakes import FakeLLM
from documind.domain.models import (
    ChatResultDTO,
    ChatStreamEventDTO,
    CitationDTO,
    ConversationMessageDTO,
    ConversationSummaryDTO,
    HttpIdempotencyClaimDTO,
    TokenReservationDTO,
)
from documind.domain.ports import LLM
from documind.observability import NOOP_TRACER, ObservabilityTracer
from documind.rag.citations import validate_citations
from documind.rag.graph import RetrievalRunner, build_rag_graph, build_rag_pre_gen_graph
from documind.rag.prompts import (
    NO_EVIDENCE_TEXT,
    PROMPT_VERSION,
    build_rag_messages,
    estimate_fallback_settlement_tokens,
    estimate_pre_retrieval_reservation,
    estimate_tight_dispatch_reservation,
    validate_question,
)
from documind.rag.rewrite import RewriteResult, derive_rewrite_reservation_key
from documind.rag.state import RagState
from documind.services.retrieval_service import (
    reset_retrieval_stage_callback,
    set_retrieval_stage_callback,
)
from documind.storage.conversation_repository import ConversationRepository
from documind.storage.idempotency_repository import (
    HttpIdempotencyRepository,
    compute_request_fingerprint,
)
from documind.storage.quota_repository import UsageQuotaRepository

logger = get_logger(__name__)


def _derive_reservation_idempotency_key(
    *,
    user_id: UUID,
    workspace_id: UUID,
    usage_date_iso: str,
    http_key: str | None,
) -> str:
    if http_key is None:
        return str(uuid4())
    raw = f"{user_id}:{workspace_id}:{usage_date_iso}:{http_key}".encode()
    return f"chat:{hashlib.sha256(raw).hexdigest()}"


def _citations_from_json(raw: Any) -> list[CitationDTO]:
    if not isinstance(raw, list):
        return []
    out: list[CitationDTO] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        out.append(
            CitationDTO(
                citation_index=int(item["citation_index"]),
                chunk_id=UUID(str(item["chunk_id"])),
                document_id=UUID(str(item["document_id"])),
                filename=item.get("filename"),
                source_url=item.get("source_url"),
                page=item.get("page"),
                heading=item.get("heading"),
            )
        )
    return out


def _normalize_optional_trace_id(raw: Any) -> str | None:
    if isinstance(raw, str):
        cleaned = raw.strip()
        return cleaned if cleaned else None
    return None


def _chat_result_from_replay(body: dict[str, Any]) -> ChatResultDTO:
    return ChatResultDTO(
        conversation_id=UUID(str(body["conversation_id"])),
        message_id=UUID(str(body["message_id"])),
        answer=str(body["answer"]),
        insufficient_evidence=bool(body["insufficient_evidence"]),
        citations=_citations_from_json(body.get("citations", [])),
        warnings=[str(w) for w in body.get("warnings", [])],
        degraded_branches=[str(b) for b in body.get("degraded_branches", [])],
        snapshot_max_seq=int(body["snapshot_max_seq"]),
        prompt_version=str(body.get("prompt_version", PROMPT_VERSION)),
        pipeline_version=str(body.get("pipeline_version", "phase6-v1")),
        latency_ms=float(body.get("latency_ms", 0.0)),
        trace_id=_normalize_optional_trace_id(body.get("trace_id")),
    )


def serialize_citations_json(citations: list[CitationDTO]) -> list[dict[str, Any]]:
    """Serialize verified CitationDTO records into canonical API/SSE JSON dicts."""
    return [
        {
            "citation_index": c.citation_index,
            "chunk_id": str(c.chunk_id),
            "document_id": str(c.document_id),
            "filename": c.filename,
            "source_url": c.source_url,
            "page": c.page,
            "heading": c.heading,
        }
        for c in citations
    ]


def _serialize_chat_response_dict(
    *,
    conversation_id: UUID,
    message_id: UUID,
    answer: str,
    insufficient_evidence: bool,
    citations: list[CitationDTO],
    warnings: list[str],
    degraded_branches: list[str],
    snapshot_max_seq: int,
    prompt_version: str,
    pipeline_version: str,
    latency_ms: float,
    trace_id: str | None = None,
) -> dict[str, Any]:
    return {
        "conversation_id": str(conversation_id),
        "message_id": str(message_id),
        "answer": answer,
        "insufficient_evidence": insufficient_evidence,
        "citations": serialize_citations_json(citations),
        "warnings": list(warnings),
        "degraded_branches": list(degraded_branches),
        "snapshot_max_seq": snapshot_max_seq,
        "prompt_version": prompt_version,
        "pipeline_version": pipeline_version,
        "latency_ms": latency_ms,
        "trace_id": trace_id,
    }


class _RewriteQuotaState(Protocol):
    user_id: UUID
    usage_date: date
    lease_lost: asyncio.Event
    rw_key: str
    rw_reservation: TokenReservationDTO | None
    rw_dispatched: bool
    rw_settled: bool
    rw_released: bool
    rw_prompt_tokens: int | None
    rw_completion_tokens: int | None
    rw_total_tokens: int | None


@dataclass(eq=False)
class _SyncRewriteState:
    user_id: UUID
    usage_date: date
    lease_lost: asyncio.Event
    rw_key: str
    rw_reservation: TokenReservationDTO | None = None
    rw_dispatched: bool = False
    rw_settled: bool = False
    rw_released: bool = False
    rw_prompt_tokens: int | None = None
    rw_completion_tokens: int | None = None
    rw_total_tokens: int | None = None


@dataclass(eq=False)
class PreparedChatStream:
    """Pre-flight verified streaming handle created prior to HTTP 200 SSE response."""

    workspace_id: UUID
    user_id: UUID
    clean_question: str
    conversation_id: UUID | None
    request_id: str
    trace_id: str | None
    usage_date: date
    started: float
    claim: HttpIdempotencyClaimDTO | None
    replay_result: ChatResultDTO | None = None
    reserve_ikey: str = ""
    rw_key: str = ""
    rw_prompt_tokens: int | None = None
    rw_completion_tokens: int | None = None
    rw_total_tokens: int | None = None
    history: list[ConversationMessageDTO] = field(default_factory=list)
    snapshot_max_seq: int = 0
    reservation: TokenReservationDTO | None = None
    rw_reservation: TokenReservationDTO | None = None
    reserve_attempted: bool = False
    dispatched: bool = False
    settled: bool = False
    released: bool = False
    rw_dispatched: bool = False
    rw_settled: bool = False
    rw_released: bool = False
    semaphore_acquired: bool = False
    committed: bool = False
    http_lease_expires_at: datetime | None = None
    lease_lost: asyncio.Event = field(default_factory=asyncio.Event)
    disconnect_event: asyncio.Event = field(default_factory=asyncio.Event)
    shutdown_event: asyncio.Event = field(default_factory=asyncio.Event)
    heartbeat_task: asyncio.Task[None] | None = None
    producer_task: asyncio.Task[None] | None = None


class ChatService:
    """Orchestrates leased idempotency, rate limits, quota admission, RAG graph, and turns."""

    def __init__(
        self,
        *,
        settings: Settings,
        retrieval_service: RetrievalRunner,
        llm: LLM,
        conversation_repo: ConversationRepository,
        quota_repo: UsageQuotaRepository,
        idempotency_repo: HttpIdempotencyRepository,
        rewrite_llm: LLM | None = None,
        pipeline_version: str | None = None,
        tracer: ObservabilityTracer = NOOP_TRACER,
    ) -> None:
        self._settings = settings
        self._retrieval_service = retrieval_service
        self._llm = llm
        self._rewrite_llm = rewrite_llm
        self._conversation_repo = conversation_repo
        self._quota_repo = quota_repo
        self._idempotency_repo = idempotency_repo
        self._tracer = tracer
        self._pipeline_version = (
            pipeline_version
            if pipeline_version is not None
            else build_pipeline_version(settings, prompt_version=PROMPT_VERSION)
        )
        self._llm_semaphore = asyncio.Semaphore(settings.llm_concurrency)
        self._active_tasks: set[asyncio.Task[Any]] = set()
        self._active_streams: set[PreparedChatStream] = set()
        self._closing = False

    def _track_task(self, task: asyncio.Task[Any]) -> None:
        self._active_tasks.add(task)
        task.add_done_callback(self._active_tasks.discard)

    def track_stream_task(self, task: asyncio.Task[Any]) -> None:
        """Track an active SSE stream producer task for graceful shutdown draining."""
        self._track_task(task)

    async def aclose(self) -> None:
        """Cancel and drain active heartbeat/chat/stream tasks, then close provider clients."""
        self._closing = True
        for stream_ctx in list(self._active_streams):
            stream_ctx.shutdown_event.set()
        pending = [t for t in list(self._active_tasks) if not t.done()]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._active_tasks.clear()
        self._active_streams.clear()
        for model_client in (self._llm, self._rewrite_llm):
            if model_client is None:
                continue
            aclose = getattr(model_client, "aclose", None)
            if callable(aclose):
                with suppress(Exception):
                    await aclose()

    async def _stop_stream_heartbeat(self, ctx: PreparedChatStream) -> None:
        task = ctx.heartbeat_task
        if task is None:
            return
        ctx.heartbeat_task = None
        if not task.done():
            task.cancel()
        with suppress(asyncio.CancelledError):
            await asyncio.shield(task)

    async def _run_stream_heartbeat(self, ctx: PreparedChatStream) -> None:
        active_claim = ctx.claim
        if active_claim is None:
            return
        try:
            while True:
                await asyncio.sleep(self._settings.http_heartbeat_interval_seconds)
                ok = await self._idempotency_repo.renew_pre_dispatch_lease(
                    claim_id=active_claim.id,
                    lease_token=active_claim.lease_token,
                    lease_generation=active_claim.lease_generation,
                    rolling_lease_seconds=self._settings.http_pre_dispatch_lease_seconds,
                    max_lifetime_seconds=self._settings.http_claim_max_lifetime_seconds,
                )
                if not ok:
                    ctx.lease_lost.set()
                    if ctx.producer_task is not None and not ctx.producer_task.done():
                        ctx.producer_task.cancel()
                    logger.warning(
                        "http_idempotency_heartbeat_lost",
                        claim_id=str(active_claim.id),
                        lease_generation=active_claim.lease_generation,
                        mode="stream",
                    )
                    return
        except asyncio.CancelledError:
            return

    def _resolve_effective_rewrite_llm(self) -> LLM | None:
        is_unscripted_fake_rewriter = (
            self._settings.llm_provider == "fake"
            and type(self._rewrite_llm) is FakeLLM
            and not self._rewrite_llm.has_custom_responses
        )
        if not self._settings.llm_rewrite_enabled or is_unscripted_fake_rewriter:
            return None
        return self._rewrite_llm

    def _make_rewrite_hooks(
        self,
        rw_ctx: _RewriteQuotaState,
    ) -> tuple[
        Callable[[str, list[dict[str, str]], int], Awaitable[float]],
        Callable[[str, RewriteResult], Awaitable[None]],
    ]:
        async def _before_rewrite(
            rw_key: str,
            _messages: list[dict[str, str]],
            reserved_tokens: int,
        ) -> float:
            if rw_ctx.lease_lost.is_set():
                raise ConflictError(
                    code="IDEMPOTENCY_CLAIM_ABANDONED",
                    message="HTTP idempotency lease lost before query rewrite.",
                )
            rw_res = await self._quota_repo.reserve_quota(
                user_id=rw_ctx.user_id,
                usage_date=rw_ctx.usage_date,
                idempotency_key=rw_key,
                reserve_tokens=reserved_tokens,
                daily_token_cap=self._settings.daily_token_cap,
                pre_dispatch_ttl_seconds=self._settings.quota_reservation_pre_dispatch_ttl_seconds,
            )
            rw_ctx.rw_reservation = rw_res
            if rw_res.status != "reserved":
                if rw_res.status == "released":
                    rw_ctx.rw_released = True
                raise ConflictError(
                    code="RESERVATION_NOT_REUSABLE",
                    message="Rewrite reservation is not reusable; submit a new request.",
                )
            dispatched_rw, rw_now = await self._quota_repo.mark_dispatched(
                reservation_id=rw_res.reservation_id,
                tight_reserve_tokens=reserved_tokens,
                daily_token_cap=self._settings.daily_token_cap,
                dispatch_ttl_seconds=self._settings.quota_reservation_dispatch_ttl_seconds,
                http_lease_expires_at=None,
                completion_safety_seconds=0.0,
            )
            rw_ctx.rw_dispatched = True
            remaining_rw = (dispatched_rw.expires_at - rw_now).total_seconds()
            return min(self._settings.llm_rewrite_timeout_seconds, max(0.05, remaining_rw))

        async def _on_rewrite_settled(_rw_key: str, result: RewriteResult) -> None:
            rw_ctx.rw_prompt_tokens = result.prompt_tokens
            rw_ctx.rw_completion_tokens = result.completion_tokens
            rw_ctx.rw_total_tokens = result.total_tokens
            if rw_ctx.rw_reservation is None or not rw_ctx.rw_dispatched or rw_ctx.rw_settled:
                return
            if result.fallback_reason in ("timeout", "provider_error", "cancelled"):
                await asyncio.shield(
                    self._quota_repo.settle_conservative(
                        reservation_id=rw_ctx.rw_reservation.reservation_id,
                        reason=f"rewrite_{result.fallback_reason}",
                    )
                )
                rw_ctx.rw_settled = True
                return

            if isinstance(result.total_tokens, int):
                rw_charged = result.total_tokens
            elif isinstance(result.prompt_tokens, int) and isinstance(
                result.completion_tokens, int
            ):
                rw_charged = result.prompt_tokens + result.completion_tokens
            else:
                rw_charged = int(result.fallback_tokens or 1)
            await asyncio.shield(
                self._quota_repo.settle_reservation(
                    reservation_id=rw_ctx.rw_reservation.reservation_id,
                    actual_tokens=rw_charged,
                    reason=(
                        "rewrite_usage_missing_estimate"
                        if result.provider_usage_missing
                        else "rewrite_provider_reported"
                    ),
                )
            )
            rw_ctx.rw_settled = True

        return _before_rewrite, _on_rewrite_settled

    async def _cleanup_rewrite_state(self, rw_ctx: _RewriteQuotaState) -> None:
        if rw_ctx.rw_reservation is not None and not rw_ctx.rw_settled and not rw_ctx.rw_released:
            if rw_ctx.rw_dispatched:
                with suppress(Exception):
                    await asyncio.shield(
                        self._quota_repo.settle_conservative(
                            reservation_id=rw_ctx.rw_reservation.reservation_id,
                            reason="rewrite_aborted_conservative",
                        )
                    )
                rw_ctx.rw_settled = True
            else:
                with suppress(Exception):
                    await asyncio.shield(
                        self._quota_repo.release_reservation(
                            reservation_id=rw_ctx.rw_reservation.reservation_id,
                            reason="rewrite_aborted_pre_dispatch",
                        )
                    )
                rw_ctx.rw_released = True

    async def _cleanup_stream_context(self, ctx: PreparedChatStream) -> None:
        if ctx.semaphore_acquired:
            self._llm_semaphore.release()
            ctx.semaphore_acquired = False
        await self._stop_stream_heartbeat(ctx)

        await self._cleanup_rewrite_state(ctx)

        if ctx.reservation is not None and not ctx.settled and not ctx.released:
            if ctx.dispatched:
                reason = (
                    "client_cancelled_post_dispatch"
                    if ctx.disconnect_event.is_set()
                    else "post_dispatch_conservative"
                )
                with suppress(Exception):
                    await asyncio.shield(
                        self._quota_repo.settle_conservative(
                            reservation_id=ctx.reservation.reservation_id,
                            reason=reason,
                        )
                    )
                ctx.settled = True
            else:
                with suppress(Exception):
                    await asyncio.shield(
                        self._quota_repo.release_reservation(
                            reservation_id=ctx.reservation.reservation_id,
                            reason="aborted_pre_dispatch",
                        )
                    )
                ctx.released = True
        elif ctx.reserve_attempted and not ctx.settled and not ctx.released:
            with suppress(Exception):
                await asyncio.shield(
                    self._quota_repo.release_reservation_by_key(
                        user_id=ctx.user_id,
                        usage_date=ctx.usage_date,
                        idempotency_key=ctx.reserve_ikey,
                        reason="aborted_pre_dispatch",
                    )
                )
            ctx.released = True

        if ctx.claim is not None and not ctx.committed and not ctx.lease_lost.is_set():
            with suppress(Exception):
                await asyncio.shield(
                    self._idempotency_repo.mark_failed(
                        claim_id=ctx.claim.id,
                        lease_token=ctx.claim.lease_token,
                        lease_generation=ctx.claim.lease_generation,
                    )
                )

    async def prepare_chat_stream(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        question: str,
        conversation_id: UUID | None = None,
        idempotency_key: str,
        request_id: str = "",
    ) -> PreparedChatStream:
        """Run pre-flight claim, snapshot, rate-limit, and quota checks before HTTP 200 SSE."""
        started = time.perf_counter()
        if self._closing:
            raise ServiceUnavailableError("Chat service is shutting down.", code="LLM_UNAVAILABLE")

        clean_question = validate_question(
            question,
            max_chars=self._settings.llm_max_question_chars,
            max_bytes=self._settings.llm_max_question_bytes,
        )
        usage_date = datetime.now(UTC).date()
        fingerprint = compute_request_fingerprint(
            workspace_id=workspace_id,
            conversation_id=conversation_id,
            question=clean_question,
            mode="stream",
        )
        claim, outcome = await self._idempotency_repo.acquire_or_lookup_claim(
            user_id=user_id,
            workspace_id=workspace_id,
            usage_date=usage_date,
            idempotency_key=idempotency_key,
            request_fingerprint=fingerprint,
            pre_dispatch_lease_seconds=self._settings.http_pre_dispatch_lease_seconds,
            quota_repo=self._quota_repo,
        )
        if outcome == "replay_completed":
            assert claim.response_body is not None
            replay = _chat_result_from_replay(claim.response_body)
            return PreparedChatStream(
                workspace_id=workspace_id,
                user_id=user_id,
                clean_question=clean_question,
                conversation_id=conversation_id,
                request_id=request_id,
                trace_id=replay.trace_id,
                usage_date=usage_date,
                started=started,
                claim=claim,
                replay_result=replay,
            )

        trace_id = str(uuid4())
        reserve_ikey = _derive_reservation_idempotency_key(
            user_id=user_id,
            workspace_id=workspace_id,
            usage_date_iso=usage_date.isoformat(),
            http_key=claim.idempotency_key,
        )
        ctx = PreparedChatStream(
            workspace_id=workspace_id,
            user_id=user_id,
            clean_question=clean_question,
            conversation_id=conversation_id,
            request_id=request_id,
            trace_id=trace_id,
            usage_date=usage_date,
            started=started,
            claim=claim,
            reserve_ikey=reserve_ikey,
            rw_key=derive_rewrite_reservation_key(reserve_ikey),
        )
        self._active_streams.add(ctx)
        hb_task = asyncio.create_task(self._run_stream_heartbeat(ctx))
        ctx.heartbeat_task = hb_task
        self._track_task(hb_task)

        try:
            history, snapshot_max_seq = await self._conversation_repo.load_snapshot(
                workspace_id=workspace_id,
                user_id=user_id,
                conversation_id=conversation_id,
                max_history_messages=self._settings.llm_max_history_messages,
                max_history_bytes=self._settings.llm_max_history_bytes,
            )
            ctx.history = history
            ctx.snapshot_max_seq = snapshot_max_seq

            await self._quota_repo.check_and_increment_chat_rate_limit(
                user_id=user_id,
                limit_per_min=self._settings.rate_limit_chat_per_min,
            )
            pre_reserve = estimate_pre_retrieval_reservation(
                question=clean_question,
                history=history,
                context_k=self._settings.context_k,
                max_history_turns=self._settings.llm_max_history_turns,
                max_history_bytes=self._settings.llm_max_history_bytes,
                max_question_chars=self._settings.llm_max_question_chars,
                max_question_bytes=self._settings.llm_max_question_bytes,
                max_context_bytes=self._settings.llm_max_context_bytes,
                max_tokens=self._settings.llm_max_tokens,
            )
            ctx.reserve_attempted = True
            reservation = await self._quota_repo.reserve_quota(
                user_id=user_id,
                usage_date=usage_date,
                idempotency_key=reserve_ikey,
                reserve_tokens=pre_reserve,
                daily_token_cap=self._settings.daily_token_cap,
                pre_dispatch_ttl_seconds=self._settings.quota_reservation_pre_dispatch_ttl_seconds,
            )
            ctx.reservation = reservation
            if reservation.status != "reserved":
                if reservation.status == "released":
                    ctx.released = True
                raise ConflictError(
                    code="RESERVATION_NOT_REUSABLE",
                    message="Reservation is no longer pre-dispatch; submit a new request.",
                )
            linked = await self._idempotency_repo.link_reservation(
                claim_id=claim.id,
                lease_token=claim.lease_token,
                lease_generation=claim.lease_generation,
                reservation_id=reservation.reservation_id,
            )
            if not linked:
                ctx.lease_lost.set()
                raise ConflictError(
                    code="IDEMPOTENCY_CLAIM_ABANDONED",
                    message="HTTP idempotency lease lost before streaming started.",
                )
            return ctx
        except BaseException:
            await self._cleanup_stream_context(ctx)
            self._active_streams.discard(ctx)
            raise

    async def abort_prepared_stream(self, ctx: PreparedChatStream) -> None:
        """Clean up an unconsumed or disconnected stream handle deterministically."""
        try:
            ctx.disconnect_event.set()
            if ctx.producer_task is not None and not ctx.producer_task.done():
                ctx.producer_task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await ctx.producer_task
            await self._cleanup_stream_context(ctx)
        finally:
            self._active_streams.discard(ctx)

    async def run_prepared_stream(
        self,
        ctx: PreparedChatStream,
        emit_event: Callable[[ChatStreamEventDTO], None],
    ) -> None:
        """Execute Steps 3–7 for a prepared SSE stream, emitting structured events cleanly."""
        if ctx.replay_result is not None:
            replay = ctx.replay_result
            emit_event(
                ChatStreamEventDTO(
                    "meta",
                    {
                        "request_id": ctx.request_id,
                        "mode": "stream",
                        "trace_id": replay.trace_id,
                    },
                )
            )
            emit_event(ChatStreamEventDTO("status", {"stage": "generating"}))
            emit_event(ChatStreamEventDTO("token", {"text": replay.answer}))
            emit_event(
                ChatStreamEventDTO(
                    "citations",
                    {
                        "citations": serialize_citations_json(replay.citations),
                        "warnings": list(replay.warnings),
                        "insufficient_evidence": replay.insufficient_evidence,
                    },
                )
            )
            emit_event(
                ChatStreamEventDTO(
                    "done",
                    {
                        "conversation_id": str(replay.conversation_id),
                        "message_id": str(replay.message_id),
                        "snapshot_max_seq": replay.snapshot_max_seq,
                        "prompt_version": replay.prompt_version,
                        "pipeline_version": replay.pipeline_version,
                        "latency_ms": replay.latency_ms,
                        "trace_id": replay.trace_id,
                    },
                )
            )
            logger.info(
                "chat_stream_replay",
                request_id=ctx.request_id,
                trace_id=replay.trace_id,
                workspace_id=str(ctx.workspace_id),
                conversation_id=str(replay.conversation_id),
                snapshot_max_seq=replay.snapshot_max_seq,
            )
            return

        if ctx.claim is None or ctx.reservation is None:
            raise ServiceUnavailableError(
                "Invalid streaming context state.", code="LLM_UNAVAILABLE"
            )

        ctx.producer_task = asyncio.current_task()
        trace_id = ctx.trace_id
        assert trace_id is not None
        pre_flight_ms = round((time.perf_counter() - ctx.started) * 1000.0, 2)
        question_len = len(ctx.clean_question)
        question_hmac = compute_question_hmac(ctx.clean_question, self._settings)
        rewrite_applied = False
        rewrite_fallback_reason: str | None = None
        ttft_ms: float | None = None
        rewrite_ms: float | None = None
        retrieval_ms: float | None = None
        rerank_ms: float = 0.0
        dense_ms: float = 0.0
        bm25_ms: float = 0.0
        pg_verify_ms: float = 0.0
        bm25_cache_hit: bool | None = None
        bm25_rebuild_ms: float | None = None
        index_version: int | None = None
        top_rerank_score: float | None = None
        rerank_min_score: float | None = self._settings.rerank_min_score
        stream_ms: float | None = None
        validate_ms: float | None = None
        settle_ms: float | None = None
        persist_ms: float | None = None
        rewrite_stage_started: float | None = None
        retrieval_stage_started: float | None = None
        stream_started: float | None = None
        pre_gen_started = time.perf_counter()

        root_meta: dict[str, Any] = {
            "request_id": ctx.request_id,
            "workspace_id": str(ctx.workspace_id),
            "conversation_id": str(ctx.conversation_id) if ctx.conversation_id else None,
            "mode": "stream",
            "pipeline_version": self._pipeline_version,
            "prompt_version": PROMPT_VERSION,
            "snapshot_max_seq": ctx.snapshot_max_seq,
            "history_turns": len(ctx.history),
            "question_len": question_len,
            "question_hmac": question_hmac,
        }

        with self._tracer.start_trace(
            name="rag.chat.stream",
            trace_id=trace_id,
            version=self._pipeline_version,
            metadata=root_meta,
        ) as root_span:
            try:
                with self._tracer.start_span(
                    name="chat.pre_flight",
                    metadata={
                        "workspace_id": str(ctx.workspace_id),
                        "snapshot_max_seq": ctx.snapshot_max_seq,
                        "history_turns": len(ctx.history),
                        "pre_flight_ms": pre_flight_ms,
                    },
                ):
                    pass

                emit_event(
                    ChatStreamEventDTO(
                        "meta",
                        {
                            "request_id": ctx.request_id,
                            "mode": "stream",
                            "trace_id": trace_id,
                        },
                    )
                )
                if ctx.disconnect_event.is_set() or ctx.shutdown_event.is_set():
                    raise asyncio.CancelledError
                if ctx.lease_lost.is_set():
                    raise ConflictError(
                        code="IDEMPOTENCY_CLAIM_ABANDONED",
                        message="HTTP idempotency lease lost before retrieval.",
                    )

                async def _on_stage(stage: str) -> None:
                    nonlocal rewrite_stage_started, retrieval_stage_started, rewrite_ms
                    if stage == "rewriting":
                        rewrite_stage_started = time.perf_counter()
                    elif stage == "retrieving":
                        now = time.perf_counter()
                        if rewrite_stage_started is not None and rewrite_ms is None:
                            rewrite_ms = round((now - rewrite_stage_started) * 1000.0, 2)
                        retrieval_stage_started = now
                    if stage in ("rewriting", "retrieving", "reranking", "generating"):
                        emit_event(ChatStreamEventDTO("status", {"stage": stage}))

                _before_rewrite, _on_rewrite_settled = self._make_rewrite_hooks(ctx)
                effective_rewrite_llm = self._resolve_effective_rewrite_llm()
                pre_gen_graph = build_rag_pre_gen_graph(
                    retrieval_service=self._retrieval_service,
                    rewrite_llm=effective_rewrite_llm,
                    before_rewrite=_before_rewrite,
                    on_rewrite_settled=_on_rewrite_settled,
                    on_stage=_on_stage,
                    tracer=self._tracer,
                )
                initial_state: RagState = {
                    "workspace_id": ctx.workspace_id,
                    "user_id": ctx.user_id,
                    "conversation_id": ctx.conversation_id,
                    "question": ctx.clean_question,
                    "history": ctx.history,
                    "snapshot_max_seq": ctx.snapshot_max_seq,
                    "trace_id": trace_id,
                    "request_id": ctx.request_id,
                    "pipeline_version": self._pipeline_version,
                    "llm_provider": self._settings.llm_provider,
                    "rewrite_enabled": self._settings.llm_rewrite_enabled,
                    "rewrite_model": self._settings.effective_rewrite_model,
                    "rewrite_timeout_seconds": self._settings.llm_rewrite_timeout_seconds,
                    "rewrite_max_tokens": self._settings.llm_rewrite_max_tokens,
                    "rewrite_key": ctx.rw_key,
                }
                cb_token = set_retrieval_stage_callback(_on_stage)
                try:
                    pre_out: dict[str, Any] = await pre_gen_graph.ainvoke(initial_state)
                finally:
                    reset_retrieval_stage_callback(cb_token)

                pre_gen_ms = round((time.perf_counter() - pre_gen_started) * 1000.0, 2)
                if retrieval_stage_started is not None:
                    retrieval_ms = round(
                        (time.perf_counter() - retrieval_stage_started) * 1000.0, 2
                    )
                else:
                    raw_ret_ms = pre_out.get("retrieval_ms")
                    if isinstance(raw_ret_ms, (int, float)):
                        retrieval_ms = float(raw_ret_ms)
                raw_rw_ms = pre_out.get("rewrite_ms")
                if rewrite_ms is None and isinstance(raw_rw_ms, (int, float)):
                    rewrite_ms = float(raw_rw_ms)
                index_version = pre_out.get("index_version")
                rerank_ms = float(pre_out.get("rerank_ms") or 0.0)
                dense_ms = float(pre_out.get("dense_ms") or 0.0)
                bm25_ms = float(pre_out.get("bm25_ms") or 0.0)
                pg_verify_ms = float(pre_out.get("pg_verify_ms") or 0.0)
                bm25_cache_hit = pre_out.get("bm25_cache_hit")
                bm25_rebuild_ms = pre_out.get("bm25_rebuild_ms")
                top_rerank_score = pre_out.get("top_rerank_score")
                rerank_min_score = pre_out.get("rerank_min_score", self._settings.rerank_min_score)
                rewrite_applied = bool(pre_out.get("rewrite_applied", False))
                raw_fb = pre_out.get("rewrite_fallback_reason")
                rewrite_fallback_reason = str(raw_fb) if raw_fb is not None else None
                passages = list(pre_out.get("context_passages", []))
                degraded_branches = [str(b) for b in pre_out.get("degraded_branches", [])]
                has_relevant = bool(pre_out.get("has_relevant_evidence")) and bool(passages)

                if not has_relevant:
                    await self._stop_stream_heartbeat(ctx)
                    if ctx.lease_lost.is_set():
                        raise ConflictError(
                            code="IDEMPOTENCY_CLAIM_ABANDONED",
                            message="HTTP idempotency lease lost before response persistence.",
                        )
                    with self._tracer.start_span(
                        name="rag.no_evidence",
                        metadata={
                            "workspace_id": str(ctx.workspace_id),
                            "snapshot_max_seq": ctx.snapshot_max_seq,
                            "degraded_branches": degraded_branches,
                            "has_relevant_evidence": False,
                            "insufficient_evidence": True,
                        },
                    ):
                        pass
                    with self._tracer.start_span(
                        name="chat.settlement",
                        metadata={"workspace_id": str(ctx.workspace_id)},
                    ) as settle_span:
                        settle_started = time.perf_counter()
                        await self._quota_repo.release_reservation(
                            reservation_id=ctx.reservation.reservation_id,
                            reason="no_evidence",
                        )
                        settle_ms = round((time.perf_counter() - settle_started) * 1000.0, 2)
                        ctx.released = True
                        settle_span.update(metadata={"settle_ms": settle_ms, "status": "released"})
                    answer = NO_EVIDENCE_TEXT
                    insufficient_evidence = True
                    citations: list[CitationDTO] = []
                    warnings: list[str] = []
                    prompt_tokens: int | None = None
                    completion_tokens: int | None = None
                    stream_raw_changed = False
                    streamed_no_evidence = True
                else:
                    streamed_no_evidence = False
                    messages = build_rag_messages(
                        question=ctx.clean_question,
                        passages=passages,
                        history=ctx.history,
                        context_k=self._settings.context_k,
                        max_history_turns=self._settings.llm_max_history_turns,
                        max_history_bytes=self._settings.llm_max_history_bytes,
                        max_question_chars=self._settings.llm_max_question_chars,
                        max_question_bytes=self._settings.llm_max_question_bytes,
                        max_context_bytes=self._settings.llm_max_context_bytes,
                    )
                    tight_reserve = estimate_tight_dispatch_reservation(
                        messages,
                        max_tokens=self._settings.llm_max_tokens,
                    )

                    await self._llm_semaphore.acquire()
                    ctx.semaphore_acquired = True
                    await self._stop_stream_heartbeat(ctx)
                    if ctx.lease_lost.is_set():
                        raise ConflictError(
                            code="IDEMPOTENCY_CLAIM_ABANDONED",
                            message="HTTP idempotency lease lost prior to provider dispatch.",
                        )
                    if ctx.disconnect_event.is_set() or ctx.shutdown_event.is_set():
                        raise asyncio.CancelledError

                    fence = await self._idempotency_repo.begin_dispatch(
                        claim_id=ctx.claim.id,
                        lease_token=ctx.claim.lease_token,
                        lease_generation=ctx.claim.lease_generation,
                        reservation_id=ctx.reservation.reservation_id,
                        dispatch_lease_seconds=self._settings.http_dispatch_lease_seconds,
                        max_lifetime_seconds=self._settings.http_claim_max_lifetime_seconds,
                        llm_timeout_seconds=self._settings.llm_stream_timeout_seconds,
                        completion_safety_seconds=self._settings.llm_completion_safety_seconds,
                    )
                    if fence is None:
                        ctx.lease_lost.set()
                        raise ConflictError(
                            code="IDEMPOTENCY_CLAIM_ABANDONED",
                            message=(
                                "HTTP claim lease expired or remaining lifetime cannot cover "
                                "stream timeout plus completion budget."
                            ),
                        )
                    http_lease_expires_at, _fence_now = fence
                    ctx.http_lease_expires_at = http_lease_expires_at

                    dispatched_res, disp_now = await self._quota_repo.mark_dispatched(
                        reservation_id=ctx.reservation.reservation_id,
                        tight_reserve_tokens=tight_reserve,
                        daily_token_cap=self._settings.daily_token_cap,
                        dispatch_ttl_seconds=self._settings.quota_reservation_dispatch_ttl_seconds,
                        http_lease_expires_at=http_lease_expires_at,
                        completion_safety_seconds=self._settings.llm_completion_safety_seconds,
                    )
                    ctx.dispatched = True

                    safety = self._settings.llm_completion_safety_seconds
                    res_window = (dispatched_res.expires_at - disp_now).total_seconds() - safety
                    lease_window = (http_lease_expires_at - disp_now).total_seconds() - safety
                    effective_stream_timeout = min(
                        self._settings.llm_stream_timeout_seconds,
                        res_window,
                        lease_window,
                    )
                    if effective_stream_timeout <= 0.0:
                        raise ServiceUnavailableError(
                            (
                                "Insufficient remaining lease/TTL window to invoke "
                                "streaming LLM safely."
                            ),
                            code="LLM_UNAVAILABLE",
                        )

                    emit_event(ChatStreamEventDTO("status", {"stage": "generating"}))
                    stream_started = time.perf_counter()
                    raw_parts: list[str] = []
                    prompt_tokens = None
                    completion_tokens = None
                    total_tokens: int | None = None

                    answer_model = self._settings.effective_llm_answer_model
                    with self._tracer.start_generation(
                        name="rag.generation",
                        model=answer_model,
                        metadata={
                            "workspace_id": str(ctx.workspace_id),
                            "llm_provider": self._settings.llm_provider,
                            "context_passages_count": len(passages),
                            "history_turns": len(ctx.history),
                        },
                    ) as gen_span:
                        raw_iter = self._llm.stream_with_usage(
                            messages,
                            model=answer_model,
                            timeout=effective_stream_timeout,
                            max_tokens=self._settings.llm_max_tokens,
                            idle_timeout=self._settings.llm_stream_idle_timeout_seconds,
                        )
                        try:
                            async for chunk in raw_iter:
                                if ctx.disconnect_event.is_set() or ctx.shutdown_event.is_set():
                                    raise asyncio.CancelledError
                                if chunk.delta:
                                    if ttft_ms is None:
                                        ttft_ms = round(
                                            (time.perf_counter() - stream_started) * 1000.0, 2
                                        )
                                    raw_parts.append(chunk.delta)
                                    emit_event(ChatStreamEventDTO("token", {"text": chunk.delta}))
                                if chunk.usage is not None:
                                    if chunk.usage.prompt_tokens is not None:
                                        prompt_tokens = chunk.usage.prompt_tokens
                                    if chunk.usage.completion_tokens is not None:
                                        completion_tokens = chunk.usage.completion_tokens
                                    if chunk.usage.total_tokens is not None:
                                        total_tokens = chunk.usage.total_tokens
                        except asyncio.CancelledError:
                            gen_span.update(
                                level="WARNING",
                                status_message="cancelled",
                                metadata={
                                    "ttft_ms": ttft_ms,
                                    "stream_ms": round(
                                        (time.perf_counter() - stream_started) * 1000.0, 2
                                    ),
                                    "status": "aborted",
                                },
                            )
                            raise
                        except Exception as exc:
                            gen_span.update(
                                level="ERROR",
                                status_message=type(exc).__name__,
                                metadata={
                                    "ttft_ms": ttft_ms,
                                    "stream_ms": round(
                                        (time.perf_counter() - stream_started) * 1000.0, 2
                                    ),
                                    "error_type": type(exc).__name__,
                                    "error_code": getattr(exc, "code", None),
                                },
                            )
                            raise
                        finally:
                            aclose_iter = getattr(raw_iter, "aclose", None)
                            if callable(aclose_iter):
                                with suppress(Exception):
                                    await asyncio.shield(aclose_iter())

                        if ctx.semaphore_acquired:
                            self._llm_semaphore.release()
                            ctx.semaphore_acquired = False

                        stream_ms = round((time.perf_counter() - stream_started) * 1000.0, 2)
                        gen_usage_missing = (
                            prompt_tokens is None
                            and completion_tokens is None
                            and total_tokens is None
                        )
                        gen_cost_usd = estimate_llm_cost_usd(
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                            input_cost_per_1m=self._settings.llm_input_cost_per_1m_tokens,
                            output_cost_per_1m=self._settings.llm_output_cost_per_1m_tokens,
                        )
                        gen_span.update(
                            metadata={
                                "ttft_ms": ttft_ms,
                                "stream_ms": stream_ms,
                                "provider_usage_missing": gen_usage_missing,
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": completion_tokens,
                                "total_tokens": total_tokens,
                                "estimated_cost_usd": gen_cost_usd,
                            },
                            usage_details={
                                "input": prompt_tokens,
                                "output": completion_tokens,
                                "total": total_tokens,
                            },
                            cost_details=(
                                {"total": gen_cost_usd} if gen_cost_usd is not None else None
                            ),
                        )

                    raw_answer = "".join(raw_parts)
                    with self._tracer.start_span(
                        name="rag.citations",
                        metadata={
                            "workspace_id": str(ctx.workspace_id),
                            "strict_citations": self._settings.llm_strict_citations,
                        },
                    ) as cit_span:
                        validate_started = time.perf_counter()
                        validation = validate_citations(
                            raw_answer,
                            passages,
                            strict_citations=self._settings.llm_strict_citations,
                        )
                        validate_ms = round((time.perf_counter() - validate_started) * 1000.0, 2)
                        answer = validation.answer
                        citations = list(validation.citations)
                        insufficient_evidence = validation.insufficient_evidence
                        warnings = list(validation.warnings)
                        stream_raw_changed = answer != raw_answer
                        cit_span.update(
                            metadata={
                                "citation_count": len(citations),
                                "warnings": warnings,
                                "insufficient_evidence": insufficient_evidence,
                                "answer_modified": stream_raw_changed,
                                "validate_ms": validate_ms,
                            }
                        )

                    usage_missing = (
                        prompt_tokens is None and completion_tokens is None and total_tokens is None
                    )
                    if isinstance(total_tokens, int):
                        charged_tokens = total_tokens
                    elif isinstance(prompt_tokens, int) and isinstance(completion_tokens, int):
                        charged_tokens = prompt_tokens + completion_tokens
                    else:
                        charged_tokens = estimate_fallback_settlement_tokens(messages, raw_answer)
                        usage_missing = True

                    with self._tracer.start_span(
                        name="chat.settlement",
                        metadata={"workspace_id": str(ctx.workspace_id)},
                    ) as settle_span:
                        settle_started = time.perf_counter()
                        _settled_dto, already_settled = await self._quota_repo.settle_reservation(
                            reservation_id=ctx.reservation.reservation_id,
                            actual_tokens=charged_tokens,
                            reason=(
                                "provider_usage_missing_estimate"
                                if usage_missing
                                else "provider_reported"
                            ),
                        )
                        settle_ms = round((time.perf_counter() - settle_started) * 1000.0, 2)
                        ctx.settled = True
                        settle_span.update(
                            metadata={
                                "settle_ms": settle_ms,
                                "status": "settled",
                                "provider_usage_missing": usage_missing,
                                "total_tokens": charged_tokens,
                            }
                        )
                        if already_settled:
                            raise ServiceUnavailableError(
                                (
                                    "Quota reservation already reconciled conservatively "
                                    "prior to completion."
                                ),
                                code="LLM_UNAVAILABLE",
                            )

                # Step 7: Atomic conversation persistence + HTTP idempotency completion proof
                latency_ms = round((time.perf_counter() - ctx.started) * 1000.0, 2)

                def _build_stream_body(
                    persisted_conv_id: UUID, persisted_msg_id: UUID
                ) -> dict[str, Any]:
                    return _serialize_chat_response_dict(
                        conversation_id=persisted_conv_id,
                        message_id=persisted_msg_id,
                        answer=answer,
                        insufficient_evidence=insufficient_evidence,
                        citations=citations,
                        warnings=warnings,
                        degraded_branches=degraded_branches,
                        snapshot_max_seq=ctx.snapshot_max_seq,
                        prompt_version=PROMPT_VERSION,
                        pipeline_version=self._pipeline_version,
                        latency_ms=latency_ms,
                        trace_id=trace_id,
                    )

                proof = (
                    ctx.claim.id,
                    ctx.claim.lease_token,
                    ctx.claim.lease_generation,
                    _build_stream_body,
                )
                with self._tracer.start_span(
                    name="chat.persistence",
                    metadata={"workspace_id": str(ctx.workspace_id)},
                ) as persist_span:
                    try:
                        persist_started = time.perf_counter()
                        (
                            persisted_conv_id,
                            _user_msg_id,
                            assistant_msg_id,
                            _final_seq,
                        ) = await self._conversation_repo.persist_turn(
                            workspace_id=ctx.workspace_id,
                            user_id=ctx.user_id,
                            conversation_id=ctx.conversation_id,
                            question=ctx.clean_question,
                            answer=answer,
                            citations=citations,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                            prompt_version=PROMPT_VERSION,
                            pipeline_version=self._pipeline_version,
                            trace_id=trace_id,
                            http_claim_proof=proof,
                        )
                        persist_ms = round((time.perf_counter() - persist_started) * 1000.0, 2)
                        ctx.committed = True
                        persist_span.update(
                            metadata={
                                "conversation_id": str(persisted_conv_id),
                                "message_id": str(assistant_msg_id),
                                "snapshot_max_seq": ctx.snapshot_max_seq,
                                "persist_ms": persist_ms,
                            }
                        )
                    except LeaseLostError as exc:
                        ctx.lease_lost.set()
                        persist_span.update(
                            level="ERROR",
                            status_message="IDEMPOTENCY_CLAIM_ABANDONED",
                            metadata={
                                "error_type": "LeaseLostError",
                                "error_code": "IDEMPOTENCY_CLAIM_ABANDONED",
                            },
                        )
                        await self._idempotency_repo.fence_expired_claim(
                            claim_id=ctx.claim.id,
                            lease_token=ctx.claim.lease_token,
                            lease_generation=ctx.claim.lease_generation,
                        )
                        raise ConflictError(
                            code="IDEMPOTENCY_CLAIM_ABANDONED",
                            message=(
                                "HTTP idempotency lease expired prior to persistence commit; "
                                "no messages were saved."
                            ),
                        ) from exc

                if streamed_no_evidence:
                    emit_event(ChatStreamEventDTO("token", {"text": NO_EVIDENCE_TEXT}))

                citations_payload: dict[str, Any] = {
                    "citations": serialize_citations_json(citations),
                    "warnings": list(warnings),
                    "insufficient_evidence": insufficient_evidence,
                }
                if stream_raw_changed:
                    citations_payload["final_answer"] = answer
                emit_event(ChatStreamEventDTO("citations", citations_payload))
                emit_event(
                    ChatStreamEventDTO(
                        "done",
                        {
                            "conversation_id": str(persisted_conv_id),
                            "message_id": str(assistant_msg_id),
                            "snapshot_max_seq": ctx.snapshot_max_seq,
                            "prompt_version": PROMPT_VERSION,
                            "pipeline_version": self._pipeline_version,
                            "latency_ms": latency_ms,
                            "trace_id": trace_id,
                        },
                    )
                )
                estimated_cost_usd = estimate_turn_llm_cost_usd(
                    self._settings,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    rewrite_prompt_tokens=ctx.rw_prompt_tokens,
                    rewrite_completion_tokens=ctx.rw_completion_tokens,
                )
                root_span.update(
                    metadata={
                        "conversation_id": str(persisted_conv_id),
                        "message_id": str(assistant_msg_id),
                        "index_version": index_version,
                        "status": "completed",
                        "insufficient_evidence": insufficient_evidence,
                        "citation_count": len(citations),
                        "degraded_branches": degraded_branches,
                        "warnings": warnings,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "rewrite_prompt_tokens": ctx.rw_prompt_tokens,
                        "rewrite_completion_tokens": ctx.rw_completion_tokens,
                        "estimated_cost_usd": estimated_cost_usd,
                        "top_rerank_score": top_rerank_score,
                        "rerank_min_score": rerank_min_score,
                        "pre_flight_ms": pre_flight_ms,
                        "pre_gen_ms": pre_gen_ms,
                        "rewrite_ms": rewrite_ms,
                        "retrieval_ms": retrieval_ms,
                        "rerank_ms": rerank_ms,
                        "ttft_ms": ttft_ms,
                        "stream_ms": stream_ms,
                        "validate_ms": validate_ms,
                        "settle_ms": settle_ms,
                        "persist_ms": persist_ms,
                        "latency_ms": latency_ms,
                    }
                )
                log_fields: dict[str, Any] = {
                    "request_id": ctx.request_id,
                    "trace_id": trace_id,
                    "workspace_id": str(ctx.workspace_id),
                    "conversation_id": str(persisted_conv_id),
                    "snapshot_max_seq": ctx.snapshot_max_seq,
                    "index_version": index_version,
                    "llm_provider": self._settings.llm_provider,
                    "model": self._settings.effective_llm_answer_model,
                    "rewrite_model": (
                        self._settings.effective_rewrite_model
                        if self._settings.llm_rewrite_enabled
                        else None
                    ),
                    "question_len": question_len,
                    "rewrite_applied": rewrite_applied,
                    "rewrite_fallback_reason": rewrite_fallback_reason,
                    "insufficient_evidence": insufficient_evidence,
                    "citation_count": len(citations),
                    "degraded_branches": degraded_branches,
                    "warnings": warnings,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "rewrite_prompt_tokens": ctx.rw_prompt_tokens,
                    "rewrite_completion_tokens": ctx.rw_completion_tokens,
                    "estimated_cost_usd": estimated_cost_usd,
                    "top_rerank_score": top_rerank_score,
                    "rerank_min_score": rerank_min_score,
                    "dense_ms": dense_ms,
                    "bm25_ms": bm25_ms,
                    "pg_verify_ms": pg_verify_ms,
                    "bm25_cache_hit": bm25_cache_hit,
                    "bm25_rebuild_ms": bm25_rebuild_ms,
                    "prompt_version": PROMPT_VERSION,
                    "pipeline_version": self._pipeline_version,
                    "pre_gen_ms": pre_gen_ms,
                    "rewrite_ms": rewrite_ms,
                    "retrieval_ms": retrieval_ms,
                    "rerank_ms": rerank_ms,
                    "ttft_ms": ttft_ms,
                    "stream_ms": stream_ms,
                    "validate_ms": validate_ms,
                    "settle_ms": settle_ms,
                    "persist_ms": persist_ms,
                    "latency_ms": latency_ms,
                }
                if question_hmac is not None:
                    log_fields["question_hmac"] = question_hmac
                logger.info("chat_stream_completed", **log_fields)
            except asyncio.CancelledError:
                await self._cleanup_stream_context(ctx)
                abort_reason = (
                    "lease_lost"
                    if ctx.lease_lost.is_set()
                    else "shutdown"
                    if ctx.shutdown_event.is_set()
                    else "client_cancelled"
                )
                abort_latency_ms = round((time.perf_counter() - ctx.started) * 1000.0, 2)
                root_span.update(
                    level="WARNING",
                    status_message=abort_reason,
                    metadata={
                        "status": "aborted",
                        "abort_reason": abort_reason,
                        "ttft_ms": ttft_ms,
                        "latency_ms": abort_latency_ms,
                    },
                )
                abort_fields: dict[str, Any] = {
                    "request_id": ctx.request_id,
                    "trace_id": trace_id,
                    "workspace_id": str(ctx.workspace_id),
                    "pipeline_version": self._pipeline_version,
                    "prompt_version": PROMPT_VERSION,
                    "question_len": question_len,
                    "dispatched": ctx.dispatched,
                    "reason": abort_reason,
                    "latency_ms": abort_latency_ms,
                }
                if question_hmac is not None:
                    abort_fields["question_hmac"] = question_hmac
                logger.info("chat_stream_aborted", **abort_fields)
                if ctx.lease_lost.is_set():
                    emit_event(
                        ChatStreamEventDTO(
                            "error",
                            {
                                "code": "IDEMPOTENCY_CLAIM_ABANDONED",
                                "message": (
                                    "HTTP idempotency lease expired during stream processing."
                                ),
                                "retry_after": None,
                            },
                        )
                    )
                    return
                if ctx.shutdown_event.is_set() and not ctx.disconnect_event.is_set():
                    emit_event(
                        ChatStreamEventDTO(
                            "error",
                            {
                                "code": "LLM_UNAVAILABLE",
                                "message": (
                                    "Stream interrupted because the server is shutting down."
                                ),
                                "retry_after": None,
                            },
                        )
                    )
                    return
                raise
            except DocuMindError as exc:
                await self._cleanup_stream_context(ctx)
                fail_latency_ms = round((time.perf_counter() - ctx.started) * 1000.0, 2)
                root_span.update(
                    level="ERROR",
                    status_message=exc.code,
                    metadata={
                        "status": "error",
                        "error_code": exc.code,
                        "error_type": type(exc).__name__,
                        "ttft_ms": ttft_ms,
                        "latency_ms": fail_latency_ms,
                    },
                )
                logger.warning(
                    "chat_stream_failed",
                    request_id=ctx.request_id,
                    trace_id=trace_id,
                    workspace_id=str(ctx.workspace_id),
                    error_code=exc.code,
                    latency_ms=fail_latency_ms,
                )
                retry_after = exc.detail.get("retry_after")
                emit_event(
                    ChatStreamEventDTO(
                        "error",
                        {
                            "code": exc.code,
                            "message": exc.message,
                            "retry_after": (
                                max(1, int(retry_after)) if retry_after is not None else None
                            ),
                        },
                    )
                )
            except Exception as exc:
                await self._cleanup_stream_context(ctx)
                err_latency_ms = round((time.perf_counter() - ctx.started) * 1000.0, 2)
                root_span.update(
                    level="ERROR",
                    status_message=type(exc).__name__,
                    metadata={
                        "status": "error",
                        "error_code": "INTERNAL",
                        "error_type": type(exc).__name__,
                        "ttft_ms": ttft_ms,
                        "latency_ms": err_latency_ms,
                    },
                )
                logger.warning(
                    "chat_stream_unexpected_error",
                    request_id=ctx.request_id,
                    trace_id=trace_id,
                    workspace_id=str(ctx.workspace_id),
                    error_type=type(exc).__name__,
                    latency_ms=err_latency_ms,
                )
                emit_event(
                    ChatStreamEventDTO(
                        "error",
                        {
                            "code": "INTERNAL",
                            "message": "An unexpected error occurred.",
                            "retry_after": None,
                        },
                    )
                )
            finally:
                await self._cleanup_stream_context(ctx)
                self._active_streams.discard(ctx)

    async def chat(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        question: str,
        conversation_id: UUID | None = None,
        idempotency_key: str | None = None,
        request_id: str = "",
    ) -> ChatResultDTO:
        """Execute a complete non-streaming grounded RAG turn with quota and lease safety."""
        started = time.perf_counter()
        if self._closing:
            raise ServiceUnavailableError("Chat service is shutting down.", code="LLM_UNAVAILABLE")
        clean_question = validate_question(
            question,
            max_chars=self._settings.llm_max_question_chars,
            max_bytes=self._settings.llm_max_question_bytes,
        )
        question_len = len(clean_question)
        question_hmac = compute_question_hmac(clean_question, self._settings)
        usage_date = datetime.now(UTC).date()

        claim: HttpIdempotencyClaimDTO | None = None
        if idempotency_key is not None:
            fingerprint = compute_request_fingerprint(
                workspace_id=workspace_id,
                conversation_id=conversation_id,
                question=clean_question,
            )
            claim, outcome = await self._idempotency_repo.acquire_or_lookup_claim(
                user_id=user_id,
                workspace_id=workspace_id,
                usage_date=usage_date,
                idempotency_key=idempotency_key,
                request_fingerprint=fingerprint,
                pre_dispatch_lease_seconds=self._settings.http_pre_dispatch_lease_seconds,
                quota_repo=self._quota_repo,
            )
            if outcome == "replay_completed":
                assert claim.response_body is not None
                replay = _chat_result_from_replay(claim.response_body)
                logger.info(
                    "chat_turn_replay",
                    request_id=request_id,
                    trace_id=replay.trace_id,
                    workspace_id=str(workspace_id),
                    conversation_id=str(replay.conversation_id),
                    snapshot_max_seq=replay.snapshot_max_seq,
                )
                return replay

        trace_id = str(uuid4())
        reserve_ikey = _derive_reservation_idempotency_key(
            user_id=user_id,
            workspace_id=workspace_id,
            usage_date_iso=usage_date.isoformat(),
            http_key=claim.idempotency_key if claim is not None else None,
        )

        reservation: TokenReservationDTO | None = None
        reserve_attempted = False
        dispatched = False
        settled = False
        released = False
        semaphore_acquired = False
        http_lease_expires_at: datetime | None = None
        lease_lost = asyncio.Event()
        rw_state = _SyncRewriteState(
            user_id=user_id,
            usage_date=usage_date,
            lease_lost=lease_lost,
            rw_key=derive_rewrite_reservation_key(reserve_ikey),
        )
        heartbeat_task: asyncio.Task[None] | None = None
        work_task: asyncio.Task[dict[str, Any]] | None = None
        snapshot_max_seq = 0
        committed = False
        pre_flight_ms: float | None = None
        settle_ms: float | None = None
        persist_ms: float | None = None

        async def _stop_heartbeat() -> None:
            nonlocal heartbeat_task
            task = heartbeat_task
            if task is None:
                return
            heartbeat_task = None
            if not task.done():
                task.cancel()
            with suppress(asyncio.CancelledError):
                await asyncio.shield(task)

        async def _run_heartbeat(active_claim: HttpIdempotencyClaimDTO) -> None:
            try:
                while True:
                    await asyncio.sleep(self._settings.http_heartbeat_interval_seconds)
                    ok = await self._idempotency_repo.renew_pre_dispatch_lease(
                        claim_id=active_claim.id,
                        lease_token=active_claim.lease_token,
                        lease_generation=active_claim.lease_generation,
                        rolling_lease_seconds=self._settings.http_pre_dispatch_lease_seconds,
                        max_lifetime_seconds=self._settings.http_claim_max_lifetime_seconds,
                    )
                    if not ok:
                        lease_lost.set()
                        if work_task is not None and not work_task.done():
                            work_task.cancel()
                        logger.warning(
                            "http_idempotency_heartbeat_lost",
                            claim_id=str(active_claim.id),
                            lease_generation=active_claim.lease_generation,
                        )
                        return
            except asyncio.CancelledError:
                return

        async def _cleanup_unsettled_state() -> None:
            nonlocal released, settled
            if semaphore_acquired:
                self._llm_semaphore.release()
            await _stop_heartbeat()
            await self._cleanup_rewrite_state(rw_state)
            if reservation is not None and not settled and not released:
                if dispatched:
                    with suppress(Exception):
                        await asyncio.shield(
                            self._quota_repo.settle_conservative(
                                reservation_id=reservation.reservation_id,
                                reason="post_dispatch_conservative",
                            )
                        )
                    settled = True
                else:
                    with suppress(Exception):
                        await asyncio.shield(
                            self._quota_repo.release_reservation(
                                reservation_id=reservation.reservation_id,
                                reason="aborted_pre_dispatch",
                            )
                        )
                    released = True
            elif reserve_attempted and not settled and not released:
                with suppress(Exception):
                    await asyncio.shield(
                        self._quota_repo.release_reservation_by_key(
                            user_id=user_id,
                            usage_date=usage_date,
                            idempotency_key=reserve_ikey,
                            reason="aborted_pre_dispatch",
                        )
                    )
                released = True
            if claim is not None and not committed and not lease_lost.is_set():
                with suppress(Exception):
                    await asyncio.shield(
                        self._idempotency_repo.mark_failed(
                            claim_id=claim.id,
                            lease_token=claim.lease_token,
                            lease_generation=claim.lease_generation,
                        )
                    )

        async def _execute_pre_dispatch_and_graph() -> dict[str, Any]:
            nonlocal reservation, reserve_attempted, dispatched, released, semaphore_acquired
            nonlocal http_lease_expires_at, snapshot_max_seq, pre_flight_ms, settle_ms

            with self._tracer.start_span(
                name="chat.pre_flight",
                metadata={"workspace_id": str(workspace_id)},
            ) as pre_flight_span:
                pf_started = time.perf_counter()
                try:
                    # Step 1: Snapshot history read (under active heartbeat)
                    history, snapshot_max_seq = await self._conversation_repo.load_snapshot(
                        workspace_id=workspace_id,
                        user_id=user_id,
                        conversation_id=conversation_id,
                        max_history_messages=self._settings.llm_max_history_messages,
                        max_history_bytes=self._settings.llm_max_history_bytes,
                    )

                    # Step 2: Rate limit + idempotent reservation admission + immediate linking
                    await self._quota_repo.check_and_increment_chat_rate_limit(
                        user_id=user_id,
                        limit_per_min=self._settings.rate_limit_chat_per_min,
                    )
                    pre_reserve = estimate_pre_retrieval_reservation(
                        question=clean_question,
                        history=history,
                        context_k=self._settings.context_k,
                        max_history_turns=self._settings.llm_max_history_turns,
                        max_history_bytes=self._settings.llm_max_history_bytes,
                        max_question_chars=self._settings.llm_max_question_chars,
                        max_question_bytes=self._settings.llm_max_question_bytes,
                        max_context_bytes=self._settings.llm_max_context_bytes,
                        max_tokens=self._settings.llm_max_tokens,
                    )
                    reserve_attempted = True
                    reservation = await self._quota_repo.reserve_quota(
                        user_id=user_id,
                        usage_date=usage_date,
                        idempotency_key=reserve_ikey,
                        reserve_tokens=pre_reserve,
                        daily_token_cap=self._settings.daily_token_cap,
                        pre_dispatch_ttl_seconds=self._settings.quota_reservation_pre_dispatch_ttl_seconds,
                    )
                    if reservation.status != "reserved":
                        if reservation.status == "released":
                            released = True
                        elif reservation.status == "settled":
                            settled_err = ConflictError(
                                code="RESERVATION_NOT_REUSABLE",
                                message="Reservation is no longer active; submit a new request.",
                            )
                            raise settled_err
                        else:
                            raise ConflictError(
                                code="RESERVATION_NOT_REUSABLE",
                                message=(
                                    "Reservation is no longer pre-dispatch; submit a new request."
                                ),
                            )
                    if claim is not None:
                        linked = await self._idempotency_repo.link_reservation(
                            claim_id=claim.id,
                            lease_token=claim.lease_token,
                            lease_generation=claim.lease_generation,
                            reservation_id=reservation.reservation_id,
                        )
                        if not linked:
                            lease_lost.set()
                            raise ConflictError(
                                code="IDEMPOTENCY_CLAIM_ABANDONED",
                                message="HTTP idempotency lease lost before retrieval.",
                            )
                    pre_flight_ms = round((time.perf_counter() - pf_started) * 1000.0, 2)
                    pre_flight_span.update(
                        metadata={
                            "snapshot_max_seq": snapshot_max_seq,
                            "history_turns": len(history),
                            "pre_flight_ms": pre_flight_ms,
                        }
                    )
                except Exception as exc:
                    pre_flight_ms = round((time.perf_counter() - pf_started) * 1000.0, 2)
                    pre_flight_span.update(
                        level="ERROR",
                        status_message=getattr(exc, "code", type(exc).__name__),
                        metadata={
                            "error_type": type(exc).__name__,
                            "error_code": getattr(exc, "code", None),
                            "pre_flight_ms": pre_flight_ms,
                        },
                    )
                    raise

            async def _on_no_evidence() -> None:
                nonlocal released, settle_ms
                await _stop_heartbeat()
                if lease_lost.is_set():
                    raise ConflictError(
                        code="IDEMPOTENCY_CLAIM_ABANDONED",
                        message="HTTP idempotency lease lost before response persistence.",
                    )
                assert reservation is not None
                with self._tracer.start_span(
                    name="chat.settlement",
                    metadata={"workspace_id": str(workspace_id)},
                ) as settle_span:
                    no_ev_started = time.perf_counter()
                    await self._quota_repo.release_reservation(
                        reservation_id=reservation.reservation_id,
                        reason="no_evidence",
                    )
                    settle_ms = round((time.perf_counter() - no_ev_started) * 1000.0, 2)
                    settle_span.update(
                        metadata={
                            "settle_ms": settle_ms,
                            "status": "released",
                            "total_tokens": 0,
                        }
                    )
                released = True

            async def _before_dispatch(
                _messages: list[dict[str, str]],
                tight_reserve_tokens: int,
            ) -> float:
                nonlocal dispatched, semaphore_acquired, http_lease_expires_at
                # Acquire LLM concurrency semaphore while heartbeat remains active
                await self._llm_semaphore.acquire()
                semaphore_acquired = True

                # Stop heartbeat cleanly and fence any prior lease loss before Step 4
                await _stop_heartbeat()
                if lease_lost.is_set():
                    raise ConflictError(
                        code="IDEMPOTENCY_CLAIM_ABANDONED",
                        message="HTTP idempotency lease lost prior to provider dispatch.",
                    )

                assert reservation is not None
                if claim is not None:
                    fence = await self._idempotency_repo.begin_dispatch(
                        claim_id=claim.id,
                        lease_token=claim.lease_token,
                        lease_generation=claim.lease_generation,
                        reservation_id=reservation.reservation_id,
                        dispatch_lease_seconds=self._settings.http_dispatch_lease_seconds,
                        max_lifetime_seconds=self._settings.http_claim_max_lifetime_seconds,
                        llm_timeout_seconds=self._settings.llm_timeout_seconds,
                        completion_safety_seconds=self._settings.llm_completion_safety_seconds,
                    )
                    if fence is None:
                        lease_lost.set()
                        raise ConflictError(
                            code="IDEMPOTENCY_CLAIM_ABANDONED",
                            message=(
                                "HTTP claim lease expired or remaining lifetime cannot cover "
                                "provider timeout plus completion budget."
                            ),
                        )
                    http_lease_expires_at, _fence_now = fence

                dispatched_res, disp_now = await self._quota_repo.mark_dispatched(
                    reservation_id=reservation.reservation_id,
                    tight_reserve_tokens=tight_reserve_tokens,
                    daily_token_cap=self._settings.daily_token_cap,
                    dispatch_ttl_seconds=self._settings.quota_reservation_dispatch_ttl_seconds,
                    http_lease_expires_at=http_lease_expires_at,
                    completion_safety_seconds=self._settings.llm_completion_safety_seconds,
                )
                dispatched = True

                safety = self._settings.llm_completion_safety_seconds
                res_window = (dispatched_res.expires_at - disp_now).total_seconds() - safety
                if http_lease_expires_at is not None:
                    lease_window = (http_lease_expires_at - disp_now).total_seconds() - safety
                    effective_timeout = min(
                        self._settings.llm_timeout_seconds,
                        res_window,
                        lease_window,
                    )
                else:
                    effective_timeout = min(self._settings.llm_timeout_seconds, res_window)

                if effective_timeout <= 0.0:
                    raise ServiceUnavailableError(
                        "Insufficient remaining lease/TTL window to invoke LLM safely.",
                        code="LLM_UNAVAILABLE",
                    )
                return effective_timeout

            _before_rewrite, _on_rewrite_settled = self._make_rewrite_hooks(rw_state)
            effective_rewrite_llm = self._resolve_effective_rewrite_llm()
            graph = build_rag_graph(
                retrieval_service=self._retrieval_service,
                llm=self._llm,
                rewrite_llm=effective_rewrite_llm,
                before_rewrite=_before_rewrite,
                on_rewrite_settled=_on_rewrite_settled,
                before_dispatch=_before_dispatch,
                on_no_evidence=_on_no_evidence,
                tracer=self._tracer,
            )
            initial_state: RagState = {
                "workspace_id": workspace_id,
                "user_id": user_id,
                "conversation_id": conversation_id,
                "question": clean_question,
                "history": history,
                "snapshot_max_seq": snapshot_max_seq,
                "trace_id": trace_id,
                "request_id": request_id,
                "pipeline_version": self._pipeline_version,
                "llm_provider": self._settings.llm_provider,
                "rewrite_enabled": self._settings.llm_rewrite_enabled,
                "rewrite_model": self._settings.effective_rewrite_model,
                "rewrite_timeout_seconds": self._settings.llm_rewrite_timeout_seconds,
                "rewrite_max_tokens": self._settings.llm_rewrite_max_tokens,
                "rewrite_key": rw_state.rw_key,
                "context_k": self._settings.context_k,
                "max_history_turns": self._settings.llm_max_history_turns,
                "max_history_bytes": self._settings.llm_max_history_bytes,
                "max_question_chars": self._settings.llm_max_question_chars,
                "max_question_bytes": self._settings.llm_max_question_bytes,
                "max_context_bytes": self._settings.llm_max_context_bytes,
                "max_tokens": self._settings.llm_max_tokens,
                "strict_citations": self._settings.llm_strict_citations,
                "model": self._settings.effective_llm_answer_model,
                "timeout_seconds": self._settings.llm_timeout_seconds,
            }
            output: dict[str, Any] = await graph.ainvoke(initial_state)
            return output

        root_meta: dict[str, Any] = {
            "request_id": request_id,
            "workspace_id": str(workspace_id),
            "conversation_id": str(conversation_id) if conversation_id else None,
            "mode": "sync",
            "pipeline_version": self._pipeline_version,
            "prompt_version": PROMPT_VERSION,
            "question_len": question_len,
            "question_hmac": question_hmac,
        }
        with self._tracer.start_trace(
            name="rag.chat",
            trace_id=trace_id,
            version=self._pipeline_version,
            metadata=root_meta,
        ) as root_span:
            try:
                work_task = asyncio.create_task(_execute_pre_dispatch_and_graph())
                self._track_task(work_task)
                if claim is not None:
                    heartbeat_task = asyncio.create_task(_run_heartbeat(claim))
                    self._track_task(heartbeat_task)

                try:
                    graph_output = await work_task
                except asyncio.CancelledError:
                    if lease_lost.is_set():
                        raise ConflictError(
                            code="IDEMPOTENCY_CLAIM_ABANDONED",
                            message=(
                                "HTTP idempotency lease expired during pre-dispatch processing."
                            ),
                        ) from None
                    raise
                finally:
                    if semaphore_acquired:
                        self._llm_semaphore.release()
                        semaphore_acquired = False
                    await _stop_heartbeat()

                # Step 6: Settle actual provider tokens (or missing-usage fallback) BEFORE Step 7
                if dispatched and not settled:
                    assert reservation is not None
                    usage_missing = bool(graph_output.get("provider_usage_missing", False))
                    p_tok = graph_output.get("prompt_tokens")
                    c_tok = graph_output.get("completion_tokens")
                    t_tok = graph_output.get("total_tokens")
                    if isinstance(t_tok, int):
                        charged_tokens = t_tok
                    elif isinstance(p_tok, int) and isinstance(c_tok, int):
                        charged_tokens = p_tok + c_tok
                    else:
                        charged_tokens = int(graph_output.get("fallback_tokens") or 1)
                        usage_missing = True

                    with self._tracer.start_span(
                        name="chat.settlement",
                        metadata={"workspace_id": str(workspace_id)},
                    ) as settle_span:
                        settle_started = time.perf_counter()
                        _settled_dto, already_settled = await self._quota_repo.settle_reservation(
                            reservation_id=reservation.reservation_id,
                            actual_tokens=charged_tokens,
                            reason=(
                                "provider_usage_missing_estimate"
                                if usage_missing
                                else "provider_reported"
                            ),
                        )
                        settle_ms = round((time.perf_counter() - settle_started) * 1000.0, 2)
                        settled = True
                        settle_span.update(
                            metadata={
                                "settle_ms": settle_ms,
                                "status": "settled",
                                "provider_usage_missing": usage_missing,
                                "total_tokens": charged_tokens,
                            }
                        )
                        if already_settled:
                            raise ServiceUnavailableError(
                                (
                                    "Quota reservation already reconciled conservatively "
                                    "prior to completion."
                                ),
                                code="LLM_UNAVAILABLE",
                            )

                # Step 7: Atomic conversation persistence + HTTP idempotency completion proof
                answer = str(graph_output["answer"])
                insufficient_evidence = bool(graph_output["insufficient_evidence"])
                citations: list[CitationDTO] = list(graph_output.get("citations", []))
                warnings: list[str] = list(graph_output.get("warnings", []))
                degraded_branches: list[str] = list(graph_output.get("degraded_branches", []))
                latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

                proof = None
                if claim is not None:

                    def _build_body(
                        persisted_conv_id: UUID, persisted_msg_id: UUID
                    ) -> dict[str, Any]:
                        return _serialize_chat_response_dict(
                            conversation_id=persisted_conv_id,
                            message_id=persisted_msg_id,
                            answer=answer,
                            insufficient_evidence=insufficient_evidence,
                            citations=citations,
                            warnings=warnings,
                            degraded_branches=degraded_branches,
                            snapshot_max_seq=snapshot_max_seq,
                            prompt_version=PROMPT_VERSION,
                            pipeline_version=self._pipeline_version,
                            latency_ms=latency_ms,
                            trace_id=trace_id,
                        )

                    proof = (claim.id, claim.lease_token, claim.lease_generation, _build_body)

                with self._tracer.start_span(
                    name="chat.persistence",
                    metadata={"workspace_id": str(workspace_id)},
                ) as persist_span:
                    try:
                        persist_started = time.perf_counter()
                        (
                            persisted_conv_id,
                            _user_msg_id,
                            assistant_msg_id,
                            _final_seq,
                        ) = await self._conversation_repo.persist_turn(
                            workspace_id=workspace_id,
                            user_id=user_id,
                            conversation_id=conversation_id,
                            question=clean_question,
                            answer=answer,
                            citations=citations,
                            prompt_tokens=graph_output.get("prompt_tokens"),
                            completion_tokens=graph_output.get("completion_tokens"),
                            prompt_version=PROMPT_VERSION,
                            pipeline_version=self._pipeline_version,
                            trace_id=trace_id,
                            http_claim_proof=proof,
                        )
                        persist_ms = round((time.perf_counter() - persist_started) * 1000.0, 2)
                        committed = True
                        persist_span.update(
                            metadata={
                                "conversation_id": str(persisted_conv_id),
                                "message_id": str(assistant_msg_id),
                                "snapshot_max_seq": snapshot_max_seq,
                                "persist_ms": persist_ms,
                            }
                        )
                    except LeaseLostError as exc:
                        lease_lost.set()
                        persist_span.update(
                            level="ERROR",
                            status_message="IDEMPOTENCY_CLAIM_ABANDONED",
                            metadata={
                                "error_type": "LeaseLostError",
                                "error_code": "IDEMPOTENCY_CLAIM_ABANDONED",
                            },
                        )
                        if claim is not None:
                            await self._idempotency_repo.fence_expired_claim(
                                claim_id=claim.id,
                                lease_token=claim.lease_token,
                                lease_generation=claim.lease_generation,
                            )
                        raise ConflictError(
                            code="IDEMPOTENCY_CLAIM_ABANDONED",
                            message=(
                                "HTTP idempotency lease expired prior to persistence commit; "
                                "no messages were saved."
                            ),
                        ) from exc

                p_tokens = graph_output.get("prompt_tokens")
                c_tokens = graph_output.get("completion_tokens")
                rw_p_tokens = (
                    rw_state.rw_prompt_tokens
                    if rw_state.rw_prompt_tokens is not None
                    else graph_output.get("rewrite_prompt_tokens")
                )
                rw_c_tokens = (
                    rw_state.rw_completion_tokens
                    if rw_state.rw_completion_tokens is not None
                    else graph_output.get("rewrite_completion_tokens")
                )
                rw_ms = float(graph_output.get("rewrite_ms") or 0.0)
                rewrite_applied = bool(graph_output.get("rewrite_applied", False))
                rewrite_fallback_reason = graph_output.get("rewrite_fallback_reason")
                estimated_cost_usd = estimate_turn_llm_cost_usd(
                    self._settings,
                    prompt_tokens=p_tokens if isinstance(p_tokens, int) else None,
                    completion_tokens=c_tokens if isinstance(c_tokens, int) else None,
                    rewrite_prompt_tokens=rw_p_tokens if isinstance(rw_p_tokens, int) else None,
                    rewrite_completion_tokens=rw_c_tokens if isinstance(rw_c_tokens, int) else None,
                )
                root_span.update(
                    metadata={
                        "conversation_id": str(persisted_conv_id),
                        "message_id": str(assistant_msg_id),
                        "snapshot_max_seq": snapshot_max_seq,
                        "index_version": graph_output.get("index_version"),
                        "status": "completed",
                        "insufficient_evidence": insufficient_evidence,
                        "citation_count": len(citations),
                        "degraded_branches": degraded_branches,
                        "warnings": warnings,
                        "prompt_tokens": p_tokens,
                        "completion_tokens": c_tokens,
                        "total_tokens": graph_output.get("total_tokens"),
                        "rewrite_prompt_tokens": rw_p_tokens,
                        "rewrite_completion_tokens": rw_c_tokens,
                        "estimated_cost_usd": estimated_cost_usd,
                        "top_rerank_score": graph_output.get("top_rerank_score"),
                        "rerank_min_score": graph_output.get(
                            "rerank_min_score", self._settings.rerank_min_score
                        ),
                        "pre_flight_ms": pre_flight_ms,
                        "rewrite_ms": rw_ms,
                        "dense_ms": float(graph_output.get("dense_ms") or 0.0),
                        "bm25_ms": float(graph_output.get("bm25_ms") or 0.0),
                        "pg_verify_ms": float(graph_output.get("pg_verify_ms") or 0.0),
                        "bm25_cache_hit": graph_output.get("bm25_cache_hit"),
                        "bm25_rebuild_ms": graph_output.get("bm25_rebuild_ms"),
                        "retrieval_ms": graph_output.get("retrieval_ms"),
                        "rerank_ms": float(graph_output.get("rerank_ms") or 0.0),
                        "llm_ms": graph_output.get("llm_ms"),
                        "validate_ms": graph_output.get("validate_ms"),
                        "settle_ms": settle_ms,
                        "persist_ms": persist_ms,
                        "latency_ms": latency_ms,
                    }
                )
                turn_log: dict[str, Any] = {
                    "request_id": request_id,
                    "trace_id": trace_id,
                    "workspace_id": str(workspace_id),
                    "conversation_id": str(persisted_conv_id),
                    "snapshot_max_seq": snapshot_max_seq,
                    "index_version": graph_output.get("index_version"),
                    "llm_provider": self._settings.llm_provider,
                    "model": self._settings.effective_llm_answer_model,
                    "rewrite_model": (
                        self._settings.effective_rewrite_model
                        if self._settings.llm_rewrite_enabled
                        else None
                    ),
                    "question_len": question_len,
                    "rewrite_applied": rewrite_applied,
                    "rewrite_fallback_reason": rewrite_fallback_reason,
                    "insufficient_evidence": insufficient_evidence,
                    "citation_count": len(citations),
                    "degraded_branches": degraded_branches,
                    "warnings": warnings,
                    "prompt_tokens": p_tokens,
                    "completion_tokens": c_tokens,
                    "rewrite_prompt_tokens": rw_p_tokens,
                    "rewrite_completion_tokens": rw_c_tokens,
                    "estimated_cost_usd": estimated_cost_usd,
                    "top_rerank_score": graph_output.get("top_rerank_score"),
                    "rerank_min_score": graph_output.get(
                        "rerank_min_score", self._settings.rerank_min_score
                    ),
                    "dense_ms": float(graph_output.get("dense_ms") or 0.0),
                    "bm25_ms": float(graph_output.get("bm25_ms") or 0.0),
                    "pg_verify_ms": float(graph_output.get("pg_verify_ms") or 0.0),
                    "bm25_cache_hit": graph_output.get("bm25_cache_hit"),
                    "bm25_rebuild_ms": graph_output.get("bm25_rebuild_ms"),
                    "rewrite_ms": rw_ms,
                    "retrieval_ms": graph_output.get("retrieval_ms"),
                    "rerank_ms": float(graph_output.get("rerank_ms") or 0.0),
                    "llm_ms": graph_output.get("llm_ms"),
                    "validate_ms": graph_output.get("validate_ms"),
                    "settle_ms": settle_ms,
                    "persist_ms": persist_ms,
                    "prompt_version": PROMPT_VERSION,
                    "pipeline_version": self._pipeline_version,
                    "latency_ms": latency_ms,
                }
                if question_hmac is not None:
                    turn_log["question_hmac"] = question_hmac
                logger.info("chat_turn_completed", **turn_log)
                return ChatResultDTO(
                    conversation_id=persisted_conv_id,
                    message_id=assistant_msg_id,
                    answer=answer,
                    insufficient_evidence=insufficient_evidence,
                    citations=citations,
                    warnings=warnings,
                    degraded_branches=degraded_branches,
                    snapshot_max_seq=snapshot_max_seq,
                    prompt_version=PROMPT_VERSION,
                    pipeline_version=self._pipeline_version,
                    latency_ms=latency_ms,
                    trace_id=trace_id,
                )
            except asyncio.CancelledError:
                if work_task is not None and not work_task.done():
                    work_task.cancel()
                    with suppress(asyncio.CancelledError, Exception):
                        await work_task
                await _cleanup_unsettled_state()
                abort_reason = "lease_lost" if lease_lost.is_set() else "client_cancelled"
                abort_latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
                root_span.update(
                    level="WARNING",
                    status_message=abort_reason,
                    metadata={
                        "status": "aborted",
                        "abort_reason": abort_reason,
                        "latency_ms": abort_latency_ms,
                    },
                )
                raise
            except DocuMindError as exc:
                if work_task is not None and not work_task.done():
                    work_task.cancel()
                    with suppress(asyncio.CancelledError, Exception):
                        await work_task
                await _cleanup_unsettled_state()
                fail_latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
                root_span.update(
                    level="ERROR",
                    status_message=exc.code,
                    metadata={
                        "status": "error",
                        "error_code": exc.code,
                        "error_type": type(exc).__name__,
                        "latency_ms": fail_latency_ms,
                    },
                )
                raise
            except Exception as exc:
                if work_task is not None and not work_task.done():
                    work_task.cancel()
                    with suppress(asyncio.CancelledError, Exception):
                        await work_task
                await _cleanup_unsettled_state()
                err_latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
                root_span.update(
                    level="ERROR",
                    status_message=type(exc).__name__,
                    metadata={
                        "status": "error",
                        "error_code": "INTERNAL",
                        "error_type": type(exc).__name__,
                        "latency_ms": err_latency_ms,
                    },
                )
                raise

    async def list_conversations(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
    ) -> list[ConversationSummaryDTO]:
        """List authorized workspace conversations for the authenticated user."""
        return await self._conversation_repo.list_conversations(
            workspace_id=workspace_id,
            user_id=user_id,
        )

    async def list_conversations_page(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[ConversationSummaryDTO], int]:
        """List one paginated slice of authorized workspace conversations."""
        return await self._conversation_repo.list_conversations_page(
            workspace_id=workspace_id,
            user_id=user_id,
            limit=limit,
            offset=offset,
        )

    async def get_conversation(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        conversation_id: UUID,
    ) -> tuple[ConversationSummaryDTO, list[ConversationMessageDTO]]:
        """Load one authorized workspace conversation in seq ASC order."""
        return await self._conversation_repo.get_conversation_detail(
            workspace_id=workspace_id,
            user_id=user_id,
            conversation_id=conversation_id,
        )
