"""Workspace-scoped grounded RAG chat and conversation history endpoints."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from contextlib import suppress
from datetime import UTC, datetime
from typing import Annotated
from uuid import UUID

from anyio import CancelScope
from fastapi import APIRouter, Depends, Header, Query, Request, status
from fastapi.responses import StreamingResponse

from documind.api.deps import ActiveWorkspace, AppSettings, CurrentUser, verify_csrf_origin
from documind.api.retrieval import get_retrieval_service
from documind.api.schemas import (
    ChatRequest,
    ChatResponse,
    CitationResponse,
    ConversationDetailResponse,
    ConversationListResponse,
    ConversationSummaryResponse,
    FeedbackRequest,
    FeedbackResponse,
    MessageResponse,
    StreamMetaEvent,
)
from documind.core.errors import ValidationError
from documind.core.telemetry import build_pipeline_version
from documind.domain.models import (
    ChatResultDTO,
    ChatStreamEventDTO,
    CitationDTO,
    ConversationMessageDTO,
    FeedbackDTO,
)
from documind.domain.ports import LLM
from documind.observability import NOOP_TRACER, ObservabilityTracer
from documind.rag.llm import build_llm, build_rewrite_llm
from documind.rag.prompts import PROMPT_VERSION
from documind.services.chat_service import ChatService, PreparedChatStream
from documind.services.feedback_service import FeedbackService
from documind.services.retrieval_service import RetrievalService
from documind.storage.conversation_repository import ConversationRepository
from documind.storage.database import get_session_factory
from documind.storage.feedback_repository import FeedbackRepository
from documind.storage.idempotency_repository import (
    HttpIdempotencyRepository,
    validate_http_idempotency_key,
)
from documind.storage.quota_repository import UsageQuotaRepository

router = APIRouter(prefix="/workspaces/{workspace_id}", tags=["chat"])


def _to_citation_response(citation: CitationDTO) -> CitationResponse:
    return CitationResponse(
        citation_index=citation.citation_index,
        chunk_id=citation.chunk_id,
        document_id=citation.document_id,
        filename=citation.filename,
        source_url=citation.source_url,
        page=citation.page,
        heading=citation.heading,
    )


def _to_chat_response(result: ChatResultDTO) -> ChatResponse:
    return ChatResponse(
        conversation_id=result.conversation_id,
        message_id=result.message_id,
        answer=result.answer,
        insufficient_evidence=result.insufficient_evidence,
        citations=[_to_citation_response(c) for c in result.citations],
        warnings=list(result.warnings),
        degraded_branches=list(result.degraded_branches),
        snapshot_max_seq=result.snapshot_max_seq,
        prompt_version=result.prompt_version,
        pipeline_version=result.pipeline_version,
        latency_ms=result.latency_ms,
        trace_id=result.trace_id,
    )


def _to_message_response(message: ConversationMessageDTO) -> MessageResponse:
    return MessageResponse(
        id=message.id,
        seq=message.seq,
        role=message.role,
        content=message.content,
        citations=[_to_citation_response(c) for c in message.citations],
        prompt_tokens=message.prompt_tokens,
        completion_tokens=message.completion_tokens,
        trace_id=message.trace_id,
        prompt_version=message.prompt_version,
        pipeline_version=message.pipeline_version,
        created_at=message.created_at or datetime.now(UTC),
        feedback=(
            _to_feedback_response(message.feedback) if message.feedback is not None else None
        ),
    )


def _to_feedback_response(feedback: FeedbackDTO) -> FeedbackResponse:
    return FeedbackResponse(
        id=feedback.id,
        message_id=feedback.message_id,
        rating=feedback.rating,
        reason=feedback.reason,
        created_at=feedback.created_at,
    )


def get_feedback_service(request: Request) -> FeedbackService:
    """Build FeedbackService backed by the active session factory and app tracer."""
    session_factory = getattr(request.app.state, "session_factory", None)
    if session_factory is None:
        session_factory = get_session_factory()
        request.app.state.session_factory = session_factory
    tracer: ObservabilityTracer = getattr(request.app.state, "tracer", NOOP_TRACER)
    return FeedbackService(
        feedback_repo=FeedbackRepository(session_factory),
        tracer=tracer,
    )


def get_llm(request: Request, settings: AppSettings) -> LLM:
    """Resolve the shared LLM adapter instance stored on application state."""
    llm: LLM | None = getattr(request.app.state, "llm", None)
    if llm is None:
        llm = build_llm(settings)
        request.app.state.llm = llm
    return llm


def get_rewrite_llm(request: Request, settings: AppSettings) -> LLM | None:
    """Resolve the optional query-rewrite LLM adapter stored on application state."""
    if not settings.llm_rewrite_enabled:
        return None
    if hasattr(request.app.state, "rewrite_llm"):
        existing: LLM | None = request.app.state.rewrite_llm
        return existing
    rewrite_llm = build_rewrite_llm(settings)
    request.app.state.rewrite_llm = rewrite_llm
    return rewrite_llm


def get_chat_service(
    request: Request,
    settings: AppSettings,
    retrieval_service: Annotated[RetrievalService, Depends(get_retrieval_service)],
    llm: Annotated[LLM, Depends(get_llm)],
    rewrite_llm: Annotated[LLM | None, Depends(get_rewrite_llm)],
) -> ChatService:
    """Resolve the shared app-scoped ChatService instance preserving semaphore bounds."""
    existing: ChatService | None = getattr(request.app.state, "chat_service", None)
    if existing is not None:
        return existing

    session_factory = getattr(request.app.state, "session_factory", None)
    if session_factory is None:
        session_factory = get_session_factory()
        request.app.state.session_factory = session_factory

    tracer: ObservabilityTracer = getattr(request.app.state, "tracer", NOOP_TRACER)
    chat_service = ChatService(
        settings=settings,
        retrieval_service=retrieval_service,
        llm=llm,
        rewrite_llm=rewrite_llm,
        conversation_repo=ConversationRepository(session_factory),
        quota_repo=UsageQuotaRepository(session_factory),
        idempotency_repo=HttpIdempotencyRepository(session_factory),
        pipeline_version=build_pipeline_version(settings, prompt_version=PROMPT_VERSION),
        tracer=tracer,
    )
    request.app.state.chat_service = chat_service
    return chat_service


def _format_sse_frame(event: ChatStreamEventDTO) -> str:
    data = (
        StreamMetaEvent.model_validate(event.data).model_dump(mode="json")
        if event.event == "meta"
        else event.data
    )
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event.event}\ndata: {payload}\n\n"


@router.post(
    "/chat",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(verify_csrf_origin)],
)
async def chat_in_workspace(
    request: Request,
    workspace: ActiveWorkspace,
    current_user: CurrentUser,
    payload: ChatRequest,
    chat_service: Annotated[ChatService, Depends(get_chat_service)],
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> ChatResponse:
    """Execute one non-streaming grounded RAG chat turn with required Idempotency-Key."""
    if idempotency_key is None:
        raise ValidationError(
            "MISSING_IDEMPOTENCY_KEY",
            "Idempotency-Key header is required.",
        )
    clean_key = validate_http_idempotency_key(idempotency_key)
    request_id = str(getattr(request.state, "request_id", ""))
    result = await chat_service.chat(
        workspace_id=workspace.id,
        user_id=current_user.id,
        question=payload.question,
        conversation_id=payload.conversation_id,
        idempotency_key=clean_key,
        request_id=request_id,
    )
    return _to_chat_response(result)


_DISCONNECT_POLL_SECONDS = 0.15


@router.post(
    "/chat/stream",
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(verify_csrf_origin)],
)
async def stream_chat_in_workspace(
    request: Request,
    workspace: ActiveWorkspace,
    current_user: CurrentUser,
    payload: ChatRequest,
    settings: AppSettings,
    chat_service: Annotated[ChatService, Depends(get_chat_service)],
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> StreamingResponse:
    """Execute one SSE-streaming grounded RAG turn with pre-flight HTTP error semantics."""
    if idempotency_key is None:
        raise ValidationError(
            "MISSING_IDEMPOTENCY_KEY",
            "Idempotency-Key header is required.",
        )
    clean_key = validate_http_idempotency_key(idempotency_key)
    request_id = str(getattr(request.state, "request_id", ""))

    prepared: PreparedChatStream = await chat_service.prepare_chat_stream(
        workspace_id=workspace.id,
        user_id=current_user.id,
        question=payload.question,
        conversation_id=payload.conversation_id,
        idempotency_key=clean_key,
        request_id=request_id,
    )

    keepalive_interval = settings.sse_keepalive_interval_seconds

    async def _event_stream() -> AsyncIterator[str]:
        if prepared.replay_result is not None:
            replay_events: list[ChatStreamEventDTO] = []
            await chat_service.run_prepared_stream(prepared, replay_events.append)
            for item in replay_events:
                yield _format_sse_frame(item)
            return

        queue: asyncio.Queue[ChatStreamEventDTO | None] = asyncio.Queue()

        def _emit(event: ChatStreamEventDTO) -> None:
            queue.put_nowait(event)

        async def _produce() -> None:
            try:
                await chat_service.run_prepared_stream(prepared, _emit)
            finally:
                queue.put_nowait(None)

        producer_task = asyncio.create_task(_produce())
        chat_service.track_stream_task(producer_task)
        stream_completed = False
        last_emit = time.monotonic()

        try:
            while True:
                if await request.is_disconnected():
                    stream_completed = True
                    await chat_service.abort_prepared_stream(prepared)
                    return

                elapsed = time.monotonic() - last_emit
                remaining_keepalive = max(0.01, keepalive_interval - elapsed)
                wait_slice = min(_DISCONNECT_POLL_SECONDS, remaining_keepalive)

                async def _next_item() -> ChatStreamEventDTO | None:
                    return await queue.get()

                try:
                    polled: ChatStreamEventDTO | None = await asyncio.wait_for(
                        _next_item(),
                        timeout=wait_slice,
                    )
                except TimeoutError:
                    if await request.is_disconnected():
                        stream_completed = True
                        await chat_service.abort_prepared_stream(prepared)
                        return
                    if time.monotonic() - last_emit >= keepalive_interval:
                        yield ": keep-alive\n\n"
                        last_emit = time.monotonic()
                    continue

                if polled is None:
                    stream_completed = True
                    with suppress(asyncio.CancelledError):
                        await producer_task
                    return

                yield _format_sse_frame(polled)
                last_emit = time.monotonic()
        finally:
            if not stream_completed:
                with CancelScope(shield=True), suppress(Exception):
                    await chat_service.abort_prepared_stream(prepared)

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream; charset=utf-8",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get(
    "/conversations",
    response_model=ConversationListResponse,
    status_code=status.HTTP_200_OK,
)
async def list_workspace_conversations(
    workspace: ActiveWorkspace,
    current_user: CurrentUser,
    chat_service: Annotated[ChatService, Depends(get_chat_service)],
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> ConversationListResponse:
    """List authorized conversations in a workspace for the current user."""
    summaries, total = await chat_service.list_conversations_page(
        workspace_id=workspace.id,
        user_id=current_user.id,
        limit=limit,
        offset=offset,
    )
    return ConversationListResponse(
        items=[
            ConversationSummaryResponse(
                id=item.id,
                workspace_id=item.workspace_id,
                title=item.title,
                message_count=item.message_count,
                snapshot_max_seq=item.snapshot_max_seq,
                created_at=item.created_at,
                updated_at=item.updated_at,
            )
            for item in summaries
        ],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/conversations/{conversation_id}",
    response_model=ConversationDetailResponse,
    status_code=status.HTTP_200_OK,
)
async def get_workspace_conversation(
    workspace: ActiveWorkspace,
    conversation_id: UUID,
    current_user: CurrentUser,
    chat_service: Annotated[ChatService, Depends(get_chat_service)],
) -> ConversationDetailResponse:
    """Return one conversation thread ordered strictly by seq ASC (404 if unauthorized)."""
    summary, messages = await chat_service.get_conversation(
        workspace_id=workspace.id,
        user_id=current_user.id,
        conversation_id=conversation_id,
    )
    return ConversationDetailResponse(
        id=summary.id,
        workspace_id=summary.workspace_id,
        title=summary.title,
        snapshot_max_seq=summary.snapshot_max_seq,
        messages=[_to_message_response(m) for m in messages],
        created_at=summary.created_at,
        updated_at=summary.updated_at,
    )


@router.post(
    "/messages/{message_id}/feedback",
    response_model=FeedbackResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(verify_csrf_origin)],
)
async def submit_message_feedback(
    workspace: ActiveWorkspace,
    message_id: UUID,
    current_user: CurrentUser,
    payload: FeedbackRequest,
    feedback_service: Annotated[FeedbackService, Depends(get_feedback_service)],
) -> FeedbackResponse:
    """Create or update thumbs-up/down feedback on an owned assistant message."""
    dto = await feedback_service.submit_feedback(
        workspace_id=workspace.id,
        user_id=current_user.id,
        message_id=message_id,
        rating=payload.rating,
        reason=payload.reason,
    )
    return _to_feedback_response(dto)


@router.delete(
    "/messages/{message_id}/feedback",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(verify_csrf_origin)],
)
async def withdraw_message_feedback(
    workspace: ActiveWorkspace,
    message_id: UUID,
    current_user: CurrentUser,
    feedback_service: Annotated[FeedbackService, Depends(get_feedback_service)],
) -> None:
    """Withdraw the authenticated user's feedback on an owned assistant message."""
    await feedback_service.withdraw_feedback(
        workspace_id=workspace.id,
        user_id=current_user.id,
        message_id=message_id,
    )
