"""FastAPI application factory.

Creates the FastAPI app with lifespan management, middleware,
error handlers, and route registration.
"""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from structlog.contextvars import bind_contextvars, clear_contextvars

from documind.core.errors import DocuMindError, error_envelope
from documind.core.logging import get_logger, setup_logging
from documind.core.rate_limit import BoundedSlidingWindowLimiter
from documind.core.settings import Settings, get_settings
from documind.core.telemetry import build_pipeline_version
from documind.ingestion.embedder import build_embedder
from documind.observability import build_tracer
from documind.rag.llm import build_llm, build_rewrite_llm
from documind.rag.prompts import PROMPT_VERSION
from documind.retrieval.hybrid import HybridRetriever
from documind.retrieval.lexical import BM25LexicalIndex
from documind.retrieval.reranker import FastEmbedReranker, build_reranker
from documind.retrieval.vector_store import build_vector_store
from documind.services.chat_service import ChatService
from documind.services.retrieval_service import RetrievalService
from documind.storage.conversation_repository import ConversationRepository
from documind.storage.database import close_db, get_session_factory, init_db
from documind.storage.idempotency_repository import HttpIdempotencyRepository
from documind.storage.quota_repository import UsageQuotaRepository

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan: startup and shutdown hooks."""
    settings = get_settings()
    setup_logging(log_level=settings.log_level, json_output=settings.log_json)
    logger.info(
        "starting",
        app=settings.app_name,
        debug=settings.debug,
    )
    await init_db(
        settings.database_url,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
    )
    session_factory = get_session_factory()
    app.state.session_factory = session_factory
    app.state.lexical_index = BM25LexicalIndex(
        session_factory=session_factory,
        k1=settings.bm25_k1,
        b=settings.bm25_b,
        max_workspaces=settings.bm25_max_workspaces,
    )
    app.state.embedder = build_embedder(settings)
    vector_store = build_vector_store(settings)
    app.state.vector_store = vector_store
    reranker = build_reranker(settings)
    app.state.reranker = reranker
    if isinstance(reranker, FastEmbedReranker) and settings.reranker_preload:
        await reranker.start_preload()

    llm = build_llm(settings)
    app.state.llm = llm
    rewrite_llm = build_rewrite_llm(settings) if settings.llm_rewrite_enabled else None
    app.state.rewrite_llm = rewrite_llm
    logger.info(
        "llm_configured",
        provider=settings.llm_provider,
        model=settings.effective_llm_answer_model,
        rewrite_model=settings.effective_rewrite_model if settings.llm_rewrite_enabled else None,
    )

    tracer = build_tracer(settings)
    app.state.tracer = tracer

    hybrid_retriever = HybridRetriever(
        session_factory=session_factory,
        embedder=app.state.embedder,
        vector_store=vector_store,
        lexical_index=app.state.lexical_index,
        dense_k=settings.dense_k,
        bm25_k=settings.bm25_k,
        rrf_k=settings.rrf_k,
        fused_k=settings.fused_k,
        branch_timeout_seconds=settings.retrieval_branch_timeout_seconds,
        tracer=tracer,
    )
    if isinstance(reranker, FastEmbedReranker):
        reranker_model_name = reranker.model_name
    elif settings.reranker_provider == "fake":
        reranker_model_name = "fake"
    else:
        reranker_model_name = settings.reranker_model

    retrieval_service = RetrievalService(
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        reranker_model_name=reranker_model_name,
        rerank_in=settings.rerank_in,
        context_k=settings.context_k,
        context_max_chars=settings.context_max_chars,
        rerank_min_score=settings.rerank_min_score,
        tracer=tracer,
    )
    conversation_repo = ConversationRepository(session_factory)
    quota_repo = UsageQuotaRepository(session_factory)
    idempotency_repo = HttpIdempotencyRepository(session_factory)
    chat_service = ChatService(
        settings=settings,
        retrieval_service=retrieval_service,
        llm=llm,
        rewrite_llm=rewrite_llm,
        conversation_repo=conversation_repo,
        quota_repo=quota_repo,
        idempotency_repo=idempotency_repo,
        pipeline_version=build_pipeline_version(settings, prompt_version=PROMPT_VERSION),
        tracer=tracer,
    )
    app.state.chat_service = chat_service

    # Multi-worker-safe startup reconciliation (SKIP LOCKED + canonical parent-first locks)
    fenced_claims = await idempotency_repo.reconcile_abandoned_claims(quota_repo=quota_repo)
    released_res, settled_res = await quota_repo.reconcile_expired()
    logger.info(
        "startup_reconciliation_complete",
        abandoned_claims_fenced=len(fenced_claims),
        expired_reservations_released=released_res,
        expired_reservations_settled=settled_res,
    )

    try:
        yield
    finally:
        await chat_service.aclose()
        close_embedder = getattr(app.state.embedder, "aclose", None)
        if callable(close_embedder):
            await close_embedder()
        await tracer.aclose()
        if isinstance(reranker, FastEmbedReranker):
            await reranker.aclose()
        await vector_store.aclose()
        await close_db()
    logger.info("shutdown_complete")


def _apply_security_headers(response: Any, request: Request, settings: Settings) -> None:
    """Apply baseline HTTP security headers without breaking debug Swagger or SSE."""
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")

    path = request.url.path
    if path.startswith("/api/v1/"):
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'none'; frame-ancestors 'none'",
        )
    if path == "/api/v1/auth" or path.startswith("/api/v1/auth/"):
        response.headers["Cache-Control"] = "no-store"
        response.headers["Pragma"] = "no-cache"
    if settings.environment == "production":
        response.headers.setdefault(
            "Strict-Transport-Security",
            "max-age=31536000; includeSubDomains",
        )


def create_app() -> FastAPI:
    """Build and return the FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description="RAG-based Document Intelligence Platform",
        docs_url="/docs" if settings.debug else None,
        redoc_url=None,
        lifespan=lifespan,
    )
    app.state.auth_rate_limiter = BoundedSlidingWindowLimiter(
        max_keys=settings.auth_rate_limit_max_keys
    )

    # --- Middleware: request ID injection & HTTP access telemetry ------------
    @app.middleware("http")
    async def add_request_id(request: Request, call_next: Any) -> Any:
        request_id = request.headers.get("X-Request-ID", str(uuid4()))
        request.state.request_id = request_id
        started = time.perf_counter()
        status_code = 500
        clear_contextvars()
        bind_contextvars(request_id=request_id)
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-ID"] = request_id
            _apply_security_headers(response, request, settings)
            return response
        finally:
            route = request.scope.get("route")
            route_path = getattr(route, "path", request.url.path)
            logger.info(
                "http_request_completed",
                method=request.method,
                route=route_path,
                status_code=status_code,
                request_id=request_id,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            )
            clear_contextvars()

    # --- Error handlers ------------------------------------------------------
    @app.exception_handler(DocuMindError)
    async def handle_documind_error(request: Request, exc: DocuMindError) -> JSONResponse:
        request_id = getattr(request.state, "request_id", "")
        headers: dict[str, str] = {}
        retry_after = exc.detail.get("retry_after")
        if retry_after is not None:
            headers["Retry-After"] = str(max(1, int(retry_after)))
        return JSONResponse(
            status_code=exc.status_code,
            content=error_envelope(exc.code, exc.message, request_id),
            headers=headers or None,
        )

    @app.exception_handler(Exception)
    async def handle_unhandled_error(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", "")
        route = request.scope.get("route")
        route_path = getattr(route, "path", request.url.path)
        logger.error(
            "unhandled_server_exception",
            request_id=request_id,
            method=request.method,
            route=route_path,
            error_type=type(exc).__name__,
        )
        return JSONResponse(
            status_code=500,
            content=error_envelope("INTERNAL", "An unexpected server error occurred.", request_id),
        )

    # --- Register routers ----------------------------------------------------
    from documind.api.auth import router as auth_router
    from documind.api.chat import router as chat_router
    from documind.api.documents import router as documents_router
    from documind.api.health import router as health_router
    from documind.api.retrieval import router as retrieval_router
    from documind.api.workspaces import router as workspaces_router

    app.include_router(health_router, prefix="/api/v1")
    app.include_router(auth_router, prefix="/api/v1")
    app.include_router(workspaces_router, prefix="/api/v1")
    app.include_router(documents_router, prefix="/api/v1")
    app.include_router(retrieval_router, prefix="/api/v1")
    app.include_router(chat_router, prefix="/api/v1")

    return app
