"""Workspace-scoped hybrid retrieval and optional Phase 5 cross-encoder reranking route."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request, status

from documind.api.deps import ActiveWorkspace, AppSettings, verify_csrf_origin
from documind.api.schemas import (
    ContextPassageResponse,
    HybridSearchHitResponse,
    HybridSearchRequest,
    HybridSearchResponse,
)
from documind.domain.ports import Embedder, LexicalIndex, Reranker, VectorStore
from documind.ingestion.embedder import build_embedder
from documind.observability import NOOP_TRACER, ObservabilityTracer
from documind.retrieval.hybrid import HybridRetriever
from documind.retrieval.lexical import BM25LexicalIndex
from documind.retrieval.reranker import FastEmbedReranker, build_reranker
from documind.retrieval.vector_store import build_vector_store
from documind.services.retrieval_service import RetrievalService
from documind.storage.database import get_session_factory

router = APIRouter(prefix="/workspaces/{workspace_id}", tags=["retrieval"])


def get_hybrid_retriever(request: Request, settings: AppSettings) -> HybridRetriever:
    """Resolve shared BM25 cache and retrieval adapters into a HybridRetriever."""
    session_factory = getattr(request.app.state, "session_factory", None)
    if session_factory is None:
        session_factory = get_session_factory()

    lexical_index: LexicalIndex | None = getattr(request.app.state, "lexical_index", None)
    if lexical_index is None:
        lexical_index = BM25LexicalIndex(
            session_factory=session_factory,
            k1=settings.bm25_k1,
            b=settings.bm25_b,
            max_workspaces=settings.bm25_max_workspaces,
        )
        request.app.state.lexical_index = lexical_index

    embedder: Embedder | None = getattr(request.app.state, "embedder", None)
    if embedder is None:
        embedder = build_embedder(settings)
        request.app.state.embedder = embedder

    vector_store: VectorStore | None = getattr(request.app.state, "vector_store", None)
    if vector_store is None:
        vector_store = build_vector_store(settings)
        request.app.state.vector_store = vector_store

    tracer: ObservabilityTracer = getattr(request.app.state, "tracer", NOOP_TRACER)
    return HybridRetriever(
        session_factory=session_factory,
        embedder=embedder,
        vector_store=vector_store,
        lexical_index=lexical_index,
        dense_k=settings.dense_k,
        bm25_k=settings.bm25_k,
        rrf_k=settings.rrf_k,
        fused_k=settings.fused_k,
        branch_timeout_seconds=settings.retrieval_branch_timeout_seconds,
        tracer=tracer,
    )


def get_reranker(request: Request, settings: AppSettings) -> Reranker:
    """Resolve shared Reranker instance stored on application state."""
    reranker: Reranker | None = getattr(request.app.state, "reranker", None)
    if reranker is None:
        reranker = build_reranker(settings)
        request.app.state.reranker = reranker
    return reranker


def get_retrieval_service(
    request: Request,
    settings: AppSettings,
    hybrid_retriever: Annotated[HybridRetriever, Depends(get_hybrid_retriever)],
    reranker: Annotated[Reranker, Depends(get_reranker)],
) -> RetrievalService:
    """Build RetrievalService combining HybridRetriever with server-configured Reranker."""
    tracer: ObservabilityTracer = getattr(request.app.state, "tracer", NOOP_TRACER)
    if isinstance(reranker, FastEmbedReranker):
        model_name = reranker.model_name
    elif settings.reranker_provider == "fake":
        model_name = "fake"
    else:
        model_name = settings.reranker_model
    return RetrievalService(
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        reranker_model_name=model_name,
        rerank_in=settings.rerank_in,
        context_k=settings.context_k,
        context_max_chars=settings.context_max_chars,
        rerank_min_score=settings.rerank_min_score,
        tracer=tracer,
    )


@router.post(
    "/search",
    response_model=HybridSearchResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(verify_csrf_origin)],
)
async def hybrid_search(
    workspace: ActiveWorkspace,
    payload: HybridSearchRequest,
    retrieval_service: Annotated[RetrievalService, Depends(get_retrieval_service)],
) -> HybridSearchResponse:
    """Run hybrid dense + BM25 RRF retrieval (rerank=false default preserves Phase 4 behavior)."""
    result = await retrieval_service.retrieve_and_rerank(
        workspace_id=workspace.id,
        query=payload.query,
        top_k=payload.top_k,
        rerank=payload.rerank,
        apply_min_score=False,
    )
    return HybridSearchResponse(
        workspace_id=workspace.id,
        hits=[
            HybridSearchHitResponse(
                chunk_id=hit.chunk.id,
                document_id=hit.chunk.document_id,
                workspace_id=hit.chunk.workspace_id,
                chunk_index=hit.chunk.chunk_index,
                filename=hit.chunk.filename,
                source_url=hit.chunk.source_url,
                page=hit.chunk.page,
                heading=hit.chunk.heading,
                content=hit.chunk.content,
                token_count=hit.chunk.token_count,
                chunker_version=hit.chunk.chunker_version,
                rrf_score=hit.rrf_score,
                dense_rank=hit.dense_rank,
                dense_score=hit.dense_score,
                bm25_rank=hit.bm25_rank,
                bm25_score=hit.bm25_score,
                rerank_score=hit.rerank_score,
                rerank_score_normalized=hit.rerank_score_normalized,
                rerank_rank=hit.rerank_rank,
            )
            for hit in result.hits
        ],
        degraded_branches=result.degraded_branches,
        dense_candidates=result.dense_candidates,
        bm25_candidates=result.bm25_candidates,
        fused_candidates=result.fused_candidates,
        latency_ms=result.latency_ms,
        reranked=result.reranked,
        rerank_candidates=result.rerank_candidates,
        reranker_model=result.reranker_model,
        reranker_state=result.reranker_state,
        has_relevant_evidence=result.has_relevant_evidence,
        rerank_latency_ms=result.rerank_latency_ms,
        context_passages=[
            ContextPassageResponse(
                citation_index=cp.citation_index,
                chunk_id=cp.chunk_id,
                document_id=cp.document_id,
                workspace_id=cp.workspace_id,
                filename=cp.filename,
                source_url=cp.source_url,
                page=cp.page,
                heading=cp.heading,
                content=cp.content,
                token_count=cp.token_count,
                score=cp.score,
            )
            for cp in result.context_passages
        ],
    )
