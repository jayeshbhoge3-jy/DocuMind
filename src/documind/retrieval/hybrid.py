"""Parallel hybrid retrieval orchestrating Chroma dense + Okapi BM25 + RRF + PG check."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Coroutine
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from documind.core.errors import ServiceUnavailableError
from documind.core.logging import get_logger
from documind.domain.models import HybridSearchHitDTO, HybridSearchResultDTO
from documind.domain.ports import Embedder, Hit, LexicalIndex, VectorStore
from documind.observability import NOOP_TRACER, ObservabilityTracer
from documind.retrieval.lexical import BM25SearchStats
from documind.retrieval.rrf import reciprocal_rank_fusion
from documind.retrieval.vector_store import make_collection_name
from documind.storage.repositories import DocumentRepository

logger = get_logger(__name__)


class HybridRetriever:
    """Runs dense vector search and BM25 lexical search concurrently, fuses via RRF,
    and authorizes/enriches final candidates against PostgreSQL source of truth.
    """

    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[AsyncSession],
        embedder: Embedder,
        vector_store: VectorStore,
        lexical_index: LexicalIndex,
        dense_k: int = 30,
        bm25_k: int = 30,
        rrf_k: int = 60,
        fused_k: int = 40,
        branch_timeout_seconds: float = 5.0,
        tracer: ObservabilityTracer = NOOP_TRACER,
        document_repo_factory: Callable[[AsyncSession], Any] = DocumentRepository,
    ) -> None:
        self._session_factory = session_factory
        self._embedder = embedder
        self._vector_store = vector_store
        self._lexical_index = lexical_index
        self._dense_k = dense_k
        self._bm25_k = bm25_k
        self._rrf_k = rrf_k
        self._fused_k = fused_k
        self._branch_timeout_seconds = branch_timeout_seconds
        self._tracer = tracer
        self._document_repo_factory = document_repo_factory

    async def _retrieve_dense(self, workspace_id: UUID, query: str) -> list[Hit]:
        """Execute dense branch with its own AsyncSession."""
        with self._tracer.start_span(
            name="retrieval.dense",
            metadata={
                "workspace_id": str(workspace_id),
                "embedding_model": self._embedder.model,
                "embedding_dim": self._embedder.dim,
            },
        ) as span:
            try:
                async with self._session_factory() as session:
                    active_model, _active_ver, active_dim = await self._document_repo_factory(
                        session
                    ).get_workspace_active_embedding(workspace_id)

                if active_model is None or active_dim is None:
                    span.update(metadata={"dense_candidates": 0})
                    return []
                if active_model != self._embedder.model or int(active_dim) != self._embedder.dim:
                    span.update(metadata={"dense_candidates": 0})
                    return []

                collection_name = make_collection_name(
                    workspace_id, model_id=active_model, dim=int(active_dim)
                )
                query_vec = (await self._embedder.embed([query]))[0]
                hits = await self._vector_store.query(
                    str(workspace_id),
                    query_vec,
                    self._dense_k,
                    collection_name=collection_name,
                )
                span.update(metadata={"dense_candidates": len(hits)})
                return hits
            except Exception as exc:
                span.update(
                    level="WARNING",
                    status_message=type(exc).__name__,
                    metadata={"error_type": type(exc).__name__},
                )
                raise

    async def _retrieve_bm25(
        self, workspace_id: UUID, query: str
    ) -> tuple[list[Hit], BM25SearchStats | None]:
        """Execute lexical branch, collecting cache/rebuild stats when available."""
        with self._tracer.start_span(
            name="retrieval.bm25",
            metadata={"workspace_id": str(workspace_id)},
        ) as span:
            try:
                search_with_stats = getattr(self._lexical_index, "search_with_stats", None)
                if callable(search_with_stats):
                    hits, stats = await search_with_stats(str(workspace_id), query, self._bm25_k)
                    span.update(
                        metadata={
                            "bm25_candidates": len(hits),
                            "bm25_ms": stats.latency_ms,
                            "bm25_cache_hit": stats.cache_hit,
                            "bm25_rebuild_ms": stats.rebuild_ms,
                            "index_version": stats.index_version,
                        }
                    )
                    return hits, stats
                hits = await self._lexical_index.search(str(workspace_id), query, self._bm25_k)
                span.update(metadata={"bm25_candidates": len(hits)})
                return hits, None
            except Exception as exc:
                span.update(
                    level="WARNING",
                    status_message=type(exc).__name__,
                    metadata={"error_type": type(exc).__name__},
                )
                raise

    async def _execute_branch[T](
        self,
        branch_name: str,
        coro: Coroutine[Any, Any, T],
        workspace_id: UUID,
        fallback: T,
    ) -> tuple[T, bool, float]:
        """Run one retrieval branch under timeout, recording latency and degradation."""
        started = time.perf_counter()
        try:
            result = await asyncio.wait_for(coro, timeout=self._branch_timeout_seconds)
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return result, False, elapsed_ms
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            logger.warning(
                "hybrid_branch_failed",
                workspace_id=str(workspace_id),
                branch=branch_name,
                error_type=type(exc).__name__,
                latency_ms=elapsed_ms,
            )
            return fallback, True, elapsed_ms

    async def retrieve(
        self,
        *,
        workspace_id: UUID,
        query: str,
        top_k: int | None = None,
    ) -> HybridSearchResultDTO:
        """Run parallel dense + BM25 search, RRF fusion, and PostgreSQL active chunk check."""
        started = time.perf_counter()
        cleaned_query = query.strip()
        if not cleaned_query:
            return HybridSearchResultDTO(
                hits=[],
                degraded_branches=[],
                dense_candidates=0,
                bm25_candidates=0,
                fused_candidates=0,
                latency_ms=0.0,
            )

        effective_top_k = self._fused_k if top_k is None else min(top_k, self._fused_k)
        if effective_top_k <= 0:
            return HybridSearchResultDTO(
                hits=[],
                degraded_branches=[],
                dense_candidates=0,
                bm25_candidates=0,
                fused_candidates=0,
                latency_ms=0.0,
            )

        with self._tracer.start_span(
            name="rag.hybrid_retrieval",
            metadata={"workspace_id": str(workspace_id)},
        ) as hybrid_span:
            (
                (dense_hits, dense_failed, dense_ms),
                (
                    (bm25_hits, bm25_stats),
                    bm25_failed,
                    bm25_ms,
                ),
            ) = await asyncio.gather(
                self._execute_branch(
                    "dense",
                    self._retrieve_dense(workspace_id, cleaned_query),
                    workspace_id,
                    [],
                ),
                self._execute_branch(
                    "bm25",
                    self._retrieve_bm25(workspace_id, cleaned_query),
                    workspace_id,
                    ([], None),
                ),
            )

            degraded_branches: list[str] = []
            if dense_failed:
                degraded_branches.append("dense")
            if bm25_failed:
                degraded_branches.append("bm25")

            if dense_failed and bm25_failed:
                hybrid_span.update(
                    level="ERROR",
                    status_message="RETRIEVAL_UNAVAILABLE",
                    metadata={
                        "error_type": "ServiceUnavailableError",
                        "error_code": "RETRIEVAL_UNAVAILABLE",
                        "degraded_branches": degraded_branches,
                        "dense_ms": dense_ms,
                        "bm25_ms": bm25_ms,
                    },
                )
                logger.error(
                    "hybrid_all_branches_failed",
                    workspace_id=str(workspace_id),
                    dense_ms=dense_ms,
                    bm25_ms=bm25_ms,
                )
                raise ServiceUnavailableError(
                    "Retrieval backends are temporarily unavailable.",
                    code="RETRIEVAL_UNAVAILABLE",
                )

            with self._tracer.start_span(
                name="retrieval.rrf_verify",
                metadata={
                    "workspace_id": str(workspace_id),
                    "dense_candidates": len(dense_hits),
                    "bm25_candidates": len(bm25_hits),
                },
            ) as rrf_span:
                fused = reciprocal_rank_fusion(
                    dense_hits,
                    bm25_hits,
                    k=self._rrf_k,
                    top_k=effective_top_k,
                )

                index_version: int | None = (
                    bm25_stats.index_version if bm25_stats is not None else None
                )
                bm25_cache_hit: bool | None = (
                    bm25_stats.cache_hit if bm25_stats is not None else None
                )
                bm25_rebuild_ms: float | None = (
                    bm25_stats.rebuild_ms if bm25_stats is not None else None
                )

                pg_started = time.perf_counter()
                if fused:
                    async with self._session_factory() as session:
                        doc_repo = self._document_repo_factory(session)
                        verified_chunks = await doc_repo.verify_active_chunks_with_source(
                            workspace_id, [item.chunk_id for item in fused]
                        )
                        if index_version is None and hasattr(session, "execute"):
                            index_version = await doc_repo.get_workspace_index_version(workspace_id)
                else:
                    verified_chunks = []
                    if index_version is None:
                        async with self._session_factory() as session:
                            if hasattr(session, "execute"):
                                index_version = await self._document_repo_factory(
                                    session
                                ).get_workspace_index_version(workspace_id)
                pg_verify_ms = round((time.perf_counter() - pg_started) * 1000.0, 2)

                fused_by_id = {item.chunk_id: item for item in fused}
                hits = [
                    HybridSearchHitDTO(
                        chunk=chunk,
                        rrf_score=fused_by_id[chunk.id].rrf_score,
                        dense_rank=fused_by_id[chunk.id].dense_rank,
                        dense_score=fused_by_id[chunk.id].dense_score,
                        bm25_rank=fused_by_id[chunk.id].bm25_rank,
                        bm25_score=fused_by_id[chunk.id].bm25_score,
                    )
                    for chunk in verified_chunks
                ]
                rrf_span.update(
                    metadata={
                        "fused_candidates": len(fused),
                        "verified_candidates": len(hits),
                        "pg_verify_ms": pg_verify_ms,
                        "index_version": index_version,
                        "bm25_cache_hit": bm25_cache_hit,
                        "bm25_rebuild_ms": bm25_rebuild_ms,
                    }
                )

            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            hybrid_span.update(
                metadata={
                    "index_version": index_version,
                    "dense_candidates": len(dense_hits),
                    "bm25_candidates": len(bm25_hits),
                    "fused_candidates": len(fused),
                    "verified_candidates": len(hits),
                    "degraded_branches": degraded_branches,
                    "dense_ms": dense_ms,
                    "bm25_ms": bm25_ms,
                    "pg_verify_ms": pg_verify_ms,
                    "bm25_cache_hit": bm25_cache_hit,
                    "bm25_rebuild_ms": bm25_rebuild_ms,
                    "latency_ms": latency_ms,
                }
            )
        logger.info(
            "hybrid_search_completed",
            workspace_id=str(workspace_id),
            index_version=index_version,
            dense_candidates=len(dense_hits),
            bm25_candidates=len(bm25_hits),
            fused_candidates=len(fused),
            verified_count=len(hits),
            degraded_branches=degraded_branches,
            dense_ms=dense_ms,
            bm25_ms=bm25_ms,
            pg_verify_ms=pg_verify_ms,
            bm25_cache_hit=bm25_cache_hit,
            bm25_rebuild_ms=bm25_rebuild_ms,
            latency_ms=latency_ms,
        )
        return HybridSearchResultDTO(
            hits=hits,
            degraded_branches=degraded_branches,
            dense_candidates=len(dense_hits),
            bm25_candidates=len(bm25_hits),
            fused_candidates=len(fused),
            latency_ms=latency_ms,
            index_version=index_version,
            dense_ms=dense_ms,
            bm25_ms=bm25_ms,
            pg_verify_ms=pg_verify_ms,
            bm25_cache_hit=bm25_cache_hit,
            bm25_rebuild_ms=bm25_rebuild_ms,
        )
