"""Application retrieval orchestration combining HybridRetriever, Reranker, and context prep."""

from __future__ import annotations

import contextvars
import time
from collections.abc import Awaitable, Callable
from uuid import UUID

from documind.core.logging import get_logger
from documind.domain.models import (
    HybridSearchHitDTO,
    RerankedHitDTO,
    RerankedSearchResultDTO,
    RerankerState,
    VerifiedChunkDTO,
)
from documind.domain.ports import Passage, Reranker
from documind.observability import NOOP_TRACER, ObservabilityTracer
from documind.retrieval.context import prepare_evidence_context
from documind.retrieval.hybrid import HybridRetriever
from documind.retrieval.reranker import FastEmbedReranker, logistic_display_score

logger = get_logger(__name__)

_STAGE_CALLBACK: contextvars.ContextVar[Callable[[str], Awaitable[None]] | None] = (
    contextvars.ContextVar("retrieval_stage_callback", default=None)
)


def set_retrieval_stage_callback(
    callback: Callable[[str], Awaitable[None]] | None,
) -> contextvars.Token[Callable[[str], Awaitable[None]] | None]:
    """Bind an optional async stage callback for live reranking progress events."""
    return _STAGE_CALLBACK.set(callback)


def reset_retrieval_stage_callback(
    token: contextvars.Token[Callable[[str], Awaitable[None]] | None],
) -> None:
    """Restore previous retrieval stage callback binding."""
    _STAGE_CALLBACK.reset(token)


_MAX_RERANK_FILENAME_CHARS = 200
_MAX_RERANK_HEADING_CHARS = 250


def format_rerank_passage_text(chunk: VerifiedChunkDTO) -> str:
    """Prepend authorized document metadata to rerank input without altering chunk content.

    Only reads filename/heading from the workspace-verified PG VerifiedChunkDTO so
    cross-tenant metadata can never leak and downstream citation/context payloads remain intact.
    """
    header_parts: list[str] = []
    if chunk.filename:
        clean_filename = " ".join(chunk.filename.split()).strip()[:_MAX_RERANK_FILENAME_CHARS]
        if clean_filename:
            header_parts.append(f"Document: {clean_filename}")
    if chunk.heading:
        clean_heading = " ".join(chunk.heading.split()).strip()[:_MAX_RERANK_HEADING_CHARS]
        if clean_heading:
            header_parts.append(f"Section: {clean_heading}")
    if not header_parts:
        return chunk.content
    return f"{chr(10).join(header_parts)}\n\n{chunk.content}"


class RetrievalService:
    """Orchestrates PG-authorized hybrid retrieval, bounded reranking, and Phase 6 context prep."""

    def __init__(
        self,
        *,
        hybrid_retriever: HybridRetriever,
        reranker: Reranker,
        reranker_model_name: str,
        rerank_in: int = 30,
        context_k: int = 8,
        context_max_chars: int = 16_000,
        rerank_min_score: float | None = None,
        tracer: ObservabilityTracer = NOOP_TRACER,
    ) -> None:
        self._hybrid_retriever = hybrid_retriever
        self._reranker = reranker
        self._reranker_model_name = reranker_model_name
        self._rerank_in = rerank_in
        self._context_k = context_k
        self._context_max_chars = context_max_chars
        self._rerank_min_score = rerank_min_score
        self._tracer = tracer

    def _current_reranker_state(self) -> RerankerState:
        if isinstance(self._reranker, FastEmbedReranker):
            return self._reranker.state
        state_attr = getattr(self._reranker, "state", "ready")
        if state_attr == "loading":
            return "loading"
        if state_attr == "failed":
            return "failed"
        return "ready"

    @staticmethod
    def _to_unreranked_hit(
        hit: HybridSearchHitDTO,
        *,
        passed_min_score: bool | None = None,
    ) -> RerankedHitDTO:
        return RerankedHitDTO(
            chunk=hit.chunk,
            rrf_score=hit.rrf_score,
            dense_rank=hit.dense_rank,
            dense_score=hit.dense_score,
            bm25_rank=hit.bm25_rank,
            bm25_score=hit.bm25_score,
            rerank_score=None,
            rerank_score_normalized=None,
            rerank_rank=None,
            passed_min_score=passed_min_score,
        )

    async def retrieve_and_rerank(
        self,
        *,
        workspace_id: UUID,
        query: str,
        top_k: int | None = None,
        rerank: bool = True,
        apply_min_score: bool = False,
    ) -> RerankedSearchResultDTO:
        """Run hybrid retrieval followed by optional bounded cross-encoder reranking."""
        started = time.perf_counter()
        hybrid_result = await self._hybrid_retriever.retrieve(
            workspace_id=workspace_id,
            query=query,
            top_k=None if rerank else top_k,
        )

        if not hybrid_result.hits:
            total_latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            logger.info(
                "retrieval_pipeline_completed",
                workspace_id=str(workspace_id),
                index_version=hybrid_result.index_version,
                dense_candidates=hybrid_result.dense_candidates,
                bm25_candidates=hybrid_result.bm25_candidates,
                fused_candidates=hybrid_result.fused_candidates,
                rerank_candidates=0,
                returned_hits=0,
                context_passages_count=0,
                reranked=False,
                reranker_model=self._reranker_model_name if rerank else "",
                reranker_state=self._current_reranker_state(),
                top_rerank_score=None,
                rerank_min_score=self._rerank_min_score,
                has_relevant_evidence=False,
                degraded_branches=list(hybrid_result.degraded_branches),
                dense_ms=hybrid_result.dense_ms,
                bm25_ms=hybrid_result.bm25_ms,
                pg_verify_ms=hybrid_result.pg_verify_ms,
                bm25_cache_hit=hybrid_result.bm25_cache_hit,
                bm25_rebuild_ms=hybrid_result.bm25_rebuild_ms,
                rerank_latency_ms=0.0,
                latency_ms=total_latency_ms,
            )
            return RerankedSearchResultDTO(
                hits=[],
                context_passages=[],
                degraded_branches=list(hybrid_result.degraded_branches),
                dense_candidates=hybrid_result.dense_candidates,
                bm25_candidates=hybrid_result.bm25_candidates,
                fused_candidates=hybrid_result.fused_candidates,
                rerank_candidates=0,
                reranked=False,
                reranker_model=self._reranker_model_name if rerank else "",
                reranker_state=self._current_reranker_state(),
                has_relevant_evidence=False,
                latency_ms=total_latency_ms,
                rerank_latency_ms=0.0,
                index_version=hybrid_result.index_version,
                dense_ms=hybrid_result.dense_ms,
                bm25_ms=hybrid_result.bm25_ms,
                pg_verify_ms=hybrid_result.pg_verify_ms,
                bm25_cache_hit=hybrid_result.bm25_cache_hit,
                bm25_rebuild_ms=hybrid_result.bm25_rebuild_ms,
                top_rerank_score=None,
                rerank_min_score=self._rerank_min_score,
            )

        if not rerank:
            selected = [self._to_unreranked_hit(h) for h in hybrid_result.hits]
            if top_k is not None:
                selected = selected[:top_k]
            with self._tracer.start_span(
                name="rag.context_build",
                metadata={
                    "workspace_id": str(workspace_id),
                    "context_k": min(self._context_k, len(selected)),
                },
            ) as ctx_span:
                context_passages = prepare_evidence_context(
                    selected,
                    context_k=min(self._context_k, len(selected)),
                    max_chars=self._context_max_chars,
                )
                ctx_span.update(
                    metadata={
                        "context_passages_count": len(context_passages),
                        "context_chars_total": sum(len(p.content) for p in context_passages),
                        "has_relevant_evidence": bool(selected),
                    }
                )
            total_latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return RerankedSearchResultDTO(
                hits=selected,
                context_passages=context_passages,
                degraded_branches=list(hybrid_result.degraded_branches),
                dense_candidates=hybrid_result.dense_candidates,
                bm25_candidates=hybrid_result.bm25_candidates,
                fused_candidates=hybrid_result.fused_candidates,
                rerank_candidates=0,
                reranked=False,
                reranker_model="",
                reranker_state=self._current_reranker_state(),
                has_relevant_evidence=bool(selected),
                latency_ms=total_latency_ms,
                rerank_latency_ms=0.0,
                index_version=hybrid_result.index_version,
                dense_ms=hybrid_result.dense_ms,
                bm25_ms=hybrid_result.bm25_ms,
                pg_verify_ms=hybrid_result.pg_verify_ms,
                bm25_cache_hit=hybrid_result.bm25_cache_hit,
                bm25_rebuild_ms=hybrid_result.bm25_rebuild_ms,
                top_rerank_score=None,
                rerank_min_score=self._rerank_min_score,
            )

        # PG authorization already enforced; slice strictly to bounded rerank_in
        candidates = hybrid_result.hits[: self._rerank_in]
        authorized_by_id: dict[str, HybridSearchHitDTO] = {str(h.chunk.id): h for h in candidates}
        passages = [
            Passage(chunk_id=str(h.chunk.id), text=format_rerank_passage_text(h.chunk))
            for h in candidates
        ]
        output_limit = self._context_k if top_k is None else top_k
        degraded_branches = list(hybrid_result.degraded_branches)

        rerank_cb = _STAGE_CALLBACK.get()
        if rerank_cb is not None:
            await rerank_cb("reranking")
        rerank_started = time.perf_counter()
        reranked_hits: list[RerankedHitDTO] = []
        reranked_ok = False
        top_rerank_score: float | None = None

        with self._tracer.start_span(
            name="retrieval.rerank",
            metadata={
                "workspace_id": str(workspace_id),
                "reranker_model": self._reranker_model_name,
                "reranker_state": self._current_reranker_state(),
                "rerank_candidates": len(passages),
                "rerank_min_score": self._rerank_min_score,
            },
        ) as rerank_span:
            try:
                scored_passages = await self._reranker.rerank(
                    query,
                    passages,
                    top_n=len(passages),
                )
                seen_ids: set[str] = set()
                for scored in scored_passages:
                    if scored.chunk_id in seen_ids or scored.chunk_id not in authorized_by_id:
                        logger.warning(
                            "reranker_rejected_invalid_candidate",
                            workspace_id=str(workspace_id),
                            candidate_known=scored.chunk_id in authorized_by_id,
                        )
                        continue
                    seen_ids.add(scored.chunk_id)
                    base_hit = authorized_by_id[scored.chunk_id]
                    raw_score = float(scored.score)
                    passed = (
                        True
                        if self._rerank_min_score is None
                        else raw_score >= self._rerank_min_score
                    )
                    reranked_hits.append(
                        RerankedHitDTO(
                            chunk=base_hit.chunk,
                            rrf_score=base_hit.rrf_score,
                            dense_rank=base_hit.dense_rank,
                            dense_score=base_hit.dense_score,
                            bm25_rank=base_hit.bm25_rank,
                            bm25_score=base_hit.bm25_score,
                            rerank_score=raw_score,
                            rerank_score_normalized=logistic_display_score(raw_score),
                            rerank_rank=len(reranked_hits) + 1,
                            passed_min_score=passed,
                        )
                    )
                reranked_ok = True
            except Exception as exc:
                rerank_elapsed_ms = round((time.perf_counter() - rerank_started) * 1000.0, 2)
                degraded_branches.append("reranker")
                rerank_span.update(
                    level="WARNING",
                    status_message=type(exc).__name__,
                    metadata={
                        "error_type": type(exc).__name__,
                        "reranked": False,
                        "rerank_ms": rerank_elapsed_ms,
                        "degraded_branches": degraded_branches,
                    },
                )
                logger.warning(
                    "reranker_degraded",
                    workspace_id=str(workspace_id),
                    error_type=type(exc).__name__,
                    candidate_count=len(passages),
                    reranker_state=self._current_reranker_state(),
                    rerank_latency_ms=rerank_elapsed_ms,
                )
                reranked_hits = [self._to_unreranked_hit(h) for h in candidates[:output_limit]]

            rerank_latency_ms = round((time.perf_counter() - rerank_started) * 1000.0, 2)

            if reranked_ok:
                if not reranked_hits:
                    has_relevant_evidence = False
                else:
                    # Capture raw cross-encoder logit (distinct from normalized display score)
                    # prior to threshold filtering so rejected turns remain diagnosable.
                    top_rerank_score = reranked_hits[0].rerank_score
                    if self._rerank_min_score is None:
                        has_relevant_evidence = True
                    else:
                        has_relevant_evidence = (
                            top_rerank_score is not None
                            and top_rerank_score >= self._rerank_min_score
                        )

                if apply_min_score and self._rerank_min_score is not None:
                    reranked_hits = [h for h in reranked_hits if h.passed_min_score is True]

                selected_hits = reranked_hits[:output_limit]
                rerank_span.update(
                    metadata={
                        "reranked": True,
                        "rerank_ms": rerank_latency_ms,
                        "top_rerank_score": top_rerank_score,
                        "returned_hits": len(selected_hits),
                        "has_relevant_evidence": has_relevant_evidence,
                    }
                )
            else:
                has_relevant_evidence = bool(reranked_hits)
                selected_hits = reranked_hits[:output_limit]
                rerank_span.update(
                    metadata={
                        "returned_hits": len(selected_hits),
                        "has_relevant_evidence": has_relevant_evidence,
                    }
                )

        with self._tracer.start_span(
            name="rag.context_build",
            metadata={
                "workspace_id": str(workspace_id),
                "context_k": min(self._context_k, len(selected_hits)),
            },
        ) as ctx_span:
            context_passages = prepare_evidence_context(
                selected_hits,
                context_k=min(self._context_k, len(selected_hits)),
                max_chars=self._context_max_chars,
            )
            ctx_span.update(
                metadata={
                    "context_passages_count": len(context_passages),
                    "context_chars_total": sum(len(p.content) for p in context_passages),
                    "has_relevant_evidence": has_relevant_evidence,
                }
            )
        total_latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

        logger.info(
            "retrieval_pipeline_completed",
            workspace_id=str(workspace_id),
            index_version=hybrid_result.index_version,
            dense_candidates=hybrid_result.dense_candidates,
            bm25_candidates=hybrid_result.bm25_candidates,
            fused_candidates=hybrid_result.fused_candidates,
            rerank_candidates=len(passages),
            returned_hits=len(selected_hits),
            context_passages_count=len(context_passages),
            reranked=reranked_ok,
            reranker_model=self._reranker_model_name,
            reranker_state=self._current_reranker_state(),
            top_rerank_score=top_rerank_score,
            rerank_min_score=self._rerank_min_score,
            has_relevant_evidence=has_relevant_evidence,
            degraded_branches=degraded_branches,
            dense_ms=hybrid_result.dense_ms,
            bm25_ms=hybrid_result.bm25_ms,
            pg_verify_ms=hybrid_result.pg_verify_ms,
            bm25_cache_hit=hybrid_result.bm25_cache_hit,
            bm25_rebuild_ms=hybrid_result.bm25_rebuild_ms,
            rerank_latency_ms=rerank_latency_ms,
            latency_ms=total_latency_ms,
        )

        return RerankedSearchResultDTO(
            hits=selected_hits,
            context_passages=context_passages,
            degraded_branches=degraded_branches,
            dense_candidates=hybrid_result.dense_candidates,
            bm25_candidates=hybrid_result.bm25_candidates,
            fused_candidates=hybrid_result.fused_candidates,
            rerank_candidates=len(passages),
            reranked=reranked_ok,
            reranker_model=self._reranker_model_name,
            reranker_state=self._current_reranker_state(),
            has_relevant_evidence=has_relevant_evidence,
            latency_ms=total_latency_ms,
            rerank_latency_ms=rerank_latency_ms,
            index_version=hybrid_result.index_version,
            dense_ms=hybrid_result.dense_ms,
            bm25_ms=hybrid_result.bm25_ms,
            pg_verify_ms=hybrid_result.pg_verify_ms,
            bm25_cache_hit=hybrid_result.bm25_cache_hit,
            bm25_rebuild_ms=hybrid_result.bm25_rebuild_ms,
            top_rerank_score=top_rerank_score,
            rerank_min_score=self._rerank_min_score,
        )
