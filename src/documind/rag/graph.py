"""LangGraph StateGraph orchestrating grounded RAG retrieval, generation, and citations."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Literal, Protocol

from langgraph.graph import END, START, StateGraph

from documind.core.logging import get_logger
from documind.domain.ports import LLM
from documind.observability import NOOP_TRACER, ObservabilityTracer, has_active_trace
from documind.rag.citations import validate_citations
from documind.rag.prompts import (
    MAX_CONTEXT_BYTES,
    MAX_HISTORY_BYTES,
    MAX_HISTORY_TURNS,
    MAX_QUESTION_BYTES,
    MAX_QUESTION_CHARS,
    NO_EVIDENCE_TEXT,
    build_rag_messages,
    estimate_fallback_settlement_tokens,
    estimate_tight_dispatch_reservation,
)
from documind.rag.rewrite import (
    BeforeRewriteHook,
    OnRewriteSettledHook,
    needs_rewrite,
    rewrite_query,
)
from documind.rag.state import RagState

logger = get_logger(__name__)


class RetrievalRunner(Protocol):
    """Minimal retrieval contract consumed by the LangGraph retrieve node."""

    async def retrieve_and_rerank(
        self,
        *,
        workspace_id: Any,
        query: str,
        top_k: int | None = None,
        rerank: bool = True,
        apply_min_score: bool = False,
    ) -> Any: ...


BeforeDispatchHook = Callable[[list[dict[str, str]], int], Awaitable[float]]
NoEvidenceHook = Callable[[], Awaitable[None]]
StageHook = Callable[[str], Awaitable[None]]


def _route_after_retrieve(state: RagState) -> Literal["no_evidence_reply", "generate_answer"]:
    if not state.get("has_relevant_evidence") or not state.get("context_passages"):
        return "no_evidence_reply"
    return "generate_answer"


def _register_pre_gen_nodes(
    graph: StateGraph[RagState, None, RagState, RagState],
    *,
    retrieval_service: RetrievalRunner,
    rewrite_llm: LLM | None = None,
    before_rewrite: BeforeRewriteHook | None = None,
    on_rewrite_settled: OnRewriteSettledHook | None = None,
    on_stage: StageHook | None = None,
    tracer: ObservabilityTracer = NOOP_TRACER,
) -> None:
    def route_after_start(state: RagState) -> Literal["rewrite_query", "retrieve"]:
        if (
            rewrite_llm is not None
            and state.get("rewrite_enabled", True)
            and needs_rewrite(state.get("question", ""), state.get("history", []))
        ):
            return "rewrite_query"
        return "retrieve"

    async def rewrite_node(state: RagState) -> dict[str, Any]:
        if on_stage is not None:
            await on_stage("rewriting")
        rewrite_model = state.get("rewrite_model", state.get("model", "fake"))
        with tracer.start_generation(
            name="rag.rewrite",
            model=rewrite_model,
            metadata={
                "workspace_id": str(state["workspace_id"]),
                "snapshot_max_seq": state.get("snapshot_max_seq", 0),
                "question_len": len(state.get("question", "")),
                "rewrite_enabled": state.get("rewrite_enabled", True),
            },
        ) as rw_span:
            started = time.perf_counter()
            result = await rewrite_query(
                rewrite_llm=rewrite_llm,
                question=state["question"],
                history=state.get("history", []),
                model=rewrite_model,
                timeout_seconds=state.get("rewrite_timeout_seconds", 3.0),
                max_tokens=state.get("rewrite_max_tokens", 128),
                rewrite_enabled=state.get("rewrite_enabled", True),
                rewrite_key=state.get("rewrite_key"),
                before_rewrite=before_rewrite,
                on_rewrite_settled=on_rewrite_settled,
            )
            rewrite_ms = round((time.perf_counter() - started) * 1000.0, 2)
            rw_span.update(
                metadata={
                    "rewrite_applied": result.rewrite_applied,
                    "rewrite_fallback_reason": result.fallback_reason,
                    "rewrite_ms": rewrite_ms,
                    "provider_usage_missing": result.provider_usage_missing,
                    "rewrite_prompt_tokens": result.prompt_tokens,
                    "rewrite_completion_tokens": result.completion_tokens,
                    "rewrite_total_tokens": result.total_tokens,
                },
                usage_details={
                    "input": result.prompt_tokens,
                    "output": result.completion_tokens,
                    "total": result.total_tokens,
                },
            )
        return {
            "search_query": result.search_query,
            "rewrite_applied": result.rewrite_applied,
            "rewrite_fallback_reason": result.fallback_reason,
            "rewrite_ms": rewrite_ms,
            "rewrite_prompt_tokens": result.prompt_tokens,
            "rewrite_completion_tokens": result.completion_tokens,
            "rewrite_total_tokens": result.total_tokens,
        }

    async def retrieve_node(state: RagState) -> dict[str, Any]:
        if on_stage is not None:
            await on_stage("retrieving")
        started = time.perf_counter()
        effective_query = state.get("search_query") or state["question"]
        result = await retrieval_service.retrieve_and_rerank(
            workspace_id=state["workspace_id"],
            query=effective_query,
            top_k=None,
            rerank=True,
            apply_min_score=True,
        )
        retrieval_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return {
            "search_query": effective_query,
            "rewrite_applied": bool(state.get("rewrite_applied", False)),
            "rewrite_fallback_reason": state.get("rewrite_fallback_reason"),
            "context_passages": list(result.context_passages),
            "has_relevant_evidence": bool(result.has_relevant_evidence),
            "degraded_branches": list(result.degraded_branches),
            "reranked": bool(result.reranked),
            "reranker_model": str(result.reranker_model),
            "reranker_state": str(result.reranker_state),
            "index_version": getattr(result, "index_version", None),
            "dense_ms": float(getattr(result, "dense_ms", 0.0)),
            "bm25_ms": float(getattr(result, "bm25_ms", 0.0)),
            "pg_verify_ms": float(getattr(result, "pg_verify_ms", 0.0)),
            "bm25_cache_hit": getattr(result, "bm25_cache_hit", None),
            "bm25_rebuild_ms": getattr(result, "bm25_rebuild_ms", None),
            "retrieval_ms": retrieval_ms,
            "rerank_ms": float(getattr(result, "rerank_latency_ms", 0.0)),
            "top_rerank_score": getattr(result, "top_rerank_score", None),
            "rerank_min_score": getattr(result, "rerank_min_score", None),
        }

    graph.add_node("rewrite_query", rewrite_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_conditional_edges(
        START,
        route_after_start,
        {"rewrite_query": "rewrite_query", "retrieve": "retrieve"},
    )
    graph.add_edge("rewrite_query", "retrieve")


class _TracedCompiledGraph:
    """Thin wrapper opening a root trace for standalone RAG graph runs if none is active."""

    def __init__(self, compiled: Any, *, tracer: ObservabilityTracer, trace_name: str) -> None:
        self._compiled = compiled
        self._tracer = tracer
        self._trace_name = trace_name

    async def ainvoke(self, state: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        trace_id = state.get("trace_id") if isinstance(state, Mapping) else None
        if self._tracer.enabled and trace_id and not has_active_trace():
            workspace_id = state.get("workspace_id")
            conversation_id = state.get("conversation_id")
            question = state.get("question")
            metadata: dict[str, Any] = {
                "request_id": state.get("request_id"),
                "workspace_id": str(workspace_id) if workspace_id is not None else None,
                "conversation_id": str(conversation_id) if conversation_id is not None else None,
                "pipeline_version": state.get("pipeline_version"),
                "question_len": len(question) if isinstance(question, str) else None,
            }
            with self._tracer.start_trace(
                name=self._trace_name,
                trace_id=trace_id,
                version=state.get("pipeline_version"),
                metadata=metadata,
            ):
                res: dict[str, Any] = await self._compiled.ainvoke(state, *args, **kwargs)
                return res
        out: dict[str, Any] = await self._compiled.ainvoke(state, *args, **kwargs)
        return out

    def __getattr__(self, name: str) -> Any:
        return getattr(self._compiled, name)


def build_rag_pre_gen_graph(
    *,
    retrieval_service: RetrievalRunner,
    rewrite_llm: LLM | None = None,
    before_rewrite: BeforeRewriteHook | None = None,
    on_rewrite_settled: OnRewriteSettledHook | None = None,
    on_stage: StageHook | None = None,
    tracer: ObservabilityTracer = NOOP_TRACER,
) -> Any:
    """Compile the Phase 7 pre-generation RAG workflow (`START -> [rewrite] -> retrieve -> END`)."""
    graph = StateGraph(RagState)
    _register_pre_gen_nodes(
        graph,
        retrieval_service=retrieval_service,
        rewrite_llm=rewrite_llm,
        before_rewrite=before_rewrite,
        on_rewrite_settled=on_rewrite_settled,
        on_stage=on_stage,
        tracer=tracer,
    )
    graph.add_edge("retrieve", END)
    compiled = graph.compile()
    if tracer is NOOP_TRACER:
        return compiled
    return _TracedCompiledGraph(compiled, tracer=tracer, trace_name="rag.pre_gen")


def build_rag_graph(
    *,
    retrieval_service: RetrievalRunner,
    llm: LLM,
    rewrite_llm: LLM | None = None,
    before_rewrite: BeforeRewriteHook | None = None,
    on_rewrite_settled: OnRewriteSettledHook | None = None,
    before_dispatch: BeforeDispatchHook | None = None,
    on_no_evidence: NoEvidenceHook | None = None,
    on_stage: StageHook | None = None,
    tracer: ObservabilityTracer = NOOP_TRACER,
) -> Any:
    """Compile the LangGraph RAG workflow (`START -> [rewrite] -> retrieve -> ...`)."""

    async def no_evidence_reply_node(state: RagState) -> dict[str, Any]:
        with tracer.start_span(
            name="rag.no_evidence",
            metadata={
                "workspace_id": str(state["workspace_id"]),
                "snapshot_max_seq": state.get("snapshot_max_seq", 0),
                "degraded_branches": state.get("degraded_branches", []),
                "has_relevant_evidence": False,
                "insufficient_evidence": True,
            },
        ):
            if on_no_evidence is not None:
                await on_no_evidence()
            logger.info(
                "rag_insufficient_evidence",
                workspace_id=str(state["workspace_id"]),
                snapshot_max_seq=state.get("snapshot_max_seq", 0),
                degraded_branches=state.get("degraded_branches", []),
            )
        return {
            "messages": [],
            "tight_reserve_tokens": 0,
            "raw_answer": NO_EVIDENCE_TEXT,
            "answer": NO_EVIDENCE_TEXT,
            "insufficient_evidence": True,
            "citations": [],
            "warnings": [],
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "fallback_tokens": None,
            "provider_usage_missing": False,
        }

    async def generate_answer_node(state: RagState) -> dict[str, Any]:
        messages = build_rag_messages(
            question=state["question"],
            passages=state["context_passages"],
            history=state.get("history", []),
            context_k=state.get("context_k", 8),
            max_history_turns=state.get("max_history_turns", MAX_HISTORY_TURNS),
            max_history_bytes=state.get("max_history_bytes", MAX_HISTORY_BYTES),
            max_question_chars=state.get("max_question_chars", MAX_QUESTION_CHARS),
            max_question_bytes=state.get("max_question_bytes", MAX_QUESTION_BYTES),
            max_context_bytes=state.get("max_context_bytes", MAX_CONTEXT_BYTES),
        )
        max_tokens = state.get("max_tokens", 1024)
        tight_reserve = estimate_tight_dispatch_reservation(messages, max_tokens=max_tokens)

        effective_timeout = state.get("timeout_seconds", 20.0)
        if before_dispatch is not None:
            effective_timeout = await before_dispatch(messages, tight_reserve)

        model_name = state.get("model", "fake")
        provider_name = state.get("llm_provider") or getattr(llm, "_provider", None)
        with tracer.start_generation(
            name="rag.generation",
            model=model_name,
            metadata={
                "workspace_id": str(state["workspace_id"]),
                "llm_provider": provider_name,
                "context_passages_count": len(state.get("context_passages", [])),
                "history_turns": len(state.get("history", [])),
            },
        ) as gen_span:
            started = time.perf_counter()
            try:
                completion = await llm.complete_with_usage(
                    messages,
                    model=model_name,
                    timeout=effective_timeout,
                    max_tokens=max_tokens,
                )
            except Exception as exc:
                llm_ms = round((time.perf_counter() - started) * 1000.0, 2)
                gen_span.update(
                    level="ERROR",
                    status_message=type(exc).__name__,
                    metadata={
                        "error_type": type(exc).__name__,
                        "error_code": getattr(exc, "code", None),
                        "llm_ms": llm_ms,
                    },
                )
                raise

            llm_ms = round((time.perf_counter() - started) * 1000.0, 2)
            usage = completion.usage
            usage_missing = (
                usage.prompt_tokens is None
                and usage.completion_tokens is None
                and usage.total_tokens is None
            )
            fallback_tokens = (
                estimate_fallback_settlement_tokens(messages, completion.content)
                if usage_missing
                else None
            )
            if usage_missing:
                logger.info(
                    "provider_usage_missing",
                    workspace_id=str(state["workspace_id"]),
                    model=completion.model,
                    estimated_fallback_tokens=fallback_tokens,
                )
            gen_span.update(
                model=completion.model or model_name,
                metadata={
                    "llm_ms": llm_ms,
                    "finish_reason": completion.finish_reason,
                    "provider_usage_missing": usage_missing,
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "total_tokens": usage.total_tokens,
                },
                usage_details={
                    "input": usage.prompt_tokens,
                    "output": usage.completion_tokens,
                    "total": usage.total_tokens,
                },
            )

        return {
            "messages": messages,
            "tight_reserve_tokens": tight_reserve,
            "raw_answer": completion.content,
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens,
            "fallback_tokens": fallback_tokens,
            "provider_usage_missing": usage_missing,
            "llm_ms": llm_ms,
        }

    async def validate_citations_node(state: RagState) -> dict[str, Any]:
        with tracer.start_span(
            name="rag.citations",
            metadata={
                "workspace_id": str(state["workspace_id"]),
                "strict_citations": state.get("strict_citations", True),
            },
        ) as cit_span:
            started = time.perf_counter()
            raw_answer = state.get("raw_answer", "")
            validation = validate_citations(
                raw_answer,
                state.get("context_passages", []),
                strict_citations=state.get("strict_citations", True),
            )
            validate_ms = round((time.perf_counter() - started) * 1000.0, 2)
            cit_span.update(
                metadata={
                    "citation_count": len(validation.citations),
                    "warnings": list(validation.warnings),
                    "insufficient_evidence": validation.insufficient_evidence,
                    "answer_modified": validation.answer != raw_answer,
                    "validate_ms": validate_ms,
                }
            )
        return {
            "answer": validation.answer,
            "citations": validation.citations,
            "insufficient_evidence": validation.insufficient_evidence,
            "warnings": list(validation.warnings),
            "validate_ms": validate_ms,
        }

    graph = StateGraph(RagState)
    _register_pre_gen_nodes(
        graph,
        retrieval_service=retrieval_service,
        rewrite_llm=rewrite_llm,
        before_rewrite=before_rewrite,
        on_rewrite_settled=on_rewrite_settled,
        on_stage=on_stage,
        tracer=tracer,
    )
    graph.add_node("no_evidence_reply", no_evidence_reply_node)
    graph.add_node("generate_answer", generate_answer_node)
    graph.add_node("validate_citations", validate_citations_node)

    graph.add_conditional_edges(
        "retrieve",
        _route_after_retrieve,
        {
            "no_evidence_reply": "no_evidence_reply",
            "generate_answer": "generate_answer",
        },
    )
    graph.add_edge("no_evidence_reply", END)
    graph.add_edge("generate_answer", "validate_citations")
    graph.add_edge("validate_citations", END)
    compiled = graph.compile()
    if tracer is NOOP_TRACER:
        return compiled
    return _TracedCompiledGraph(compiled, tracer=tracer, trace_name="rag.workflow")
