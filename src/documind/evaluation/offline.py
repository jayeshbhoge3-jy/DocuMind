"""Isolated Mode A offline adapters over DocuMind retrieval, reranking, and RAG graph."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any
from uuid import UUID, uuid4

from documind.core.settings import Settings
from documind.core.telemetry import build_pipeline_version, estimate_turn_llm_cost_usd
from documind.domain.fakes import FakeEmbedder, FakeLLM, FakeReranker, FakeVectorStore
from documind.domain.models import (
    ChunkDraft,
    CitationDTO,
    ContextPassageDTO,
    ConversationMessageDTO,
    RerankedSearchResultDTO,
    VerifiedChunkDTO,
)
from documind.domain.ports import Reranker, VectorItem
from documind.evaluation.config import EvalConfig, build_eval_settings
from documind.evaluation.corpus import EVAL_WORKSPACE_ID, extract_and_chunk_document
from documind.evaluation.metrics import (
    EvaluatedCitation,
    EvaluatedSampleInput,
    RetrievedEvidenceItem,
)
from documind.evaluation.schemas import CorpusManifest, GoldenSample
from documind.observability import NOOP_TRACER
from documind.rag.graph import build_rag_graph
from documind.rag.prompts import PROMPT_VERSION
from documind.retrieval.hybrid import HybridRetriever
from documind.retrieval.lexical import BM25LexicalIndex
from documind.retrieval.reranker import FastEmbedReranker
from documind.retrieval.vector_store import make_collection_name
from documind.services.retrieval_service import RetrievalService


class EvalLexicalSnapshotReader:
    """In-memory LexicalSnapshotReader for production BM25LexicalIndex without PostgreSQL."""

    def __init__(
        self,
        *,
        workspace_id: UUID,
        chunks: Sequence[ChunkDraft],
        index_version: int = 1,
    ) -> None:
        self._workspace_id = workspace_id
        self._index_version = index_version
        self._rows: list[tuple[UUID, str]] = [(c.id, c.content) for c in chunks]

    async def get_index_version(self, workspace_id: UUID) -> int | None:
        if workspace_id != self._workspace_id:
            return None
        return self._index_version

    async def load_snapshot(self, workspace_id: UUID) -> tuple[int, list[tuple[UUID, str]]] | None:
        if workspace_id != self._workspace_id:
            return None
        return self._index_version, list(self._rows)


class EvalDocumentRepository:
    """In-memory tenant-scoped DocumentRepository substitute for HybridRetriever."""

    def __init__(
        self,
        *,
        workspace_id: UUID,
        embedding_model: str,
        embedding_version: str,
        embedding_dim: int,
        verified_by_chunk_id: dict[UUID, VerifiedChunkDTO],
        index_version: int = 1,
    ) -> None:
        self._workspace_id = workspace_id
        self._embedding_model = embedding_model
        self._embedding_version = embedding_version
        self._embedding_dim = embedding_dim
        self._verified_by_chunk_id = verified_by_chunk_id
        self._index_version = index_version

    async def get_workspace_active_embedding(
        self, workspace_id: UUID
    ) -> tuple[str | None, str | None, int | None]:
        if workspace_id != self._workspace_id:
            return None, None, None
        return self._embedding_model, self._embedding_version, self._embedding_dim

    async def get_workspace_index_version(self, workspace_id: UUID) -> int | None:
        if workspace_id != self._workspace_id:
            return None
        return self._index_version

    async def verify_active_chunks_with_source(
        self, workspace_id: UUID, chunk_ids: Sequence[UUID]
    ) -> list[VerifiedChunkDTO]:
        if workspace_id != self._workspace_id:
            return []
        verified: list[VerifiedChunkDTO] = []
        for cid in chunk_ids:
            row = self._verified_by_chunk_id.get(cid)
            if row is not None and row.workspace_id == workspace_id:
                verified.append(row)
        return verified


class _RecordingRetrievalRunner:
    """Wraps production RetrievalService to retain full ranked hits per turn."""

    def __init__(self, retrieval_service: RetrievalService, *, top_k: int) -> None:
        self._service = retrieval_service
        self._top_k = top_k
        self.last_result: RerankedSearchResultDTO | None = None

    async def retrieve_and_rerank(
        self,
        *,
        workspace_id: Any,
        query: str,
        top_k: int | None = None,
        rerank: bool = True,
        apply_min_score: bool = False,
    ) -> RerankedSearchResultDTO:
        effective_k = self._top_k if top_k is None else top_k
        result = await self._service.retrieve_and_rerank(
            workspace_id=workspace_id,
            query=query,
            top_k=effective_k,
            rerank=rerank,
            apply_min_score=apply_min_score,
        )
        self.last_result = result
        return result


@dataclass
class OfflineSampleOutcome:
    """Raw execution outcome for one evaluated golden sample prior to metric scoring."""

    sample: GoldenSample
    status: str  # "completed" | "failed"
    evaluated_input: EvaluatedSampleInput | None
    retrieved_chunk_ids: tuple[str, ...] = ()
    retrieved_doc_ids: tuple[str, ...] = ()
    retrieval_ranks: tuple[int, ...] = ()
    context_passages_text: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    retrieval_ms: float | None = None
    rerank_ms: float | None = None
    generation_ms: float | None = None
    total_ms: float = 0.0
    input_tokens: int | None = None
    output_tokens: int | None = None
    simulated_fallback_tokens: int | None = None
    estimated_cost_usd: float | None = None
    error_type: str | None = None
    error_message: str | None = None


@dataclass
class EvalWorkspaceBundle:
    """Isolated, self-contained evaluation runtime wired strictly to in-memory stores."""

    config: EvalConfig
    settings: Settings
    pipeline_version: str
    workspace_id: UUID
    manifest: CorpusManifest
    doc_id_by_chunk_id: dict[str, str]
    known_doc_ids: tuple[str, ...]
    vector_store: FakeVectorStore
    lexical_index: BM25LexicalIndex
    reranker: Reranker
    retrieval_service: RetrievalService
    chunk_count: int

    async def aclose(self) -> None:
        """Dispose isolated evaluation resources cleanly."""
        if isinstance(self.reranker, FastEmbedReranker):
            await self.reranker.aclose()
        await self.lexical_index.invalidate(str(self.workspace_id))
        for col_name in await self.vector_store.list_workspace_collections(str(self.workspace_id)):
            await self.vector_store.delete_collection(col_name)


def _dummy_session_factory() -> Any:
    @asynccontextmanager
    async def _ctx() -> AsyncIterator[object]:
        yield object()

    return _ctx


async def prepare_offline_workspace(
    manifest: CorpusManifest,
    config: EvalConfig,
) -> EvalWorkspaceBundle:
    """Extract, chunk, and index the synthetic corpus inside isolated memory-only stores."""
    settings = build_eval_settings(config)
    pipeline_version = build_pipeline_version(settings, prompt_version=PROMPT_VERSION)

    embedder = FakeEmbedder(model=config.embedding_model, dim=config.embedding_dim)
    vector_store = FakeVectorStore()

    all_chunks: list[ChunkDraft] = []
    verified_by_chunk_id: dict[UUID, VerifiedChunkDTO] = {}
    doc_id_by_chunk_id: dict[str, str] = {}

    for entry in manifest.documents:
        doc_path = config.corpus_dir / entry.filename
        raw_bytes = doc_path.read_bytes()
        _sec_count, _page_count, doc_chunks = extract_and_chunk_document(
            doc_id=entry.doc_id,
            kind=entry.kind,
            raw_bytes=raw_bytes,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )
        for chunk in doc_chunks:
            all_chunks.append(chunk)
            doc_id_by_chunk_id[str(chunk.id)] = entry.doc_id
            verified_by_chunk_id[chunk.id] = VerifiedChunkDTO(
                id=chunk.id,
                document_id=chunk.document_id,
                workspace_id=chunk.workspace_id,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                page=chunk.page,
                heading=chunk.heading,
                filename=entry.filename,
                source_url=None,
                token_count=chunk.token_count,
                chunker_version=chunk.chunker_version,
            )

    if all_chunks:
        embeddings = await embedder.embed([c.content for c in all_chunks])
        collection_name = make_collection_name(
            EVAL_WORKSPACE_ID,
            model_id=embedder.model,
            dim=embedder.dim,
        )
        vector_items = [
            VectorItem(
                id=str(chunk.id),
                embedding=vec,
                metadata={
                    "workspace_id": str(EVAL_WORKSPACE_ID),
                    "document_id": str(chunk.document_id),
                },
            )
            for chunk, vec in zip(all_chunks, embeddings, strict=True)
        ]
        await vector_store.upsert(
            str(EVAL_WORKSPACE_ID),
            vector_items,
            collection_name=collection_name,
            expected_dim=embedder.dim,
            embedding_model=embedder.model,
        )

    lexical_repo = EvalLexicalSnapshotReader(
        workspace_id=EVAL_WORKSPACE_ID,
        chunks=all_chunks,
        index_version=1,
    )
    lexical_index = BM25LexicalIndex(
        repository=lexical_repo,
        k1=settings.bm25_k1,
        b=settings.bm25_b,
        max_workspaces=16,
    )
    doc_repo = EvalDocumentRepository(
        workspace_id=EVAL_WORKSPACE_ID,
        embedding_model=embedder.model,
        embedding_version="v1",
        embedding_dim=embedder.dim,
        verified_by_chunk_id=verified_by_chunk_id,
        index_version=1,
    )
    hybrid_retriever = HybridRetriever(
        session_factory=_dummy_session_factory(),
        embedder=embedder,
        vector_store=vector_store,
        lexical_index=lexical_index,
        dense_k=config.dense_k,
        bm25_k=config.bm25_k,
        rrf_k=config.rrf_k,
        fused_k=config.fused_k,
        branch_timeout_seconds=settings.retrieval_branch_timeout_seconds,
        tracer=NOOP_TRACER,
        document_repo_factory=lambda _session: doc_repo,
    )

    reranker: Reranker
    reranker_model_name: str
    if config.reranker_provider == "fastembed":
        fe = FastEmbedReranker(
            model_name=config.reranker_model,
            local_files_only=config.reranker_local_files_only,
            timeout_seconds=settings.reranker_timeout_seconds,
        )
        preload_task = await fe.start_preload()
        await preload_task
        reranker = fe
        reranker_model_name = config.reranker_model
    else:
        reranker = FakeReranker(lexical_overlap=True)
        reranker_model_name = "fake-lexical-overlap"

    retrieval_service = RetrievalService(
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        reranker_model_name=reranker_model_name,
        rerank_in=config.rerank_in,
        context_k=config.context_top_k,
        context_max_chars=config.context_max_chars,
        rerank_min_score=config.rerank_min_score,
        tracer=NOOP_TRACER,
    )
    known_doc_ids = tuple(entry.doc_id for entry in manifest.documents) + tuple(
        entry.filename for entry in manifest.documents
    )
    return EvalWorkspaceBundle(
        config=config,
        settings=settings,
        pipeline_version=pipeline_version,
        workspace_id=EVAL_WORKSPACE_ID,
        manifest=manifest,
        doc_id_by_chunk_id=doc_id_by_chunk_id,
        known_doc_ids=known_doc_ids,
        vector_store=vector_store,
        lexical_index=lexical_index,
        reranker=reranker,
        retrieval_service=retrieval_service,
        chunk_count=len(all_chunks),
    )


def _to_history_dtos(sample: GoldenSample) -> list[ConversationMessageDTO]:
    conv_id = uuid4()
    return [
        ConversationMessageDTO(
            id=uuid4(),
            conversation_id=conv_id,
            seq=idx,
            role=turn.role,
            content=turn.content,
            citations=[],
        )
        for idx, turn in enumerate(sample.conversation_history, start=1)
    ]


def _to_retrieved_items(
    result: RerankedSearchResultDTO,
    *,
    doc_id_by_chunk_id: dict[str, str],
) -> tuple[RetrievedEvidenceItem, ...]:
    passage_by_chunk: dict[str, ContextPassageDTO] = {
        str(p.chunk_id): p for p in result.context_passages
    }
    items: list[RetrievedEvidenceItem] = []
    for hit in result.hits:
        cid_str = str(hit.chunk.id)
        passage = passage_by_chunk.get(cid_str)
        items.append(
            RetrievedEvidenceItem(
                chunk_id=cid_str,
                doc_id=doc_id_by_chunk_id.get(cid_str),
                document_id=str(hit.chunk.document_id),
                filename=hit.chunk.filename,
                page=hit.chunk.page,
                heading=hit.chunk.heading,
                content=hit.chunk.content,
                citation_index=passage.citation_index if passage is not None else None,
                score=hit.rerank_score if hit.rerank_score is not None else hit.rrf_score,
            )
        )
    return tuple(items)


def _to_evaluated_citations(
    citations: Sequence[CitationDTO],
    *,
    doc_id_by_chunk_id: dict[str, str],
) -> tuple[EvaluatedCitation, ...]:
    return tuple(
        EvaluatedCitation(
            citation_index=c.citation_index,
            chunk_id=str(c.chunk_id),
            doc_id=doc_id_by_chunk_id.get(str(c.chunk_id)),
            document_id=str(c.document_id),
            filename=c.filename,
            page=c.page,
            heading=c.heading,
        )
        for c in citations
    )


async def execute_offline_sample(
    sample: GoldenSample,
    *,
    bundle: EvalWorkspaceBundle,
    llm_factory: Any | None = None,
) -> OfflineSampleOutcome:
    """Execute one GoldenSample cleanly through production retrieval, RAG graph, and citations."""
    started = time.perf_counter()
    recorder = _RecordingRetrievalRunner(
        bundle.retrieval_service,
        top_k=bundle.config.retrieval_top_k,
    )
    # Pass usage=(None, None, None) so FakeLLM does not emit heuristic usage as provider tokens
    llm = llm_factory() if llm_factory is not None else FakeLLM(usage=(None, None, None))
    graph = build_rag_graph(
        retrieval_service=recorder,
        llm=llm,
        rewrite_llm=None,
        tracer=NOOP_TRACER,
    )

    state_input = {
        "workspace_id": bundle.workspace_id,
        "user_id": bundle.workspace_id,
        "conversation_id": None,
        "question": sample.question,
        "history": _to_history_dtos(sample),
        "snapshot_max_seq": len(sample.conversation_history),
        "trace_id": None,
        "request_id": f"eval-{sample.sample_id}",
        "pipeline_version": bundle.pipeline_version,
        "llm_provider": "fake",
        "context_k": bundle.config.context_top_k,
        "max_tokens": bundle.settings.llm_max_tokens,
        "strict_citations": bundle.config.strict_citations,
        "model": "fake",
        "timeout_seconds": bundle.settings.llm_timeout_seconds,
        "rewrite_enabled": False,
    }

    try:
        out_state = await graph.ainvoke(state_input)
        total_ms = round((time.perf_counter() - started) * 1000.0, 2)
    except Exception as exc:
        total_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return OfflineSampleOutcome(
            sample=sample,
            status="failed",
            evaluated_input=None,
            total_ms=total_ms,
            error_type=type(exc).__name__,
            error_message=str(exc)[:200] or type(exc).__name__,
        )

    reranked = recorder.last_result
    retrieved_items = (
        _to_retrieved_items(reranked, doc_id_by_chunk_id=bundle.doc_id_by_chunk_id)
        if reranked is not None
        else ()
    )
    raw_citations: Sequence[CitationDTO] = out_state.get("citations", ())
    eval_citations = _to_evaluated_citations(
        raw_citations,
        doc_id_by_chunk_id=bundle.doc_id_by_chunk_id,
    )
    passages: Sequence[ContextPassageDTO] = out_state.get("context_passages", ())
    warnings = tuple(str(w) for w in out_state.get("warnings", ()))

    prompt_tokens = out_state.get("prompt_tokens")
    completion_tokens = out_state.get("completion_tokens")
    cost_usd = estimate_turn_llm_cost_usd(
        bundle.settings,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )

    evaluated_input = EvaluatedSampleInput(
        sample=sample,
        retrieved_items=retrieved_items,
        raw_answer=str(out_state.get("raw_answer", "")),
        final_answer=str(out_state.get("answer", "")),
        citations=eval_citations,
        insufficient_evidence=bool(out_state.get("insufficient_evidence", False)),
        validation_warnings=warnings,
        known_doc_ids=bundle.known_doc_ids,
    )

    retrieved_chunk_ids = tuple(item.chunk_id or "" for item in retrieved_items)
    retrieved_doc_ids = tuple(item.doc_id or item.filename or "" for item in retrieved_items)
    ranks = tuple(range(1, len(retrieved_items) + 1))

    return OfflineSampleOutcome(
        sample=sample,
        status="completed",
        evaluated_input=evaluated_input,
        retrieved_chunk_ids=retrieved_chunk_ids,
        retrieved_doc_ids=retrieved_doc_ids,
        retrieval_ranks=ranks,
        context_passages_text=tuple(p.content for p in passages),
        warnings=warnings,
        retrieval_ms=float(out_state.get("retrieval_ms", 0.0)),
        rerank_ms=float(out_state.get("rerank_ms", 0.0)),
        generation_ms=(float(out_state["llm_ms"]) if "llm_ms" in out_state else None),
        total_ms=total_ms,
        input_tokens=prompt_tokens,
        output_tokens=completion_tokens,
        simulated_fallback_tokens=out_state.get("fallback_tokens"),
        estimated_cost_usd=cost_usd,
    )
