"""Unit tests for Slice 8.2.2 RAG pipeline and retrieval span instrumentation."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

import pytest
from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from documind.core.settings import Settings
from documind.domain.fakes import (
    FakeEmbedder,
    FakeLexicalIndex,
    FakeLLM,
    FakeReranker,
    FakeVectorStore,
)
from documind.domain.models import ConversationMessageDTO, VerifiedChunkDTO
from documind.domain.ports import VectorItem
from documind.observability import LangfuseTracer
from documind.rag.graph import build_rag_graph, build_rag_pre_gen_graph
from documind.rag.prompts import NO_EVIDENCE_TEXT
from documind.rag.state import RagState
from documind.retrieval.hybrid import HybridRetriever
from documind.retrieval.vector_store import make_collection_name
from documind.services.retrieval_service import RetrievalService
from documind.storage.repositories import DocumentRepository

WS_A = UUID("11111111-1111-1111-1111-111111111111")
USER_1 = UUID("33333333-3333-3333-3333-333333333333")
DOC_A = UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
CHUNK_1 = UUID("00000000-0000-0000-0000-000000000001")


def _dummy_session_factory() -> Any:
    @asynccontextmanager
    async def _factory() -> AsyncIterator[object]:
        yield object()

    return _factory


def _make_langfuse_tracer(
    exporter: InMemorySpanExporter,
) -> LangfuseTracer:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql+asyncpg://u:p@localhost:5433/db",
        jwt_secret="a9B2#xK8!mP4$qL7@zW1^nR5&vT3*cY6",
        embedding_provider="fake",
        llm_provider="fake",
        reranker_provider="fake",
        langfuse_enabled=True,
        langfuse_public_key="pk-lf-unit-rag",
        langfuse_secret_key="sk-lf-unit-rag",
    )
    return LangfuseTracer.from_settings(
        settings,
        span_exporter=exporter,
        tracer_provider=TracerProvider(),
    )


async def test_full_rag_pipeline_emits_correlated_sanitized_spans_across_all_stages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    global_before = otel_trace.get_tracer_provider()
    exporter = InMemorySpanExporter()
    tracer = _make_langfuse_tracer(exporter)

    canary_question = "What about it CANARY_Q_991?"
    canary_rewritten = "CANARY_REWRITTEN_ENTERPRISE_SLA_992"
    canary_history = "CANARY_HISTORY_TURN_993 Enterprise SLA rules"
    canary_chunk = "CANARY_CHUNK_SECRET_BODY_994 Enterprise SLA is 15 minutes."
    canary_filename = "CANARY_FILENAME_995.docx"
    canary_answer = "CANARY_ANSWER_TEXT_996 Enterprise SLA responds in 15 minutes [1]."

    embedder = FakeEmbedder(dim=8)
    vector_store = FakeVectorStore()
    lexical = FakeLexicalIndex()
    q_vec = (await embedder.embed([canary_rewritten]))[0]
    col_a = make_collection_name(WS_A, model_id=embedder.model, dim=embedder.dim)
    await vector_store.upsert(
        str(WS_A),
        [VectorItem(id=str(CHUNK_1), embedding=q_vec, metadata={"document_id": str(DOC_A)})],
        collection_name=col_a,
    )
    lexical.seed(str(WS_A), {str(CHUNK_1): canary_chunk})

    verified_row = VerifiedChunkDTO(
        id=CHUNK_1,
        document_id=DOC_A,
        workspace_id=WS_A,
        chunk_index=0,
        content=canary_chunk,
        page=2,
        heading="CANARY_HEADING_997",
        filename=canary_filename,
        source_url="https://docs.example.com/canary-secret-url",
        token_count=12,
        chunker_version="rc-512-64-v1",
    )

    async def _fake_active_emb(
        self: DocumentRepository, workspace_id: UUID
    ) -> tuple[str, str, int]:
        return (embedder.model, "v1", embedder.dim)

    async def _fake_verify(
        self: DocumentRepository, workspace_id: UUID, chunk_ids: list[UUID]
    ) -> list[VerifiedChunkDTO]:
        return [verified_row for cid in chunk_ids if cid == CHUNK_1]

    async def _fake_index_version(self: DocumentRepository, workspace_id: UUID) -> int:
        return 7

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
    retrieval_svc = RetrievalService(
        hybrid_retriever=hybrid,
        reranker=FakeReranker(scores={str(CHUNK_1): 2.5}),
        reranker_model_name="fake",
        rerank_min_score=0.1,
        tracer=tracer,
    )
    rewrite_llm = FakeLLM(canary_rewritten, usage=(22, 6, 28))
    answer_llm = FakeLLM(canary_answer, usage=(85, 19, 104))
    graph = build_rag_graph(
        retrieval_service=retrieval_svc,
        llm=answer_llm,
        rewrite_llm=rewrite_llm,
        before_rewrite=lambda _k, _m, _r: _async_val(3.0),
        tracer=tracer,
    )

    doc_trace_id = "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee"
    state: RagState = {
        "workspace_id": WS_A,
        "user_id": USER_1,
        "conversation_id": uuid4(),
        "question": canary_question,
        "history": [
            ConversationMessageDTO(
                id=uuid4(),
                conversation_id=uuid4(),
                seq=1,
                role="user",
                content=canary_history,
                citations=[],
                created_at=datetime.now(UTC),
            )
        ],
        "snapshot_max_seq": 2,
        "trace_id": doc_trace_id,
        "request_id": "req-rag-822",
        "pipeline_version": "chunk=rc-512-64-v1|llm=groq:openai/gpt-oss-120b",
        "llm_provider": "groq",
        "model": "openai/gpt-oss-120b",
        "rewrite_model": "openai/gpt-oss-20b",
        "rewrite_key": "rw:test-822",
        "strict_citations": True,
    }
    out = await graph.ainvoke(state)
    await tracer.aclose()

    assert otel_trace.get_tracer_provider() is global_before
    assert out["answer"] == canary_answer
    assert out["insufficient_evidence"] is False
    assert len(out["citations"]) == 1

    spans = exporter.get_finished_spans()
    w3c_expected = UUID(doc_trace_id).hex
    assert all(format(s.context.trace_id, "032x") == w3c_expected for s in spans)

    by_name = {s.name: s for s in spans}
    expected_names = {
        "rag.workflow",
        "rag.rewrite",
        "rag.hybrid_retrieval",
        "retrieval.dense",
        "retrieval.bm25",
        "retrieval.rrf_verify",
        "retrieval.rerank",
        "rag.context_build",
        "rag.generation",
        "rag.citations",
    }
    assert expected_names.issubset(by_name.keys())

    # Verify parent-child correlation cleanly
    root_span = by_name["rag.workflow"]
    hybrid_span = by_name["rag.hybrid_retrieval"]
    for sub_name in ("retrieval.dense", "retrieval.bm25", "retrieval.rrf_verify"):
        parent = by_name[sub_name].parent
        assert parent is not None and parent.span_id == hybrid_span.context.span_id

    for top_child in (
        "rag.rewrite",
        "rag.hybrid_retrieval",
        "retrieval.rerank",
        "rag.context_build",
        "rag.generation",
        "rag.citations",
    ):
        parent = by_name[top_child].parent
        assert parent is not None and parent.span_id == root_span.context.span_id

    # Verify key sanitized metadata & zero raw content/secret leakage across ALL spans
    assert root_span.attributes is not None
    assert doc_trace_id in str(
        root_span.attributes.get("langfuse.observation.metadata.documind_trace_id")
    )
    gen_attrs = dict(by_name["rag.generation"].attributes or {})
    assert gen_attrs.get("langfuse.observation.model.name") == "openai/gpt-oss-120b"
    assert "104" in str(gen_attrs.get("langfuse.observation.usage_details"))

    cit_attrs = dict(by_name["rag.citations"].attributes or {})
    assert json.loads(str(cit_attrs.get("langfuse.observation.metadata.citation_count"))) == 1
    assert (
        json.loads(str(cit_attrs.get("langfuse.observation.metadata.insufficient_evidence")))
        is False
    )

    for sp in spans:
        attrs = dict(sp.attributes or {})
        assert "langfuse.observation.input" not in attrs
        assert "langfuse.observation.output" not in attrs
        dumped = str(attrs)
        for canary in (
            canary_question,
            canary_rewritten,
            canary_history,
            canary_chunk,
            canary_filename,
            canary_answer,
            "CANARY_",
            "canary-secret-url",
            "pk-lf-unit-rag",
            "sk-lf-unit-rag",
        ):
            assert canary not in dumped


async def test_pre_gen_graph_respects_active_outer_trace_and_no_evidence_span() -> None:
    exporter = InMemorySpanExporter()
    tracer = _make_langfuse_tracer(exporter)

    class _EmptyRetrieval:
        async def retrieve_and_rerank(self, **_kwargs: Any) -> Any:
            from documind.domain.models import RerankedSearchResultDTO

            return RerankedSearchResultDTO(
                hits=[],
                context_passages=[],
                degraded_branches=[],
                dense_candidates=0,
                bm25_candidates=0,
                fused_candidates=0,
                rerank_candidates=0,
                reranked=False,
                reranker_model="fake",
                reranker_state="ready",
                has_relevant_evidence=False,
                latency_ms=1.0,
                rerank_latency_ms=0.0,
            )

    doc_trace_id = "22222222-3333-4444-8555-666666666666"
    pre_gen = build_rag_pre_gen_graph(
        retrieval_service=_EmptyRetrieval(),
        rewrite_llm=FakeLLM("rewritten missing query", usage=(15, 4, 19)),
        before_rewrite=lambda _k, _m, _r: _async_val(2.0),
        tracer=tracer,
    )
    history = [
        ConversationMessageDTO(
            id=uuid4(),
            conversation_id=uuid4(),
            seq=1,
            role="user",
            content="Previous turn",
            citations=[],
            created_at=datetime.now(UTC),
        )
    ]

    with tracer.start_trace(
        name="outer.chat.stream",
        trace_id=doc_trace_id,
        metadata={"request_id": "req-outer-1"},
    ):
        await pre_gen.ainvoke(
            {
                "workspace_id": WS_A,
                "user_id": USER_1,
                "question": "And that?",
                "history": history,
                "trace_id": doc_trace_id,
                "rewrite_key": "rw:outer",
            }
        )

    # Also test full graph no_evidence branch creating rag.no_evidence span
    full_graph = build_rag_graph(
        retrieval_service=_EmptyRetrieval(),
        llm=FakeLLM("never called"),
        tracer=tracer,
    )
    no_ev_trace = "77777777-8888-4999-8aaa-bbbbbbbbbbbb"
    out = await full_graph.ainvoke(
        {
            "workspace_id": WS_A,
            "user_id": USER_1,
            "question": "Unknown topic?",
            "history": [],
            "trace_id": no_ev_trace,
        }
    )
    await tracer.aclose()

    assert out["answer"] == NO_EVIDENCE_TEXT
    spans = exporter.get_finished_spans()
    outer_spans = [s for s in spans if format(s.context.trace_id, "032x") == UUID(doc_trace_id).hex]
    names_outer = [s.name for s in outer_spans]
    assert "outer.chat.stream" in names_outer
    assert "rag.rewrite" in names_outer
    assert "rag.pre_gen" not in names_outer  # no duplicate root trace opened!

    no_ev_spans = [s for s in spans if format(s.context.trace_id, "032x") == UUID(no_ev_trace).hex]
    assert {s.name for s in no_ev_spans} >= {"rag.workflow", "rag.no_evidence"}


async def test_rag_pipeline_succeeds_even_when_langfuse_client_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FailingClient:
        @contextmanager
        def start_as_current_observation(self, **_kwargs: Any) -> Iterator[Any]:
            raise RuntimeError("Telemetry exporter offline")

        def flush(self) -> None:
            raise RuntimeError("Flush offline")

        def shutdown(self) -> None:
            raise RuntimeError("Shutdown offline")

    broken_tracer = LangfuseTracer(client=_FailingClient(), flush_timeout_seconds=0.1)

    embedder = FakeEmbedder(dim=8)
    vector_store = FakeVectorStore()
    lexical = FakeLexicalIndex()
    q_vec = (await embedder.embed(["resilient retrieval doc"]))[0]
    col_a = make_collection_name(WS_A, model_id=embedder.model, dim=embedder.dim)
    await vector_store.upsert(
        str(WS_A),
        [VectorItem(id=str(CHUNK_1), embedding=q_vec, metadata={"document_id": str(DOC_A)})],
        collection_name=col_a,
    )
    lexical.seed(str(WS_A), {str(CHUNK_1): "Resilient retrieval doc content."})

    row = VerifiedChunkDTO(
        id=CHUNK_1,
        document_id=DOC_A,
        workspace_id=WS_A,
        chunk_index=0,
        content="Resilient retrieval doc content.",
        page=1,
        heading=None,
        filename="resilient.pdf",
        source_url=None,
        token_count=6,
        chunker_version="rc-512-64-v1",
    )

    async def _fake_active_emb(
        self: DocumentRepository, workspace_id: UUID
    ) -> tuple[str, str, int]:
        return (embedder.model, "v1", embedder.dim)

    async def _fake_verify(
        self: DocumentRepository, workspace_id: UUID, chunk_ids: list[UUID]
    ) -> list[VerifiedChunkDTO]:
        return [row for cid in chunk_ids if cid == CHUNK_1]

    monkeypatch.setattr(DocumentRepository, "get_workspace_active_embedding", _fake_active_emb)
    monkeypatch.setattr(DocumentRepository, "verify_active_chunks_with_source", _fake_verify)

    hybrid = HybridRetriever(
        session_factory=_dummy_session_factory(),
        embedder=embedder,
        vector_store=vector_store,
        lexical_index=lexical,
        tracer=broken_tracer,
    )
    svc = RetrievalService(
        hybrid_retriever=hybrid,
        reranker=FakeReranker(scores={str(CHUNK_1): 1.5}),
        reranker_model_name="fake",
        tracer=broken_tracer,
    )
    graph = build_rag_graph(
        retrieval_service=svc,
        llm=FakeLLM("Resilient retrieval confirmed [1]."),
        tracer=broken_tracer,
    )
    out = await graph.ainvoke(
        {
            "workspace_id": WS_A,
            "user_id": USER_1,
            "question": "resilient retrieval doc",
            "history": [],
            "trace_id": str(uuid4()),
        }
    )
    await broken_tracer.aclose()
    assert out["insufficient_evidence"] is False
    assert out["answer"] == "Resilient retrieval confirmed [1]."
    assert [c.chunk_id for c in out["citations"]] == [CHUNK_1]


async def _async_val(val: float) -> float:
    return val
