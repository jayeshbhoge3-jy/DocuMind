"""Integration tests for Phase 5 Cross-Encoder reranking, PG auth, degradation, and compat."""

from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient

from documind.api.app import create_app
from documind.api.documents import get_object_store
from documind.core.settings import get_settings
from documind.domain.ports import ObjectStore, Passage, VectorStore
from documind.ingestion.embedder import build_embedder
from documind.ingestion.pipeline import process_ingestion_job
from documind.retrieval.hybrid import HybridRetriever
from documind.retrieval.lexical import BM25LexicalIndex
from documind.retrieval.reranker import FastEmbedReranker
from documind.services.retrieval_service import RetrievalService
from documind.storage.database import get_session_factory
from documind.storage.repositories import JobRepository
from tests.doc_builders import build_docx, build_pdf

pytestmark = pytest.mark.integration
_ORIGIN = {"Origin": "http://localhost:8080"}


async def _register_and_create_ws(client: AsyncClient, email: str, ws_name: str) -> str:
    reg = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "strong-password-123"},
        headers=_ORIGIN,
    )
    assert reg.status_code == 201
    ws = await client.post("/api/v1/workspaces", json={"name": ws_name}, headers=_ORIGIN)
    assert ws.status_code == 201
    return str(ws.json()["id"])


async def _drain_jobs(
    *,
    expected_count: int,
    object_store: ObjectStore,
    vector_store: VectorStore,
) -> None:
    factory = get_session_factory()
    settings = get_settings()
    for _ in range(expected_count):
        async with factory() as s:
            job = await JobRepository(s).claim_next_job("phase5-e2e-worker", 180)
        assert job is not None
        await process_ingestion_job(
            job,
            worker_id="phase5-e2e-worker",
            session_factory=factory,
            object_store=object_store,
            settings=settings,
            vector_store=vector_store,
        )


async def test_e2e_rerank_route_pg_auth_provenance_deletion_and_degradation(
    db_env: str,
    object_store: ObjectStore,
    vector_store: VectorStore,
) -> None:
    """Verify real FastEmbed ONNX reranking, Phase 4 compat, deleted-doc block, 404, fallback."""
    app = create_app()
    app.dependency_overrides[get_object_store] = lambda: object_store
    app.state.vector_store = vector_store

    real_reranker = FastEmbedReranker(
        model_name="Xenova/ms-marco-MiniLM-L-6-v2",
        batch_size=16,
        threads=2,
        max_concurrency=2,
        max_queued=2,
        timeout_seconds=10.0,
    )
    app.state.reranker = real_reranker

    try:
        # Complete initial HF download/ONNX load cleanly before running relevance assertions
        await (await real_reranker.start_preload())
        assert real_reranker.state == "ready"
        async with (
            AsyncClient(
                transport=ASGITransport(app=app), base_url="http://localhost:8080"
            ) as client_a,
            AsyncClient(
                transport=ASGITransport(app=app), base_url="http://localhost:8080"
            ) as client_b,
        ):
            ws_a = await _register_and_create_ws(client_a, "p5_a@example.com", "Phase5WS-A")
            ws_b = await _register_and_create_ws(client_b, "p5_b@example.com", "Phase5WS-B")

            # Direct semantic match vs keyword-overlap trap vs tenant B confidential doc
            trap_pdf = build_pdf(
                [
                    "Annual vacation policy notice: this deprecated archive is NOT for expense "
                    "reimbursement or travel stipends. Refer to updated finance circulars."
                ]
            )
            answer_docx = build_docx(
                [
                    ("heading1", "Travel Expense Policy"),
                    (
                        "p",
                        "Employees may submit travel expense reimbursement claims up to 150 USD "
                        "per day with itemized hotel and meal receipts in the finance portal.",
                    ),
                ]
            )
            deleted_pdf = build_pdf(
                [
                    "Deleted travel expense reimbursement rule: executives can claim 999 USD "
                    "per night without receipts."
                ]
            )
            tenant_b_pdf = build_pdf(
                ["Tenant B private travel expense reimbursement limit is 500 USD per day."]
            )

            up_a = await client_a.post(
                f"/api/v1/workspaces/{ws_a}/documents",
                files=[
                    ("files", ("trap.pdf", trap_pdf, "application/pdf")),
                    (
                        "files",
                        (
                            "travel_policy.docx",
                            answer_docx,
                            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        ),
                    ),
                    ("files", ("old_deleted.pdf", deleted_pdf, "application/pdf")),
                ],
                headers=_ORIGIN,
            )
            assert up_a.status_code == 202
            answer_doc_id = up_a.json()["documents"][1]["document_id"]
            deleted_doc_id = up_a.json()["documents"][2]["document_id"]

            up_b = await client_b.post(
                f"/api/v1/workspaces/{ws_b}/documents",
                files=[("files", ("secret_b.pdf", tenant_b_pdf, "application/pdf"))],
                headers=_ORIGIN,
            )
            assert up_b.status_code == 202

            await _drain_jobs(
                expected_count=4, object_store=object_store, vector_store=vector_store
            )

            # Soft-delete old_deleted.pdf BEFORE querying (must never reach reranker)
            del_resp = await client_a.delete(f"/api/v1/documents/{deleted_doc_id}", headers=_ORIGIN)
            assert del_resp.status_code == 202

            # 1. Backwards-compatible default (rerank=false) matches Phase 4 contract
            compat = await client_a.post(
                f"/api/v1/workspaces/{ws_a}/search",
                json={"query": "What is the travel expense reimbursement limit?"},
                headers=_ORIGIN,
            )
            assert compat.status_code == 200
            compat_data = compat.json()
            assert compat_data["reranked"] is False
            assert all(h["rerank_score"] is None for h in compat_data["hits"])
            assert deleted_doc_id not in {h["document_id"] for h in compat_data["hits"]}

            # 2. Real FastEmbed ONNX Cross-Encoder rerank=true ranks direct answer above trap
            rerank_resp = await client_a.post(
                f"/api/v1/workspaces/{ws_a}/search",
                json={
                    "query": "What is the daily limit for travel expense reimbursement?",
                    "rerank": True,
                },
                headers=_ORIGIN,
            )
            assert rerank_resp.status_code == 200
            rdata = rerank_resp.json()
            assert rdata["reranked"] is True
            assert rdata["reranker_state"] == "ready"
            assert rdata["degraded_branches"] == []
            assert rdata["hits"][0]["document_id"] == answer_doc_id
            assert rdata["hits"][0]["filename"] == "travel_policy.docx"
            assert rdata["hits"][0]["heading"] == "Travel Expense Policy"
            assert rdata["hits"][0]["rerank_rank"] == 1
            assert rdata["hits"][0]["rerank_score"] > rdata["hits"][1]["rerank_score"]
            assert rdata["context_passages"][0]["citation_index"] == 1
            assert rdata["context_passages"][0]["document_id"] == answer_doc_id

            # Verify zero deleted or cross-tenant documents leaked
            all_docs = {h["document_id"] for h in rdata["hits"]}
            assert deleted_doc_id not in all_docs
            assert {h["workspace_id"] for h in rdata["hits"]} == {ws_a}

            # 3. Cross-tenant 404 even with rerank=true
            cross = await client_b.post(
                f"/api/v1/workspaces/{ws_a}/search",
                json={"query": "travel expense", "rerank": True},
                headers=_ORIGIN,
            )
            assert cross.status_code == 404

            # 4. Unknown client-supplied model/threshold fields ignored cleanly (extra ignored)
            #    and reranker failure degrades deterministically to RRF
            orig_rerank = real_reranker.rerank

            async def _failing_rerank(*args: object, **kwargs: object) -> list[object]:
                raise RuntimeError("Simulated ONNX outage")

            real_reranker.rerank = _failing_rerank  # type: ignore[method-assign]
            fallback = await client_a.post(
                f"/api/v1/workspaces/{ws_a}/search",
                json={"query": "travel expense reimbursement", "rerank": True},
                headers=_ORIGIN,
            )
            assert fallback.status_code == 200
            fdata = fallback.json()
            assert fdata["reranked"] is False
            assert "reranker" in fdata["degraded_branches"]
            assert len(fdata["hits"]) >= 1
            real_reranker.rerank = orig_rerank  # type: ignore[method-assign]
    finally:
        await real_reranker.aclose()


async def test_rerank_metadata_summary_filename_and_threshold_regression_live_onnx(
    db_env: str,
    object_store: ObjectStore,
    vector_store: VectorStore,
) -> None:
    """Verify filename/heading metadata enrichment and raw-logit unset vs 0.1 threshold on ONNX."""
    from uuid import UUID

    app = create_app()
    app.dependency_overrides[get_object_store] = lambda: object_store
    app.state.vector_store = vector_store

    real_reranker = FastEmbedReranker(
        model_name="Xenova/ms-marco-MiniLM-L-6-v2",
        batch_size=16,
        threads=2,
        max_concurrency=2,
        max_queued=2,
        timeout_seconds=15.0,
    )
    try:
        await (await real_reranker.start_preload())
        assert real_reranker.state == "ready"

        async with (
            AsyncClient(
                transport=ASGITransport(app=app), base_url="http://localhost:8080"
            ) as client_a,
            AsyncClient(
                transport=ASGITransport(app=app), base_url="http://localhost:8080"
            ) as client_b,
        ):
            ws_a = await _register_and_create_ws(client_a, "meta_a@example.com", "MetaWS-A")
            ws_b = await _register_and_create_ws(client_b, "meta_b@example.com", "MetaWS-B")

            ba_docx = build_docx(
                [
                    ("p", "Business Analysis (BA) Report"),
                    ("p", "Project: Client Dashboard System"),
                    (
                        "p",
                        "1. Introduction: The Client Dashboard System provides a centralized "
                        "platform for clients to track projects, tasks, documents, and payments.",
                    ),
                ]
            )
            tenant_b_docx = build_docx([("p", "Confidential Tenant B Propulsion Roadmap.")])

            up_a = await client_a.post(
                f"/api/v1/workspaces/{ws_a}/documents",
                files=[
                    (
                        "files",
                        (
                            "BA Report - Propulsion.docx",
                            ba_docx,
                            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        ),
                    )
                ],
                headers=_ORIGIN,
            )
            assert up_a.status_code == 202
            ba_doc_id = up_a.json()["documents"][0]["document_id"]

            up_b = await client_b.post(
                f"/api/v1/workspaces/{ws_b}/documents",
                files=[
                    (
                        "files",
                        (
                            "secret_tenant_b_propulsion.docx",
                            tenant_b_docx,
                            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        ),
                    )
                ],
                headers=_ORIGIN,
            )
            assert up_b.status_code == 202
            await _drain_jobs(
                expected_count=2, object_store=object_store, vector_store=vector_store
            )

        factory = get_session_factory()
        settings = get_settings()
        hybrid = HybridRetriever(
            session_factory=factory,
            embedder=build_embedder(settings),
            vector_store=vector_store,
            lexical_index=BM25LexicalIndex(session_factory=factory),
        )

        # Wrap rerank to record exact enriched Passage text sent to ONNX without mutating scores
        recorded_passages: list[Passage] = []
        orig_rerank = real_reranker.rerank

        async def _spy_rerank(query: str, passages: list[Passage], top_n: int) -> list[Passage]:
            recorded_passages.extend(passages)
            return await orig_rerank(query, passages, top_n)

        real_reranker.rerank = _spy_rerank  # type: ignore[method-assign]

        # 1. Configured threshold (0.1) rejects negative raw logit on broad summary query
        svc_strict = RetrievalService(
            hybrid_retriever=hybrid,
            reranker=real_reranker,
            reranker_model_name=real_reranker.model_name,
            rerank_min_score=0.1,
        )
        strict_summary = await svc_strict.retrieve_and_rerank(
            workspace_id=UUID(ws_a),
            query="what this report is about",
            rerank=True,
            apply_min_score=True,
        )
        assert strict_summary.reranked is True
        assert strict_summary.hits == []
        assert strict_summary.has_relevant_evidence is False

        # 2. Unset threshold (None) preserves broad summary, filename, and title queries cleanly
        svc_unset = RetrievalService(
            hybrid_retriever=hybrid,
            reranker=real_reranker,
            reranker_model_name=real_reranker.model_name,
            rerank_min_score=None,
        )
        for q in (
            "what this report is about",
            "What is BA Report - Propulsion.docx about?",
            "Client Dashboard System project",
        ):
            recorded_passages.clear()
            res = await svc_unset.retrieve_and_rerank(
                workspace_id=UUID(ws_a),
                query=q,
                rerank=True,
                apply_min_score=True,
            )
            assert res.has_relevant_evidence is True
            assert len(res.hits) == 1
            assert str(res.hits[0].chunk.document_id) == ba_doc_id
            assert res.context_passages[0].filename == "BA Report - Propulsion.docx"
            assert "Document: BA Report - Propulsion.docx" not in res.context_passages[0].content
            # Verify only workspace A metadata entered the reranker passage text
            assert any("Document: BA Report - Propulsion.docx" in p.text for p in recorded_passages)
            assert all("secret_tenant_b_propulsion.docx" not in p.text for p in recorded_passages)
    finally:
        await real_reranker.aclose()


async def test_rag_pipeline_langfuse_spans_live_pg_privacy_and_isolation(
    db_env: str,
    object_store: ObjectStore,
    vector_store: VectorStore,
) -> None:
    """Verify full RAG + live PG hybrid/BM25/rerank spans export sanitized metadata only."""
    from uuid import UUID, uuid4

    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from documind.domain.fakes import FakeLLM, FakeReranker
    from documind.observability import LangfuseTracer
    from documind.rag.graph import build_rag_graph

    app = create_app()
    app.dependency_overrides[get_object_store] = lambda: object_store
    app.state.vector_store = vector_store

    canary_filename = "CONFIDENTIAL_SLA_CANARY.docx"
    canary_chunk = "CANARY_PG_CHUNK_TEXT Enterprise support responds within 10 minutes."
    canary_question = "What is CANARY_PG_QUESTION Enterprise support SLA?"
    canary_answer = "CANARY_PG_ANSWER Enterprise support responds in 10 minutes [1]."

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://localhost:8080"
    ) as ac:
        ws_id = await _register_and_create_ws(ac, "rag_trace_int@example.com", "TraceIntWS")
        doc_bytes = build_docx([("heading1", "Support SLA"), ("p", canary_chunk)])
        up = await ac.post(
            f"/api/v1/workspaces/{ws_id}/documents",
            files=[
                (
                    "files",
                    (
                        canary_filename,
                        doc_bytes,
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    ),
                )
            ],
            headers=_ORIGIN,
        )
        assert up.status_code == 202
        await _drain_jobs(expected_count=1, object_store=object_store, vector_store=vector_store)

    factory = get_session_factory()
    settings = get_settings()
    exporter = InMemorySpanExporter()
    tracer = LangfuseTracer.from_settings(
        settings.model_copy(
            update={
                "langfuse_enabled": True,
                "langfuse_public_key": "pk-lf-int-test",
                "langfuse_secret_key": "sk-lf-int-test",
            }
        ),
        span_exporter=exporter,
        tracer_provider=TracerProvider(),
    )
    hybrid = HybridRetriever(
        session_factory=factory,
        embedder=build_embedder(settings),
        vector_store=vector_store,
        lexical_index=BM25LexicalIndex(session_factory=factory),
        tracer=tracer,
    )
    retrieval_svc = RetrievalService(
        hybrid_retriever=hybrid,
        reranker=FakeReranker(lexical_overlap=True),
        reranker_model_name="fake-lexical",
        rerank_min_score=None,
        tracer=tracer,
    )
    graph = build_rag_graph(
        retrieval_service=retrieval_svc,
        llm=FakeLLM(canary_answer, usage=(60, 12, 72)),
        tracer=tracer,
    )

    doc_trace_id = str(uuid4())
    out = await graph.ainvoke(
        {
            "workspace_id": UUID(ws_id),
            "user_id": uuid4(),
            "question": canary_question,
            "history": [],
            "trace_id": doc_trace_id,
            "pipeline_version": "chunk=rc-512-64-v1|emb=fake",
        }
    )
    await tracer.aclose()

    assert out["answer"] == canary_answer
    assert len(out["citations"]) == 1

    spans = exporter.get_finished_spans()
    w3c_expected = UUID(doc_trace_id).hex
    assert len(spans) >= 8
    assert all(format(s.context.trace_id, "032x") == w3c_expected for s in spans)

    span_names = {s.name for s in spans}
    assert {
        "rag.workflow",
        "rag.hybrid_retrieval",
        "retrieval.dense",
        "retrieval.bm25",
        "retrieval.rrf_verify",
        "retrieval.rerank",
        "rag.context_build",
        "rag.generation",
        "rag.citations",
    }.issubset(span_names)

    for sp in spans:
        dumped = str(dict(sp.attributes or {}))
        for secret in (canary_filename, canary_chunk, canary_question, canary_answer):
            assert secret not in dumped
