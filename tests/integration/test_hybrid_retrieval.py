"""End-to-end integration tests for Phase 4 BM25 & Hybrid Retrieval."""

from __future__ import annotations

import asyncio
from uuid import UUID

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text

from documind.api.app import create_app
from documind.api.documents import get_object_store
from documind.core.errors import TransientIngestionError
from documind.core.settings import get_settings
from documind.domain.ports import ObjectStore, VectorStore
from documind.ingestion.pipeline import process_ingestion_job
from documind.retrieval.lexical import BM25LexicalIndex
from documind.storage.database import get_session_factory
from documind.storage.repositories import DocumentRepository, JobRepository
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
            job = await JobRepository(s).claim_next_job("phase4-e2e-worker", 180)
        assert job is not None
        await process_ingestion_job(
            job,
            worker_id="phase4-e2e-worker",
            session_factory=factory,
            object_store=object_store,
            settings=settings,
            vector_store=vector_store,
        )


async def test_e2e_hybrid_search_restart_deletion_concurrency_and_tenant_isolation(
    db_env: str,
    object_store: ObjectStore,
    vector_store: VectorStore,
) -> None:
    """Verify exact keyword + dense + dual RRF fusion, restart rebuild, delete, race, 404, 503."""
    app = create_app()
    app.dependency_overrides[get_object_store] = lambda: object_store
    app.state.vector_store = vector_store
    factory = get_session_factory()
    settings = get_settings()

    async with (
        AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost:8080") as client_a,
        AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost:8080") as client_b,
    ):
        ws_a = await _register_and_create_ws(client_a, "hybrid_a@example.com", "HybridWS-A")
        ws_b = await _register_and_create_ws(client_b, "hybrid_b@example.com", "HybridWS-B")

        # Empty workspace search returns 200 with 0 hits (never 503)
        empty_search = await client_a.post(
            f"/api/v1/workspaces/{ws_a}/search",
            json={"query": "vacation policy"},
            headers=_ORIGIN,
        )
        assert empty_search.status_code == 200
        assert empty_search.json()["hits"] == []
        assert empty_search.json()["degraded_branches"] == []

        # Upload PDF (2 pages) + DOCX (table & headings) in WS-A
        pdf_bytes = build_pdf(
            [
                "Incident runbook code ERR-9042-QUOTA triggers exponential retry backoff "
                "for storage uploads across worker nodes.",
                "Employees may carry forward up to five unused leave days into Q1 "
                "after manager sign-off in the portal.",
            ]
        )
        docx_bytes = build_docx(
            [
                ("heading1", "Quota Escalation Policy"),
                (
                    "p",
                    "When ERR-9042-QUOTA repeats twice, page on-call SRE for workspace audit.",
                ),
                ("table", [["Tier", "Limit"], ["Standard", "100 GB"]]),
            ]
        )
        other_pdf = build_pdf(["Tenant B confidential code ERR-9042-QUOTA must never leak."])

        up_a = await client_a.post(
            f"/api/v1/workspaces/{ws_a}/documents",
            files=[
                ("files", ("runbook.pdf", pdf_bytes, "application/pdf")),
                (
                    "files",
                    (
                        "escalation.docx",
                        docx_bytes,
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    ),
                ),
            ],
            headers=_ORIGIN,
        )
        assert up_a.status_code == 202
        pdf_doc_id = up_a.json()["documents"][0]["document_id"]
        docx_doc_id = up_a.json()["documents"][1]["document_id"]

        up_b = await client_b.post(
            f"/api/v1/workspaces/{ws_b}/documents",
            files=[("files", ("secret_b.pdf", other_pdf, "application/pdf"))],
            headers=_ORIGIN,
        )
        assert up_b.status_code == 202

        await _drain_jobs(expected_count=3, object_store=object_store, vector_store=vector_store)

        # 1. Exact technical code search surfaces runbook & escalation DOCX with provenance
        exact_resp = await client_a.post(
            f"/api/v1/workspaces/{ws_a}/search",
            json={"query": "ERR-9042-QUOTA"},
            headers=_ORIGIN,
        )
        assert exact_resp.status_code == 200
        exact_data = exact_resp.json()
        assert exact_data["degraded_branches"] == []
        assert len(exact_data["hits"]) >= 2
        returned_ws = {h["workspace_id"] for h in exact_data["hits"]}
        assert returned_ws == {ws_a}
        returned_files = {h["filename"] for h in exact_data["hits"]}
        assert {"runbook.pdf", "escalation.docx"}.issubset(returned_files)

        docx_hits = [h for h in exact_data["hits"] if h["document_id"] == docx_doc_id]
        assert docx_hits[0]["heading"] == "Quota Escalation Policy"
        assert docx_hits[0]["bm25_rank"] is not None

        # Chunk IDs deduplicated in fused output
        hit_chunk_ids = [h["chunk_id"] for h in exact_data["hits"]]
        assert len(hit_chunk_ids) == len(set(hit_chunk_ids))

        # 2. Cross-tenant 404 isolation
        cross = await client_b.post(
            f"/api/v1/workspaces/{ws_a}/search",
            json={"query": "ERR-9042-QUOTA"},
            headers=_ORIGIN,
        )
        assert cross.status_code == 404

        # 3. Simulated cold API process restart: drop in-memory BM25 cache and verify rebuild
        app.state.lexical_index = BM25LexicalIndex(
            session_factory=factory,
            k1=settings.bm25_k1,
            b=settings.bm25_b,
            max_workspaces=settings.bm25_max_workspaces,
        )
        rebuilt_resp = await client_a.post(
            f"/api/v1/workspaces/{ws_a}/search",
            json={"query": "ERR-9042-QUOTA"},
            headers=_ORIGIN,
        )
        assert rebuilt_resp.status_code == 200
        assert [h["chunk_id"] for h in rebuilt_resp.json()["hits"]] == hit_chunk_ids

        # 4. Immediate exclusion upon delete BEFORE worker delete job finishes
        async with factory() as s:
            ver_before_del = (
                await s.execute(
                    text("SELECT index_version FROM workspaces WHERE id = :ws"),
                    {"ws": ws_a},
                )
            ).scalar_one()

        del_resp = await client_a.delete(f"/api/v1/documents/{docx_doc_id}", headers=_ORIGIN)
        assert del_resp.status_code == 202

        async with factory() as s:
            ver_after_del = (
                await s.execute(
                    text("SELECT index_version FROM workspaces WHERE id = :ws"),
                    {"ws": ws_a},
                )
            ).scalar_one()
        assert ver_after_del == ver_before_del + 1

        after_del_search = await client_a.post(
            f"/api/v1/workspaces/{ws_a}/search",
            json={"query": "ERR-9042-QUOTA"},
            headers=_ORIGIN,
        )
        assert after_del_search.status_code == 200
        remaining_doc_ids = {h["document_id"] for h in after_del_search.json()["hits"]}
        assert docx_doc_id not in remaining_doc_ids
        assert pdf_doc_id in remaining_doc_ids

        # Finish delete job cleanly
        await _drain_jobs(expected_count=1, object_store=object_store, vector_store=vector_store)

        # 5. Concurrent upload+ingest + search + delete race test
        concurrent_pdf = build_pdf(
            [
                "Concurrent phrase ZETA-8812 pipeline rulebook ensures zero stale search "
                "results during active background document ingestion and deletion."
            ]
        )
        up_conc = await client_a.post(
            f"/api/v1/workspaces/{ws_a}/documents",
            files=[("files", ("conc.pdf", concurrent_pdf, "application/pdf"))],
            headers=_ORIGIN,
        )
        assert up_conc.status_code == 202
        conc_doc_id = UUID(up_conc.json()["documents"][0]["document_id"])

        async def _ingest_conc() -> None:
            await _drain_jobs(
                expected_count=1, object_store=object_store, vector_store=vector_store
            )

        async def _search_loop() -> list[int]:
            codes: list[int] = []
            for _ in range(6):
                r = await client_a.post(
                    f"/api/v1/workspaces/{ws_a}/search",
                    json={"query": "ZETA-8812 ERR-9042-QUOTA"},
                    headers=_ORIGIN,
                )
                codes.append(r.status_code)
                for h in r.json()["hits"]:
                    assert h["workspace_id"] == ws_a
                    assert h["document_id"] != docx_doc_id
            return codes

        async def _delete_other() -> None:
            async with factory() as s:
                user_row = (
                    await s.execute(
                        text("SELECT id FROM users WHERE email = 'hybrid_a@example.com'")
                    )
                ).scalar_one()
                await DocumentRepository(s).request_delete(
                    document_id=UUID(pdf_doc_id), user_id=user_row
                )

        _, search_codes, _ = await asyncio.gather(_ingest_conc(), _search_loop(), _delete_other())
        assert all(code == 200 for code in search_codes)

        # Final verification: deleted pdf_doc_id absent, conc_doc_id present
        final_conc = await client_a.post(
            f"/api/v1/workspaces/{ws_a}/search",
            json={"query": "ZETA-8812"},
            headers=_ORIGIN,
        )
        assert final_conc.status_code == 200
        final_doc_ids = {h["document_id"] for h in final_conc.json()["hits"]}
        assert str(conc_doc_id) in final_doc_ids
        assert pdf_doc_id not in final_doc_ids

        # 6. Branch outage degradation + dual outage 503 via HTTP route
        orig_query = vector_store.query

        async def _fail_chroma(*args: object, **kwargs: object) -> list[object]:
            raise TransientIngestionError("VECTOR_STORE_UNAVAILABLE", "Simulated outage")

        vector_store.query = _fail_chroma  # type: ignore[method-assign]
        degraded = await client_a.post(
            f"/api/v1/workspaces/{ws_a}/search",
            json={"query": "ZETA-8812"},
            headers=_ORIGIN,
        )
        assert degraded.status_code == 200
        assert degraded.json()["degraded_branches"] == ["dense"]
        assert len(degraded.json()["hits"]) >= 1

        orig_lexical_search = app.state.lexical_index.search

        async def _fail_lexical(*args: object, **kwargs: object) -> list[object]:
            raise RuntimeError("Simulated lexical failure")

        app.state.lexical_index.search = _fail_lexical
        both_failed = await client_a.post(
            f"/api/v1/workspaces/{ws_a}/search",
            json={"query": "ZETA-8812"},
            headers=_ORIGIN,
        )
        assert both_failed.status_code == 503
        assert both_failed.json()["error"]["code"] == "RETRIEVAL_UNAVAILABLE"

        vector_store.query = orig_query  # type: ignore[method-assign]
        app.state.lexical_index.search = orig_lexical_search
