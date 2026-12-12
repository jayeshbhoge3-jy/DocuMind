"""End-to-end integration tests for Phase 2 ingestion slice."""

from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text

from documind.api.app import create_app
from documind.api.documents import get_object_store
from documind.core.settings import get_settings
from documind.domain.ports import ObjectStore, VectorStore
from documind.ingestion.embedder import build_embedder
from documind.ingestion.pipeline import process_ingestion_job
from documind.services.document_service import DocumentService
from documind.storage.database import get_session_factory
from documind.storage.object_store import S3ObjectStore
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
    ws = await client.post(
        "/api/v1/workspaces",
        json={"name": ws_name},
        headers=_ORIGIN,
    )
    assert ws.status_code == 201
    return str(ws.json()["id"])


async def test_preflight_rejects_oversized_batch_with_zero_side_effects(
    api_client: AsyncClient,
    object_store: ObjectStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If file 2 pushes total request over MAX_REQUEST_UPLOAD_MB, fail 413 with 0 commits."""
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    monkeypatch.setenv("MAX_REQUEST_UPLOAD_MB", "1")
    get_settings.cache_clear()

    ws_id = await _register_and_create_ws(api_client, "preflight@example.com", "PreflightWS")

    # Each valid PDF ~600 KB -> combined ~1.2 MB > 1 MB request limit
    big_page = "A" * 600_000
    f1 = build_pdf([big_page])
    f2 = build_pdf([big_page + "B"])

    resp = await api_client.post(
        f"/api/v1/workspaces/{ws_id}/documents",
        files=[
            ("files", ("part1.pdf", f1, "application/pdf")),
            ("files", ("part2.pdf", f2, "application/pdf")),
        ],
        headers=_ORIGIN,
    )
    assert resp.status_code == 413
    assert resp.json()["error"]["code"] == "FILE_TOO_LARGE"

    # Zero documents committed in PostgreSQL
    factory = get_session_factory()
    async with factory() as s:
        count = (
            await s.execute(
                text("SELECT count(*) FROM documents WHERE workspace_id = :ws"),
                {"ws": ws_id},
            )
        ).scalar_one()
        assert count == 0


async def test_e2e_pdf_docx_ingestion_scanned_retry_dedupe_and_404_isolation(
    db_env: str,
    object_store: ObjectStore,
    vector_store: VectorStore,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Full vertical slice: upload -> MinIO -> worker -> PG+Chroma -> query/download/delete/404."""
    import logging

    from documind.core.logging import setup_logging

    setup_logging(log_level="INFO", json_output=False)
    root_logger = logging.getLogger()
    if caplog.handler not in root_logger.handlers:
        root_logger.addHandler(caplog.handler)

    app = create_app()
    app.dependency_overrides[get_object_store] = lambda: object_store
    transport = ASGITransport(app=app)
    factory = get_session_factory()
    settings = get_settings()

    async with (
        AsyncClient(transport=transport, base_url="http://localhost:8080") as client_a,
        AsyncClient(transport=transport, base_url="http://localhost:8080") as client_b,
    ):
        ws_a = await _register_and_create_ws(client_a, "ing_a@example.com", "IngestWS-A")
        ws_b = await _register_and_create_ws(client_b, "ing_b@example.com", "IngestWS-B")

        pdf_bytes = build_pdf(
            [
                "Employees may carry forward up to five unused leave days into the next year.",
                "Contractors are governed by separate vendor agreements and do not accrue leave.",
            ]
        )
        docx_bytes = build_docx(
            [
                ("heading1", "Remote Work"),
                ("p", "Core collaboration hours are 10am to 4pm local time."),
                ("table", [["Equipment", "Stipend"], ["Monitor", "300 USD"]]),
            ]
        )
        scanned_pdf = build_pdf(["", ""])

        # 1. Partial multi-file upload: 1 valid PDF + 1 renamed executable -> 202 + errors[]
        partial = await client_a.post(
            f"/api/v1/workspaces/{ws_a}/documents",
            files=[
                ("files", ("leave.pdf", pdf_bytes, "application/pdf")),
                ("files", ("evil.pdf", b"MZ\x90\x00executable", "application/pdf")),
            ],
            headers=_ORIGIN,
        )
        assert partial.status_code == 202
        pdata = partial.json()
        assert len(pdata["documents"]) == 1
        assert len(pdata["errors"]) == 1
        assert pdata["errors"][0]["code"] == "UNSUPPORTED_FILE_TYPE"
        pdf_doc_id = pdata["documents"][0]["document_id"]

        # 2. Duplicate SHA-256 rejected with 409
        dup = await client_a.post(
            f"/api/v1/workspaces/{ws_a}/documents",
            files=[("files", ("leave-copy.pdf", pdf_bytes, "application/pdf"))],
            headers=_ORIGIN,
        )
        assert dup.status_code == 409
        assert dup.json()["error"]["code"] == "DOCUMENT_ALREADY_EXISTS"

        # 3. Upload DOCX and scanned PDF
        up_docx = await client_a.post(
            f"/api/v1/workspaces/{ws_a}/documents",
            files=[("files", ("remote.docx", docx_bytes, "application/octet-stream"))],
            headers=_ORIGIN,
        )
        assert up_docx.status_code == 202
        docx_doc_id = up_docx.json()["documents"][0]["document_id"]

        up_scan = await client_a.post(
            f"/api/v1/workspaces/{ws_a}/documents",
            files=[("files", ("scan.pdf", scanned_pdf, "application/pdf"))],
            headers=_ORIGIN,
        )
        assert up_scan.status_code == 202
        scan_doc_id = up_scan.json()["documents"][0]["document_id"]

        # 4. Run worker pipeline across all 3 queued jobs
        with caplog.at_level(logging.INFO):
            for _ in range(3):
                async with factory() as s:
                    job = await JobRepository(s).claim_next_job("e2e-worker", 180)
                assert job is not None
                await process_ingestion_job(
                    job,
                    worker_id="e2e-worker",
                    session_factory=factory,
                    object_store=object_store,
                    settings=settings,
                    vector_store=vector_store,
                )
        ing_logs = f"{caplog.text}\n{capsys.readouterr().out}"
        assert "ingestion_succeeded" in ing_logs
        assert "extract_ms=" in ing_logs
        assert "chunk_ms=" in ing_logs
        assert "embed_ms=" in ing_logs
        assert "index_ms=" in ing_logs
        assert "total_ms=" in ing_logs

        # 5. Verify PDF and DOCX reached indexed with stage=indexed & PG+Chroma consistent
        pdf_status = await client_a.get(f"/api/v1/documents/{pdf_doc_id}")
        assert pdf_status.status_code == 200
        assert pdf_status.json()["status"] == "indexed"
        assert pdf_status.json()["stage"] == "indexed"

        docx_status = await client_a.get(f"/api/v1/documents/{docx_doc_id}")
        assert docx_status.status_code == 200
        assert docx_status.json()["status"] == "indexed"

        scan_status = await client_a.get(f"/api/v1/documents/{scan_doc_id}")
        assert scan_status.status_code == 200
        assert scan_status.json()["status"] == "failed"
        assert scan_status.json()["error_code"] == "NO_TEXT_LAYER"

        async with factory() as s:
            pdf_pages = (
                (
                    await s.execute(
                        text("SELECT page FROM chunks WHERE document_id = :d ORDER BY chunk_index"),
                        {"d": pdf_doc_id},
                    )
                )
                .scalars()
                .all()
            )
            assert pdf_pages == [1, 2]

            docx_chunk = (
                await s.execute(
                    text(
                        "SELECT heading, content, embedding_model, embedding_dim "
                        "FROM chunks WHERE document_id = :d"
                    ),
                    {"d": docx_doc_id},
                )
            ).one()
            assert docx_chunk[0] == "Remote Work"
            assert "300 USD" in docx_chunk[1]
            assert docx_chunk[2] == "fake/text-embedding-3-small@v1"
            assert docx_chunk[3] == 16

            # Workspace index_version bumped once per indexed doc (2 total)
            idx_ver = (
                await s.execute(
                    text("SELECT index_version FROM workspaces WHERE id = :ws"),
                    {"ws": ws_a},
                )
            ).scalar_one()
            assert idx_ver == 2

            # Vector query returns ws_a hits and 0 hits for ws_b
            from uuid import UUID

            svc = DocumentService(DocumentRepository(s), object_store, settings)
            embedder = build_embedder(settings)
            ws_a_hits = await svc.query_workspace_vectors(
                workspace_id=UUID(ws_a),
                query_text="Core collaboration hours are 10am to 4pm local time.",
                top_k=5,
                embedder=embedder,
                vector_store=vector_store,
            )
            assert len(ws_a_hits) > 0
            ws_b_hits = await svc.query_workspace_vectors(
                workspace_id=UUID(ws_b),
                query_text="Core collaboration hours are 10am to 4pm local time.",
                top_k=5,
                embedder=embedder,
                vector_store=vector_store,
            )
            assert ws_b_hits == []

        # 6. Pre-signed download URL includes attachment disposition & works without custom Host
        dl = await client_a.get(f"/api/v1/documents/{pdf_doc_id}/file")
        assert dl.status_code == 200
        signed_url = dl.json()["url"]
        assert "leave.pdf" in signed_url or dl.json()["filename"] == "leave.pdf"
        if isinstance(object_store, S3ObjectStore):
            async with AsyncClient() as raw_http:
                fetched = await raw_http.get(signed_url)
            assert fetched.status_code == 200
            assert fetched.content == pdf_bytes
            assert "attachment" in fetched.headers.get("content-disposition", "")

        # 7. Concurrent retry on failed scanned PDF -> one 202, one 409, old job preserved
        r1, r2 = await asyncio.gather(
            client_a.post(f"/api/v1/documents/{scan_doc_id}/retry", headers=_ORIGIN),
            client_a.post(f"/api/v1/documents/{scan_doc_id}/retry", headers=_ORIGIN),
        )
        assert sorted([r1.status_code, r2.status_code]) == [202, 409]

        async with factory() as s:
            job_states = (
                (
                    await s.execute(
                        text(
                            "SELECT state FROM ingestion_jobs WHERE document_id = :d "
                            "ORDER BY created_at ASC"
                        ),
                        {"d": scan_doc_id},
                    )
                )
                .scalars()
                .all()
            )
            assert job_states == ["failed", "queued"]

        # 8. Cross-tenant 404 isolation across all document endpoints
        assert (
            await client_b.post(
                f"/api/v1/workspaces/{ws_a}/documents",
                files=[("files", ("x.pdf", pdf_bytes, "application/pdf"))],
                headers=_ORIGIN,
            )
        ).status_code == 404
        assert (await client_b.get(f"/api/v1/workspaces/{ws_a}/documents")).status_code == 404
        assert (await client_b.get(f"/api/v1/documents/{pdf_doc_id}")).status_code == 404
        assert (await client_b.get(f"/api/v1/documents/{pdf_doc_id}/file")).status_code == 404
        assert (
            await client_b.post(f"/api/v1/documents/{scan_doc_id}/retry", headers=_ORIGIN)
        ).status_code == 404
        assert (await client_b.get(f"/api/v1/documents/{uuid4()}")).status_code == 404


async def test_split_internal_and_public_endpoint_presigned_url_download(
    db_env: str,
    object_store: ObjectStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When internal S3 endpoint differs from public endpoint, API signs against public host."""
    if not isinstance(object_store, S3ObjectStore):
        pytest.skip("Requires live MinIO S3ObjectStore")

    app = create_app()
    app.dependency_overrides[get_object_store] = lambda: object_store
    transport = ASGITransport(app=app)
    pdf_bytes = build_pdf(["Split internal minio:9000 and public localhost:9000 signing check."])

    async with AsyncClient(transport=transport, base_url="http://localhost:8080") as client:
        ws_id = await _register_and_create_ws(client, "split_url@example.com", "SplitURLWS")
        up = await client.post(
            f"/api/v1/workspaces/{ws_id}/documents",
            files=[("files", ("split.pdf", pdf_bytes, "application/pdf"))],
            headers=_ORIGIN,
        )
        assert up.status_code == 202
        doc_id = up.json()["documents"][0]["document_id"]

        # Emulate Docker API: internal calls hit minio:9000, signed URLs target localhost:9000
        app.dependency_overrides.pop(get_object_store, None)
        monkeypatch.setenv("OBJECT_STORE_ENDPOINT", "http://minio:9000")
        monkeypatch.setenv("OBJECT_STORE_PUBLIC_ENDPOINT", "http://localhost:9000")
        get_settings.cache_clear()
        try:
            dl = await client.get(f"/api/v1/documents/{doc_id}/file")
        finally:
            get_settings.cache_clear()

        assert dl.status_code == 200
        signed_url = dl.json()["url"]
        assert signed_url.startswith("http://localhost:9000/"), signed_url

    async with AsyncClient() as raw_http:
        fetched = await raw_http.get(signed_url)
    assert fetched.status_code == 200
    assert fetched.content == pdf_bytes
    assert fetched.headers.get("content-disposition") == 'attachment; filename="split.pdf"'
