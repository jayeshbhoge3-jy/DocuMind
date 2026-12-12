"""Deterministic integration tests for transaction order, concurrent deletion, and crashes."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text

from documind.api.app import create_app
from documind.api.documents import get_object_store
from documind.core.errors import LeaseLostError, TransientIngestionError
from documind.core.settings import get_settings
from documind.domain.ports import ObjectStore, VectorItem, VectorStore
from documind.ingestion.embedder import build_embedder
from documind.ingestion.pipeline import process_ingestion_job
from documind.retrieval.vector_store import make_collection_name
from documind.services.document_service import DocumentService
from documind.storage.database import get_session_factory
from documind.storage.repositories import DocumentRepository, JobRepository
from tests.doc_builders import build_pdf

pytestmark = pytest.mark.integration
_ORIGIN = {"Origin": "http://localhost:8080"}


async def _setup_user_ws_and_upload(
    client: AsyncClient, email: str, pdf_text: str
) -> tuple[UUID, UUID, UUID]:
    reg = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "strong-password-123"},
        headers=_ORIGIN,
    )
    assert reg.status_code == 201
    ws_id = UUID(
        (await client.post("/api/v1/workspaces", json={"name": "ConcWS"}, headers=_ORIGIN)).json()[
            "id"
        ]
    )
    up = await client.post(
        f"/api/v1/workspaces/{ws_id}/documents",
        files=[("files", ("doc.pdf", build_pdf([pdf_text]), "application/pdf"))],
        headers=_ORIGIN,
    )
    assert up.status_code == 202
    doc_item = up.json()["documents"][0]
    return ws_id, UUID(doc_item["document_id"]), UUID(doc_item["job_id"])


async def test_tx_a_precedes_vector_delete_and_chroma_failure_never_marks_indexed(
    db_env: str,
    object_store: ObjectStore,
    vector_store: VectorStore,
) -> None:
    """Mandatory Correction A: Tx A commits 'processing' before Chroma; failures retry."""
    app = create_app()
    app.dependency_overrides[get_object_store] = lambda: object_store
    factory = get_session_factory()
    settings = get_settings()

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://localhost:8080"
    ) as client:
        ws_id, doc_id, job_id = await _setup_user_ws_and_upload(
            client,
            "txa@example.com",
            "Transaction order proof document with sufficient text layer content for extraction.",
        )

    class _FailingOnceUpsertStore:
        def __init__(self, inner: VectorStore) -> None:
            self._inner = inner
            self.saw_processing_before_delete = False
            self.upsert_calls = 0

        async def delete_document_vectors(
            self, workspace_id: str, document_id: str, *, collection_name: str | None = None
        ) -> None:
            async with factory() as s:
                status_val = (
                    await s.execute(
                        text("SELECT status FROM documents WHERE id = :d"),
                        {"d": UUID(document_id)},
                    )
                ).scalar_one()
                self.saw_processing_before_delete = status_val == "processing"
            await self._inner.delete_document_vectors(
                workspace_id, document_id, collection_name=collection_name
            )

        async def upsert(self, workspace_id: str, items: list[VectorItem], **kwargs: Any) -> None:
            self.upsert_calls += 1
            if self.upsert_calls == 1:
                raise TransientIngestionError("VECTOR_STORE_UNAVAILABLE", "Chroma simulated outage")
            await self._inner.upsert(workspace_id, items, **kwargs)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    wrapped = _FailingOnceUpsertStore(vector_store)
    async with factory() as s:
        job = await JobRepository(s).claim_next_job("w-tx", 180)
    assert job is not None

    await process_ingestion_job(
        job,
        worker_id="w-tx",
        session_factory=factory,
        object_store=object_store,
        settings=settings,
        vector_store=wrapped,  # type: ignore[arg-type]
    )
    assert wrapped.saw_processing_before_delete is True

    # Document must NOT be marked indexed after Chroma failure
    async with factory() as s:
        doc_row = (
            await s.execute(
                text("SELECT status, error_code FROM documents WHERE id = :d"), {"d": doc_id}
            )
        ).one()
        assert doc_row[0] == "queued"
        assert doc_row[1] == "VECTOR_STORE_UNAVAILABLE"

        # Force run_after back to now() so retry runs immediately
        await s.execute(
            text("UPDATE ingestion_jobs SET run_after = now() - interval '1 second' WHERE id = :j"),
            {"j": job_id},
        )
        await s.commit()
        retry_job = await JobRepository(s).claim_next_job("w-tx-2", 180)
    assert retry_job is not None

    await process_ingestion_job(
        retry_job,
        worker_id="w-tx-2",
        session_factory=factory,
        object_store=object_store,
        settings=settings,
        vector_store=vector_store,
    )

    async with factory() as s:
        status_after = (
            await s.execute(text("SELECT status FROM documents WHERE id = :d"), {"d": doc_id})
        ).scalar_one()
        assert status_after == "indexed"
        embedder = build_embedder(settings)
        col = make_collection_name(ws_id, model_id=embedder.model, dim=embedder.dim)
        assert await vector_store.count(str(ws_id), collection_name=col) == 1


async def test_concurrent_delete_during_ingestion_before_upsert_never_leaves_zombie_vectors(
    db_env: str,
    object_store: ObjectStore,
    vector_store: VectorStore,
) -> None:
    """Order 1: DELETE fires right before Chroma upsert -> zero vectors left."""
    app = create_app()
    app.dependency_overrides[get_object_store] = lambda: object_store
    factory = get_session_factory()
    settings = get_settings()

    async with (
        AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost:8080") as client_a,
        AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost:8080") as client_b,
    ):
        await client_b.post(
            "/api/v1/auth/register",
            json={"email": "other_del@example.com", "password": "strong-password-123"},
            headers=_ORIGIN,
        )
        ws_id, doc_id, _ = await _setup_user_ws_and_upload(
            client_a,
            "del_order1@example.com",
            "Confidential salary policy document with sufficient extractable text for testing.",
        )

        # Cross-tenant DELETE returns 404
        assert (
            await client_b.delete(f"/api/v1/documents/{doc_id}", headers=_ORIGIN)
        ).status_code == 404

        async with factory() as s:
            ingest_job = await JobRepository(s).claim_next_job("w-ingest", 180)
        assert ingest_job is not None

        async def _trigger_delete_before_upsert(stage_name: str, _d: UUID) -> None:
            if stage_name == "before_upsert":
                del_resp = await client_a.delete(f"/api/v1/documents/{doc_id}", headers=_ORIGIN)
                assert del_resp.status_code == 202
                assert del_resp.json()["status"] == "deleting"
                # Idempotent duplicate DELETE also returns 202
                del_resp2 = await client_a.delete(f"/api/v1/documents/{doc_id}", headers=_ORIGIN)
                assert del_resp2.status_code == 202

                # While ingest job is still running, Worker 2 must NOT claim the delete job
                async with factory() as s_w2:
                    premature_claim = await JobRepository(s_w2).claim_next_job("w-del-early", 180)
                    assert premature_claim is None

        await process_ingestion_job(
            ingest_job,
            worker_id="w-ingest",
            session_factory=factory,
            object_store=object_store,
            settings=settings,
            vector_store=vector_store,
            on_hook=_trigger_delete_before_upsert,
        )

        # Now delete job can be claimed and completes cleanup cleanly
        async with factory() as s:
            del_job = await JobRepository(s).claim_next_job("w-del", 180)
        assert del_job is not None and del_job.kind == "delete"

        await process_ingestion_job(
            del_job,
            worker_id="w-del",
            session_factory=factory,
            object_store=object_store,
            settings=settings,
            vector_store=vector_store,
        )

        embedder = build_embedder(settings)
        col = make_collection_name(ws_id, model_id=embedder.model, dim=embedder.dim)
        assert await vector_store.count(str(ws_id), collection_name=col) == 0

        async with factory() as s:
            status_val = (
                await s.execute(text("SELECT status FROM documents WHERE id = :d"), {"d": doc_id})
            ).scalar_one()
            assert status_val == "deleted"
            chunk_cnt = (
                await s.execute(
                    text("SELECT count(*) FROM chunks WHERE document_id = :d"), {"d": doc_id}
                )
            ).scalar_one()
            assert chunk_cnt == 0


async def test_concurrent_delete_after_upsert_before_tx_b_and_query_rejection(
    db_env: str,
    object_store: ObjectStore,
    vector_store: VectorStore,
) -> None:
    """Order 2: DELETE arrives after upsert before Tx B -> Tx B aborts & vectors purged."""
    app = create_app()
    app.dependency_overrides[get_object_store] = lambda: object_store
    factory = get_session_factory()
    settings = get_settings()

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://localhost:8080"
    ) as client:
        ws_id, doc_id, _ = await _setup_user_ws_and_upload(
            client,
            "del_order2@example.com",
            "Secret merger document deleted mid-commit with enough characters per page.",
        )

        async with factory() as s:
            ingest_job = await JobRepository(s).claim_next_job("w-ing2", 180)
        assert ingest_job is not None

        async def _delete_after_upsert(stage_name: str, _d: UUID) -> None:
            if stage_name == "after_upsert":
                del_resp = await client.delete(f"/api/v1/documents/{doc_id}", headers=_ORIGIN)
                assert del_resp.status_code == 202
                # Query path must reject immediately as soon as deleted_at is set
                async with factory() as s_q:
                    hits = await DocumentService(
                        DocumentRepository(s_q), object_store, settings
                    ).query_workspace_vectors(
                        workspace_id=ws_id,
                        query_text="Secret merger",
                        top_k=5,
                        embedder=build_embedder(settings),
                        vector_store=vector_store,
                    )
                    assert hits == []

        await process_ingestion_job(
            ingest_job,
            worker_id="w-ing2",
            session_factory=factory,
            object_store=object_store,
            settings=settings,
            vector_store=vector_store,
            on_hook=_delete_after_upsert,
        )

        # Ingest rolled back Tx B and deleted its Chroma vectors immediately; delete job finishes
        embedder = build_embedder(settings)
        col = make_collection_name(ws_id, model_id=embedder.model, dim=embedder.dim)
        assert await vector_store.count(str(ws_id), collection_name=col) == 0

        async with factory() as s:
            del_job = await JobRepository(s).claim_next_job("w-del2", 180)
        assert del_job is not None and del_job.kind == "delete"

        # Simulate mid-delete transient crash, then idempotent retry
        class _FailFirstDeleteStorage:
            def __init__(self, inner: ObjectStore) -> None:
                self._inner = inner
                self.calls = 0

            async def delete(self, key: str) -> None:
                self.calls += 1
                if self.calls == 1:
                    raise TransientIngestionError("STORAGE_FAIL", "transient S3 delete fail")
                await self._inner.delete(key)

            def __getattr__(self, name: str) -> Any:
                return getattr(self._inner, name)

        flaky_store = _FailFirstDeleteStorage(object_store)
        await process_ingestion_job(
            del_job,
            worker_id="w-del2",
            session_factory=factory,
            object_store=flaky_store,  # type: ignore[arg-type]
            settings=settings,
            vector_store=vector_store,
        )
        async with factory() as s:
            await s.execute(
                text(
                    "UPDATE ingestion_jobs SET run_after = now() - interval '1 second' "
                    "WHERE id = :j"
                ),
                {"j": del_job.id},
            )
            await s.commit()
            retry_del = await JobRepository(s).claim_next_job("w-del2-retry", 180)
        assert retry_del is not None
        await process_ingestion_job(
            retry_del,
            worker_id="w-del2-retry",
            session_factory=factory,
            object_store=flaky_store,  # type: ignore[arg-type]
            settings=settings,
            vector_store=vector_store,
        )

        async with factory() as s:
            final_status = (
                await s.execute(text("SELECT status FROM documents WHERE id = :d"), {"d": doc_id})
            ).scalar_one()
            assert final_status == "deleted"


async def test_stale_worker_cannot_resurrect_deleted_document_and_reaper_marks_deleted(
    db_env: str,
    object_store: ObjectStore,
    vector_store: VectorStore,
) -> None:
    """Stale worker with expired lease cannot restore a deleted document; reaper aborts it."""
    app = create_app()
    app.dependency_overrides[get_object_store] = lambda: object_store
    factory = get_session_factory()
    settings = get_settings()

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://localhost:8080"
    ) as client:
        _, doc_id, ingest_job_id = await _setup_user_ws_and_upload(
            client,
            "stale_del@example.com",
            "Stale worker resurrection guard document containing valid text layer content.",
        )
        async with factory() as s:
            claimed = await JobRepository(s).claim_next_job("stale-w", 180)
            assert claimed is not None
            await s.execute(
                text("UPDATE ingestion_jobs SET lease_expires_at = :past WHERE id = :j"),
                {"past": datetime.now(UTC) - timedelta(minutes=5), "j": ingest_job_id},
            )
            await s.commit()

        assert (
            await client.delete(f"/api/v1/documents/{doc_id}", headers=_ORIGIN)
        ).status_code == 202

        async with factory() as s:
            # Heartbeat refuses stale worker & deleted document
            assert await JobRepository(s).renew_lease(ingest_job_id, "stale-w", 180) is False
            requeued, _ = await JobRepository(s).reap_expired_leases()
            assert requeued == 0  # Marked DOCUMENT_DELETED failed instead of re-queued

            del_job = await JobRepository(s).claim_next_job("del-w", 180)
        assert del_job is not None and del_job.kind == "delete"
        await process_ingestion_job(
            del_job,
            worker_id="del-w",
            session_factory=factory,
            object_store=object_store,
            settings=settings,
            vector_store=vector_store,
        )

        # Even if stale worker wakes up and tries finalize_document_indexed -> LeaseLostError
        async with factory() as s_stale:
            with pytest.raises(LeaseLostError):
                await JobRepository(s_stale).finalize_document_indexed(
                    ingest_job_id,
                    "stale-w",
                    doc_id,
                    embedding_model="fake/text-embedding-3-small@v1",
                    embedding_version="v1",
                    embedding_dim=16,
                )
        async with factory() as s:
            assert (
                await s.execute(text("SELECT status FROM documents WHERE id = :d"), {"d": doc_id})
            ).scalar_one() == "deleted"
