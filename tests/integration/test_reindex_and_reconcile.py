"""Integration tests for two-phase workspace re-indexing, safe retirement, and reconciliation."""

from __future__ import annotations

from uuid import UUID, uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text

from documind.api.app import create_app
from documind.api.documents import get_object_store
from documind.core.settings import get_settings
from documind.domain.ports import ObjectStore, VectorItem, VectorStore
from documind.ingestion.embedder import build_embedder
from documind.ingestion.pipeline import process_ingestion_job
from documind.retrieval.reconciler import reconcile_workspace
from documind.retrieval.vector_store import make_collection_name
from documind.services.document_service import DocumentService
from documind.storage.database import get_session_factory
from documind.storage.repositories import DocumentRepository, JobRepository
from tests.doc_builders import build_pdf

pytestmark = pytest.mark.integration
_ORIGIN = {"Origin": "http://localhost:8080"}


async def test_two_phase_reindex_atomic_activation_interruption_and_reconciliation(
    db_env: str,
    object_store: ObjectStore,
    vector_store: VectorStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Correction C: populate -> retain old -> interrupt/recover -> activate -> retire."""
    app = create_app()
    app.dependency_overrides[get_object_store] = lambda: object_store
    factory = get_session_factory()
    settings_v1 = get_settings()
    embedder_v1 = build_embedder(settings_v1)

    async with (
        AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost:8080") as client,
        AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost:8080") as other,
    ):
        await client.post(
            "/api/v1/auth/register",
            json={"email": "reindex@example.com", "password": "strong-password-123"},
            headers=_ORIGIN,
        )
        await other.post(
            "/api/v1/auth/register",
            json={"email": "reindex_other@example.com", "password": "strong-password-123"},
            headers=_ORIGIN,
        )
        ws_id = UUID(
            (
                await client.post("/api/v1/workspaces", json={"name": "ReindexWS"}, headers=_ORIGIN)
            ).json()["id"]
        )

        # Cross-tenant reindex returns 404
        assert (
            await other.post(f"/api/v1/workspaces/{ws_id}/reindex", headers=_ORIGIN)
        ).status_code == 404

        up = await client.post(
            f"/api/v1/workspaces/{ws_id}/documents",
            files=[
                (
                    "files",
                    (
                        "d1.pdf",
                        build_pdf(
                            [
                                "First company policy describing annual vacation "
                                "carry over rules and approval guidelines."
                            ]
                        ),
                        "application/pdf",
                    ),
                ),
                (
                    "files",
                    (
                        "d2.pdf",
                        build_pdf(
                            [
                                "Second company policy describing travel expense "
                                "limits and reimbursement schedules."
                            ]
                        ),
                        "application/pdf",
                    ),
                ),
            ],
            headers=_ORIGIN,
        )
        assert up.status_code == 202

        for _ in range(2):
            async with factory() as s:
                job = await JobRepository(s).claim_next_job("w-v1", 180)
            assert job is not None
            await process_ingestion_job(
                job,
                worker_id="w-v1",
                session_factory=factory,
                object_store=object_store,
                settings=settings_v1,
                embedder=embedder_v1,
                vector_store=vector_store,
            )

        col_v1 = make_collection_name(ws_id, model_id=embedder_v1.model, dim=embedder_v1.dim)
        assert await vector_store.count(str(ws_id), collection_name=col_v1) == 2

        # Switch embedding model & dimension to v2
        monkeypatch.setenv("EMBEDDING_MODEL", "text-embedding-3-large")
        monkeypatch.setenv("EMBEDDING_MODEL_VERSION", "v2")
        monkeypatch.setenv("EMBEDDING_DIM", "32")
        get_settings.cache_clear()
        settings_v2 = get_settings()
        embedder_v2 = build_embedder(settings_v2)
        col_v2 = make_collection_name(ws_id, model_id=embedder_v2.model, dim=embedder_v2.dim)
        assert col_v2 != col_v1

        reindex_resp = await client.post(f"/api/v1/workspaces/{ws_id}/reindex", headers=_ORIGIN)
        assert reindex_resp.status_code == 202
        assert reindex_resp.json()["queued_documents"] == 2

        # Run ONLY 1 of 2 reindex jobs -> simulate interrupted re-indexing
        async with factory() as s:
            rjob_1 = await JobRepository(s).claim_next_job("w-v2-1", 180)
        assert rjob_1 is not None and rjob_1.kind == "reindex"
        await process_ingestion_job(
            rjob_1,
            worker_id="w-v2-1",
            session_factory=factory,
            object_store=object_store,
            settings=settings_v2,
            embedder=embedder_v2,
            vector_store=vector_store,
        )

        # Mid-reindex: old collection remains active/unmodified; new collection retained
        async with factory() as s:
            ws_row = (
                await s.execute(
                    text(
                        "SELECT active_embedding_model, active_embedding_dim, index_version "
                        "FROM workspaces WHERE id = :ws"
                    ),
                    {"ws": ws_id},
                )
            ).one()
            assert ws_row[0] == embedder_v1.model
            assert ws_row[1] == 16
            assert ws_row[2] == 2

        assert await vector_store.count(str(ws_id), collection_name=col_v1) == 2
        assert await vector_store.count(str(ws_id), collection_name=col_v2) == 1

        mid_report = await reconcile_workspace(
            ws_id, session_factory=factory, vector_store=vector_store
        )
        assert mid_report.orphans_deleted == 0
        assert mid_report.retired_collections_deleted == 0

        # Calling reindex again after interruption queues 0 extra duplicates because job 2 is queued
        reindex_again = await client.post(f"/api/v1/workspaces/{ws_id}/reindex", headers=_ORIGIN)
        assert reindex_again.status_code == 202
        assert reindex_again.json()["queued_documents"] == 0

        # Finish 2nd reindex job -> triggers atomic activation + safe retirement of col_v1
        async with factory() as s:
            rjob_2 = await JobRepository(s).claim_next_job("w-v2-2", 180)
        assert rjob_2 is not None and rjob_2.kind == "reindex"
        await process_ingestion_job(
            rjob_2,
            worker_id="w-v2-2",
            session_factory=factory,
            object_store=object_store,
            settings=settings_v2,
            embedder=embedder_v2,
            vector_store=vector_store,
        )

        async with factory() as s:
            ws_after = (
                await s.execute(
                    text(
                        "SELECT active_embedding_model, active_embedding_dim, index_version "
                        "FROM workspaces WHERE id = :ws"
                    ),
                    {"ws": ws_id},
                )
            ).one()
            assert ws_after[0] == embedder_v2.model
            assert ws_after[1] == 32
            assert ws_after[2] == 3

            hits = await DocumentService(
                DocumentRepository(s), object_store, settings_v2
            ).query_workspace_vectors(
                workspace_id=ws_id,
                query_text="travel expense limits",
                top_k=5,
                embedder=embedder_v2,
                vector_store=vector_store,
            )
            assert len(hits) == 2

        # Old collection retired and absent
        cols_remaining = await vector_store.list_workspace_collections(str(ws_id))
        assert cols_remaining == [col_v2]

        # Reconciler detects & cleans injected orphan + detects missing PG vector
        orphan_id = str(uuid4())
        await vector_store.upsert(
            str(ws_id),
            [
                VectorItem(
                    id=orphan_id, embedding=[0.25] * 32, metadata={"document_id": str(uuid4())}
                )
            ],
            collection_name=col_v2,
            expected_dim=32,
            embedding_model=embedder_v2.model,
        )
        rep_orphan = await reconcile_workspace(
            ws_id, session_factory=factory, vector_store=vector_store
        )
        assert rep_orphan.orphans_deleted == 1

        existing_ids = await vector_store.list_ids(str(ws_id), collection_name=col_v2)
        missing_target = next(iter(existing_ids))
        await vector_store.delete(str(ws_id), [missing_target], collection_name=col_v2)

        rep_missing = await reconcile_workspace(
            ws_id, session_factory=factory, vector_store=vector_store
        )
        assert rep_missing.missing_documents_requeued == 1
