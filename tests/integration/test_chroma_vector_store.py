"""Integration tests for ChromaVectorStore against live ChromaDB 0.5.23 container."""

from __future__ import annotations

import os
from uuid import uuid4

import httpx
import pytest

from documind.core.errors import PermanentIngestionError, TransientIngestionError
from documind.domain.ports import VectorItem
from documind.retrieval.vector_store import ChromaVectorStore, make_collection_name

pytestmark = pytest.mark.integration


def _chroma_url() -> str:
    return os.environ.get("TEST_CHROMA_URL", "http://localhost:8000")


async def _ensure_live_chroma() -> str:
    url = _chroma_url()
    async with httpx.AsyncClient(timeout=2.0) as client:
        resp = await client.get(f"{url}/api/v1/heartbeat")
        resp.raise_for_status()
    return url


async def test_live_chroma_crud_workspace_isolation_idempotency_and_dim_check() -> None:
    """Verify actual create, get, upsert, query, count, delete against ChromaDB 0.5.23."""
    url = await _ensure_live_chroma()
    store = ChromaVectorStore(base_url=url, timeout_seconds=10.0)

    ws_a = str(uuid4())
    ws_b = str(uuid4())
    col_a = make_collection_name(ws_a, model_id="fake/test@v1", dim=4)
    col_b = make_collection_name(ws_b, model_id="fake/test@v1", dim=4)

    try:
        c1 = str(uuid4())
        c2 = str(uuid4())
        cb = str(uuid4())

        await store.upsert(
            ws_a,
            [
                VectorItem(
                    id=c1,
                    embedding=[1.0, 0.0, 0.0, 0.0],
                    metadata={"document_id": "doc-a1", "chunk_index": 0, "page": 1},
                ),
                VectorItem(
                    id=c2,
                    embedding=[0.0, 1.0, 0.0, 0.0],
                    metadata={"document_id": "doc-a2", "chunk_index": 0, "heading": "Policy"},
                ),
            ],
            collection_name=col_a,
            expected_dim=4,
            embedding_model="fake/test@v1",
        )
        await store.upsert(
            ws_b,
            [
                VectorItem(
                    id=cb,
                    embedding=[1.0, 0.0, 0.0, 0.0],
                    metadata={"document_id": "doc-b1", "chunk_index": 0},
                )
            ],
            collection_name=col_b,
            expected_dim=4,
            embedding_model="fake/test@v1",
        )

        # Idempotent re-upsert does not create duplicates
        await store.upsert(
            ws_a,
            [
                VectorItem(
                    id=c1,
                    embedding=[1.0, 0.0, 0.0, 0.0],
                    metadata={"document_id": "doc-a1", "chunk_index": 0, "page": 2},
                )
            ],
            collection_name=col_a,
            expected_dim=4,
            embedding_model="fake/test@v1",
        )
        assert await store.count(ws_a, collection_name=col_a) == 2
        assert await store.list_ids(ws_a, collection_name=col_a) == {c1, c2}

        # Cosine query ranks matching vector first & isolates workspaces
        hits_a = await store.query(ws_a, [1.0, 0.0, 0.0, 0.0], top_k=5, collection_name=col_a)
        assert [h.chunk_id for h in hits_a] == [c1, c2]
        assert hits_a[0].score > hits_a[1].score
        assert cb not in {h.chunk_id for h in hits_a}

        # Querying workspace A collection with workspace B filter yields zero hits
        cross_hits = await store.query(ws_b, [1.0, 0.0, 0.0, 0.0], top_k=5, collection_name=col_a)
        assert cross_hits == []

        # Dimension mismatch rejected before corrupting collection
        with pytest.raises(PermanentIngestionError) as exc_info:
            await store.upsert(
                ws_a,
                [VectorItem(id=str(uuid4()), embedding=[1.0, 0.0], metadata={})],
                collection_name=col_a,
                expected_dim=2,
            )
        assert exc_info.value.error_code == "VECTOR_DIM_MISMATCH"

        # Delete by document_id removes doc-a1 without affecting doc-a2
        await store.delete_document_vectors(ws_a, "doc-a1", collection_name=col_a)
        assert await store.count(ws_a, collection_name=col_a) == 1
        assert await store.list_ids(ws_a, collection_name=col_a) == {c2}

        # Delete remaining ID
        await store.delete(ws_a, [c2], collection_name=col_a)
        assert await store.count(ws_a, collection_name=col_a) == 0

        assert col_a in await store.list_workspace_collections(ws_a)
    finally:
        await store.delete_collection(col_a)
        await store.delete_collection(col_b)
        await store.aclose()


async def test_chroma_unavailability_raises_transient_ingestion_error() -> None:
    store = ChromaVectorStore(base_url="http://127.0.0.1:19999", timeout_seconds=0.3)
    try:
        with pytest.raises(TransientIngestionError) as exc:
            await store.count("ws-offline")
        assert exc.value.error_code == "VECTOR_STORE_UNAVAILABLE"
    finally:
        await store.aclose()
