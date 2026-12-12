"""Unit tests for HybridRetriever orchestration, degradation, and PG authorization."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import UUID, uuid4

import pytest

from documind.core.errors import ServiceUnavailableError, TransientIngestionError
from documind.domain.fakes import FakeEmbedder, FakeLexicalIndex, FakeVectorStore
from documind.domain.models import VerifiedChunkDTO
from documind.domain.ports import Hit, VectorItem
from documind.retrieval.hybrid import HybridRetriever
from documind.retrieval.vector_store import make_collection_name
from documind.storage.repositories import DocumentRepository

WS_A = UUID("aaaaaaaa-1111-1111-1111-111111111111")
WS_B = UUID("bbbbbbbb-2222-2222-2222-222222222222")
DOC_1 = UUID("11111111-0000-0000-0000-000000000001")

C1 = UUID("00000000-0000-0000-0000-000000000101")
C2 = UUID("00000000-0000-0000-0000-000000000102")
C_DELETED = UUID("00000000-0000-0000-0000-000000000999")


def _dummy_session_factory():  # type: ignore[no-untyped-def]
    @asynccontextmanager
    async def _factory() -> AsyncIterator[object]:
        yield object()

    return _factory


def _verified_dto(cid: UUID, content: str, *, page: int = 1) -> VerifiedChunkDTO:
    return VerifiedChunkDTO(
        id=cid,
        document_id=DOC_1,
        workspace_id=WS_A,
        chunk_index=0,
        content=content,
        page=page,
        heading="Policy",
        filename="policy.pdf",
        source_url="https://example.com/policy.pdf",
        token_count=8,
        chunker_version="rc-512-64-v1",
    )


async def test_hybrid_retriever_merges_and_filters_deleted_via_pg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedder = FakeEmbedder(dim=8)
    vector_store = FakeVectorStore()
    lexical = FakeLexicalIndex()

    col = make_collection_name(WS_A, model_id=embedder.model, dim=embedder.dim)
    vecs = await embedder.embed(["ERR-9042 quota", "general summary"])
    await vector_store.upsert(
        str(WS_A),
        [
            VectorItem(id=str(C_DELETED), embedding=vecs[0], metadata={"document_id": str(DOC_1)}),
            VectorItem(id=str(C1), embedding=vecs[0], metadata={"document_id": str(DOC_1)}),
            VectorItem(id=str(C2), embedding=vecs[1], metadata={"document_id": str(DOC_1)}),
        ],
        collection_name=col,
    )
    lexical.seed(
        str(WS_A),
        {
            str(C1): "Quota rule ERR-9042 details.",
            str(C_DELETED): "Deleted ERR-9042 chunk.",
        },
    )

    active_rows = {
        C1: _verified_dto(C1, "Quota rule ERR-9042 details.", page=2),
        C2: _verified_dto(C2, "General summary.", page=3),
    }

    async def _fake_active_emb(self: DocumentRepository, workspace_id: UUID):  # type: ignore[no-untyped-def]
        return (embedder.model, "v1", embedder.dim)

    async def _fake_verify(
        self: DocumentRepository, workspace_id: UUID, chunk_ids: list[UUID]
    ) -> list[VerifiedChunkDTO]:
        return [active_rows[cid] for cid in chunk_ids if cid in active_rows]

    monkeypatch.setattr(DocumentRepository, "get_workspace_active_embedding", _fake_active_emb)
    monkeypatch.setattr(DocumentRepository, "verify_active_chunks_with_source", _fake_verify)

    retriever = HybridRetriever(
        session_factory=_dummy_session_factory(),
        embedder=embedder,
        vector_store=vector_store,
        lexical_index=lexical,
        dense_k=30,
        bm25_k=30,
        rrf_k=60,
        fused_k=40,
        branch_timeout_seconds=2.0,
    )

    res = await retriever.retrieve(workspace_id=WS_A, query="ERR-9042")
    assert res.degraded_branches == []
    # C_DELETED must be stripped out by PG truth verification while preserving fused order
    assert [h.chunk.id for h in res.hits] == [C1, C2]
    assert res.hits[0].chunk.filename == "policy.pdf"
    assert res.hits[0].chunk.source_url == "https://example.com/policy.pdf"
    assert res.hits[0].chunk.page == 2
    assert res.hits[0].dense_rank is not None
    assert res.hits[0].bm25_rank == 1
    assert res.dense_ms >= 0.0
    assert res.bm25_ms >= 0.0
    assert res.pg_verify_ms >= 0.0

    # Blank query returns empty cleanly
    blank = await retriever.retrieve(workspace_id=WS_A, query="   ")
    assert blank.hits == []
    assert blank.degraded_branches == []


async def test_hybrid_retriever_degrades_gracefully_on_single_branch_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedder = FakeEmbedder(dim=8)
    vector_store = FakeVectorStore()
    lexical = FakeLexicalIndex()
    lexical.seed(str(WS_A), {str(C1): "ERR_SINGLE_BRANCH recovery rule"})

    async def _fake_active_emb(self: DocumentRepository, workspace_id: UUID):  # type: ignore[no-untyped-def]
        return (embedder.model, "v1", embedder.dim)

    async def _fake_verify(
        self: DocumentRepository, workspace_id: UUID, chunk_ids: list[UUID]
    ) -> list[VerifiedChunkDTO]:
        return [_verified_dto(cid, "ERR_SINGLE_BRANCH recovery rule") for cid in chunk_ids]

    async def _broken_query(*args: object, **kwargs: object) -> list[Hit]:
        raise TransientIngestionError("VECTOR_STORE_UNAVAILABLE", "Chroma timed out")

    monkeypatch.setattr(DocumentRepository, "get_workspace_active_embedding", _fake_active_emb)
    monkeypatch.setattr(DocumentRepository, "verify_active_chunks_with_source", _fake_verify)
    monkeypatch.setattr(vector_store, "query", _broken_query)

    retriever = HybridRetriever(
        session_factory=_dummy_session_factory(),
        embedder=embedder,
        vector_store=vector_store,
        lexical_index=lexical,
    )
    res = await retriever.retrieve(workspace_id=WS_A, query="ERR_SINGLE_BRANCH")
    assert res.degraded_branches == ["dense"]
    assert [h.chunk.id for h in res.hits] == [C1]
    assert res.hits[0].bm25_rank == 1
    assert res.hits[0].dense_rank is None


async def test_hybrid_retriever_degrades_on_bm25_timeout_and_raises_503_on_dual_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedder = FakeEmbedder(dim=8)
    vector_store = FakeVectorStore()
    col = make_collection_name(WS_A, model_id=embedder.model, dim=embedder.dim)
    vec = (await embedder.embed(["dense surviving doc"]))[0]
    await vector_store.upsert(
        str(WS_A),
        [VectorItem(id=str(C2), embedding=vec, metadata={"document_id": str(uuid4())})],
        collection_name=col,
    )

    class _TimeoutLexical:
        async def search(self, workspace_id: str, query: str, top_k: int) -> list[Hit]:
            await asyncio.sleep(0.5)
            return []

        async def invalidate(self, workspace_id: str) -> None:
            return None

    async def _fake_active_emb(self: DocumentRepository, workspace_id: UUID):  # type: ignore[no-untyped-def]
        return (embedder.model, "v1", embedder.dim)

    async def _fake_verify(
        self: DocumentRepository, workspace_id: UUID, chunk_ids: list[UUID]
    ) -> list[VerifiedChunkDTO]:
        return [_verified_dto(cid, "dense surviving doc") for cid in chunk_ids]

    monkeypatch.setattr(DocumentRepository, "get_workspace_active_embedding", _fake_active_emb)
    monkeypatch.setattr(DocumentRepository, "verify_active_chunks_with_source", _fake_verify)

    retriever = HybridRetriever(
        session_factory=_dummy_session_factory(),
        embedder=embedder,
        vector_store=vector_store,
        lexical_index=_TimeoutLexical(),
        branch_timeout_seconds=0.05,
    )
    res = await retriever.retrieve(workspace_id=WS_A, query="dense surviving doc")
    assert res.degraded_branches == ["bm25"]
    assert [h.chunk.id for h in res.hits] == [C2]

    # Now fail BOTH branches -> must raise ServiceUnavailableError (503)
    async def _broken_query(*args: object, **kwargs: object) -> list[Hit]:
        raise RuntimeError("Chroma unreachable")

    monkeypatch.setattr(vector_store, "query", _broken_query)
    with pytest.raises(ServiceUnavailableError) as exc_info:
        await retriever.retrieve(workspace_id=WS_A, query="dense surviving doc")
    assert exc_info.value.code == "RETRIEVAL_UNAVAILABLE"
    assert exc_info.value.status_code == 503
