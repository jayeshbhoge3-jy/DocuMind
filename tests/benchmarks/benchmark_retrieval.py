"""505+ document Phase 4 BM25 & Hybrid Retrieval (RRF) benchmark runner.

Runs against isolated `documind_test` PostgreSQL + live ChromaDB 0.5.23 using
FakeEmbedder (zero paid API calls) and cleans up its benchmark Chroma collection.
Usage: python -m tests.benchmarks.benchmark_retrieval --docs 505
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import statistics
import time
import tracemalloc
from datetime import UTC, datetime
from uuid import UUID, uuid4

from alembic import command
from alembic.config import Config
from sqlalchemy import text
from tests.integration.conftest import _get_test_db_url, _recreate_test_database

from documind.core.settings import get_settings
from documind.domain.ports import VectorItem
from documind.ingestion.embedder import build_embedder, make_embedding_model_id
from documind.retrieval.hybrid import HybridRetriever
from documind.retrieval.lexical import BM25LexicalIndex
from documind.retrieval.vector_store import ChromaVectorStore, make_collection_name
from documind.storage.database import close_db, get_session_factory, init_db
from documind.storage.models import ChunkModel, DocumentModel, UserModel, WorkspaceModel


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * pct)))
    return round(ordered[idx], 2)


def _reciprocal_rank(ranked_chunk_ids: list[UUID], expected_chunk_id: UUID) -> float:
    for rank, cid in enumerate(ranked_chunk_ids, start=1):
        if cid == expected_chunk_id:
            return 1.0 / rank
    return 0.0


async def run_benchmark(*, num_docs: int = 505) -> dict[str, object]:
    """Seed `num_docs` active documents + deleted decoys and measure latency, Recall@K, and MRR."""
    test_url = _get_test_db_url()
    db_name = test_url.rsplit("/", 1)[-1]
    assert db_name != "documind", "Benchmark must run against isolated test database"
    os.environ["DATABASE_URL"] = test_url
    get_settings.cache_clear()

    await _recreate_test_database(test_url, db_name)
    cfg = Config("alembic.ini")
    cfg.set_main_option("script_location", "migrations")
    cfg.set_main_option("sqlalchemy.url", test_url)
    cfg.attributes["sqlalchemy.url"] = test_url
    await asyncio.to_thread(command.upgrade, cfg, "head")

    await init_db(test_url)
    settings = get_settings().model_copy(
        update={
            "embedding_provider": "fake",
            "embedding_model": "text-embedding-3-small",
            "embedding_model_version": "v1",
            "embedding_dim": 64,
        }
    )
    embedder = build_embedder(settings)
    model_id = make_embedding_model_id("fake", settings.embedding_model, "v1")
    vector_store = ChromaVectorStore(base_url=settings.chroma_base_url, timeout_seconds=30.0)
    factory = get_session_factory()

    ws_id = uuid4()
    collection_name = make_collection_name(ws_id, model_id=model_id, dim=settings.embedding_dim)
    tracemalloc.start()

    try:
        # 1. Seed workspace + 505 active docs (~1010 chunks) + 5 soft-deleted decoy docs
        labeled_queries: list[tuple[str, str, UUID]] = []
        deleted_queries: list[tuple[str, UUID]] = []
        chunks_to_embed: list[ChunkModel] = []

        async with factory() as s:
            user = UserModel(email=f"retbench_{uuid4().hex[:6]}@example.com", password_hash="h")
            s.add(user)
            await s.flush()

            ws = WorkspaceModel(
                id=ws_id,
                owner_id=user.id,
                name="HybridBench505WS",
                active_embedding_model=model_id,
                active_embedding_version="v1",
                active_embedding_dim=settings.embedding_dim,
                index_version=1,
            )
            s.add(ws)
            await s.flush()

            chunker_ver = f"rc-{settings.chunk_size}-{settings.chunk_overlap}-v1"
            deleted_count = 5

            docs_batch: list[tuple[DocumentModel, int, bool]] = []
            for doc_idx in range(num_docs + deleted_count):
                is_deleted = doc_idx >= num_docs
                doc_id = uuid4()
                doc = DocumentModel(
                    id=doc_id,
                    workspace_id=ws_id,
                    uploader_id=user.id,
                    filename=f"doc_{doc_idx:04d}.pdf",
                    kind="pdf",
                    size_bytes=2048,
                    sha256=hashlib.sha256(f"bench-{doc_idx}".encode()).hexdigest(),
                    storage_key=f"workspaces/{ws_id}/{doc_id}/original",
                    status="deleting" if is_deleted else "indexed",
                    deleted_at=datetime.now(UTC) if is_deleted else None,
                )
                s.add(doc)
                docs_batch.append((doc, doc_idx, is_deleted))

            await s.flush()

            for doc, doc_idx, is_deleted in docs_batch:
                doc_id = doc.id

                for part in range(2):
                    cid = uuid4()
                    if is_deleted and part == 0:
                        del_token = f"DEL-LEAK-{doc_idx:04d}"
                        body = f"Confidential removed section {del_token} for archived audit."
                        deleted_queries.append((del_token, doc_id))
                    elif doc_idx < 15 and part == 0:
                        code = f"ERR-CODE-{doc_idx:03d}"
                        body = (
                            f"Runbook incident {code}: storage throttling policy across cluster "
                            f"segment {doc_idx} requires retry backoff."
                        )
                        labeled_queries.append(("exact_code", code, cid))
                    elif 15 <= doc_idx < 30 and part == 0:
                        phrase = (
                            f"Quarterly retention guideline batch-{doc_idx:03d} governing "
                            f"regional archive compliance."
                        )
                        body = phrase
                        labeled_queries.append(("semantic_phrase", phrase, cid))
                    else:
                        body = (
                            f"Standard enterprise policy segment {doc_idx}-{part} covering "
                            "worker leases, backups, quota limits, and operational monitoring."
                        )

                    ch = ChunkModel(
                        id=cid,
                        document_id=doc_id,
                        workspace_id=ws_id,
                        chunk_index=part,
                        content=body,
                        page=part + 1,
                        heading=f"Section {part + 1}",
                        token_count=len(body.split()),
                        content_hash=hashlib.sha256(body.encode()).hexdigest(),
                        chunker_version=chunker_ver,
                        embedding_model=model_id,
                        embedding_dim=settings.embedding_dim,
                    )
                    s.add(ch)
                    chunks_to_embed.append(ch)

            await s.commit()

        # 2. Embed and upsert all chunks (including deleted decoys so Chroma would return them
        #    if PG verification didn't block them!)
        batch_size = 100
        for start in range(0, len(chunks_to_embed), batch_size):
            batch = chunks_to_embed[start : start + batch_size]
            vectors = await embedder.embed([c.content for c in batch])
            items = [
                VectorItem(
                    id=str(c.id),
                    embedding=vec,
                    metadata={"workspace_id": str(ws_id), "document_id": str(c.document_id)},
                )
                for c, vec in zip(batch, vectors, strict=True)
            ]
            await vector_store.upsert(
                str(ws_id),
                items,
                collection_name=collection_name,
                expected_dim=settings.embedding_dim,
                embedding_model=model_id,
            )

        # 3. Cold BM25 rebuild benchmark
        lexical_index = BM25LexicalIndex(
            session_factory=factory,
            k1=settings.bm25_k1,
            b=settings.bm25_b,
            max_workspaces=settings.bm25_max_workspaces,
        )
        t0 = time.perf_counter()
        _ = await lexical_index.search(str(ws_id), labeled_queries[0][1], top_k=30)
        bm25_cold_rebuild_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        retriever = HybridRetriever(
            session_factory=factory,
            embedder=embedder,
            vector_store=vector_store,
            lexical_index=lexical_index,
            dense_k=settings.dense_k,
            bm25_k=settings.bm25_k,
            rrf_k=settings.rrf_k,
            fused_k=settings.fused_k,
            branch_timeout_seconds=settings.retrieval_branch_timeout_seconds,
        )

        # 4. Measure BM25 warm, Dense, and Hybrid parallel latencies + Recall@K + MRR
        bm25_latencies: list[float] = []
        dense_latencies: list[float] = []
        hybrid_latencies: list[float] = []

        bm25_hits_at_10 = 0
        dense_hits_at_10 = 0
        hybrid_hits_at_10 = 0
        hybrid_hits_at_40 = 0

        bm25_rrs: list[float] = []
        dense_rrs: list[float] = []
        hybrid_rrs: list[float] = []

        for _qkind, query_text, expected_cid in labeled_queries:
            # BM25 warm
            tb = time.perf_counter()
            bm25_res = await lexical_index.search(str(ws_id), query_text, top_k=30)
            bm25_latencies.append((time.perf_counter() - tb) * 1000.0)
            bm25_ids = [UUID(h.chunk_id) for h in bm25_res]
            bm25_rrs.append(_reciprocal_rank(bm25_ids, expected_cid))
            if expected_cid in bm25_ids[:10]:
                bm25_hits_at_10 += 1

            # Dense
            td = time.perf_counter()
            qvec = (await embedder.embed([query_text]))[0]
            dense_res = await vector_store.query(
                str(ws_id), qvec, 30, collection_name=collection_name
            )
            dense_latencies.append((time.perf_counter() - td) * 1000.0)
            dense_ids = [UUID(h.chunk_id) for h in dense_res]
            dense_rrs.append(_reciprocal_rank(dense_ids, expected_cid))
            if expected_cid in dense_ids[:10]:
                dense_hits_at_10 += 1

            # Hybrid parallel (Dense + BM25 + RRF + PG verification)
            th = time.perf_counter()
            hybrid_res = await retriever.retrieve(workspace_id=ws_id, query=query_text)
            hybrid_latencies.append((time.perf_counter() - th) * 1000.0)
            assert hybrid_res.degraded_branches == []
            hybrid_ids = [h.chunk.id for h in hybrid_res.hits]
            hybrid_rrs.append(_reciprocal_rank(hybrid_ids, expected_cid))
            if expected_cid in hybrid_ids[:10]:
                hybrid_hits_at_10 += 1
            if expected_cid in hybrid_ids[:40]:
                hybrid_hits_at_40 += 1

        # 5. Deleted document leak checks
        deleted_leaks = 0
        for del_token, del_doc_id in deleted_queries:
            del_res = await retriever.retrieve(workspace_id=ws_id, query=del_token)
            for h in del_res.hits:
                if h.chunk.document_id == del_doc_id:
                    deleted_leaks += 1

        async with factory() as s:
            active_chunks = int(
                (
                    await s.execute(
                        text(
                            "SELECT count(*) FROM chunks c "
                            "JOIN documents d ON d.id = c.document_id "
                            "WHERE d.workspace_id = :ws AND d.deleted_at IS NULL "
                            "AND d.status = 'indexed'"
                        ),
                        {"ws": str(ws_id)},
                    )
                ).scalar_one()
            )

        _cur, peak = tracemalloc.get_traced_memory()
        n_q = len(labeled_queries)
        return {
            "num_active_docs": num_docs,
            "active_chunks": active_chunks,
            "deleted_decoy_docs": deleted_count,
            "query_count": n_q,
            "bm25_cold_rebuild_ms": bm25_cold_rebuild_ms,
            "bm25_warm_p50_ms": _percentile(bm25_latencies, 0.50),
            "bm25_warm_p95_ms": _percentile(bm25_latencies, 0.95),
            "dense_p50_ms": _percentile(dense_latencies, 0.50),
            "dense_p95_ms": _percentile(dense_latencies, 0.95),
            "hybrid_parallel_p50_ms": _percentile(hybrid_latencies, 0.50),
            "hybrid_parallel_p95_ms": _percentile(hybrid_latencies, 0.95),
            "bm25_recall_at_10": round(bm25_hits_at_10 / n_q, 4),
            "dense_recall_at_10": round(dense_hits_at_10 / n_q, 4),
            "hybrid_recall_at_10": round(hybrid_hits_at_10 / n_q, 4),
            "hybrid_recall_at_40": round(hybrid_hits_at_40 / n_q, 4),
            "bm25_mrr": round(statistics.mean(bm25_rrs), 4),
            "dense_mrr": round(statistics.mean(dense_rrs), 4),
            "hybrid_mrr": round(statistics.mean(hybrid_rrs), 4),
            "deleted_doc_leaks": deleted_leaks,
            "peak_traced_mb": round(peak / (1024 * 1024), 2),
        }
    finally:
        tracemalloc.stop()
        await vector_store.delete_collection(collection_name)
        await vector_store.aclose()
        await close_db()


def main() -> None:
    parser = argparse.ArgumentParser(description="DocuMind Phase 4 hybrid retrieval benchmark")
    parser.add_argument("--docs", type=int, default=505)
    args = parser.parse_args()
    summary = asyncio.run(run_benchmark(num_docs=args.docs))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
