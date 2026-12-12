"""500+ document Phase 3 ingestion, embedding, and ChromaDB benchmark runner.

Runs against an isolated test database (`documind_test`) and dedicated benchmark
Chroma collection so it never modifies development data.
Usage: python -m tests.benchmarks.benchmark_ingestion --docs 505
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
import tracemalloc
from uuid import uuid4

from alembic import command
from alembic.config import Config
from sqlalchemy import text
from tests.doc_builders import build_docx, build_pdf
from tests.integration.conftest import _get_test_db_url, _recreate_test_database

from documind.core.settings import get_settings
from documind.domain.fakes import FakeObjectStore
from documind.ingestion.embedder import build_embedder
from documind.ingestion.pipeline import process_ingestion_job
from documind.retrieval.reconciler import reconcile_workspace
from documind.retrieval.vector_store import ChromaVectorStore, make_collection_name
from documind.storage.database import close_db, get_session_factory, init_db
from documind.storage.models import DocumentModel, IngestionJobModel, UserModel, WorkspaceModel
from documind.storage.repositories import JobRepository


async def run_benchmark(*, num_docs: int = 505, concurrency: int = 4) -> dict[str, object]:
    """Seed and ingest `num_docs` PDF/DOCX documents end-to-end and report telemetry."""
    import os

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
    settings = get_settings()
    settings = settings.model_copy(
        update={
            "embedding_provider": "fake",
            "embedding_model": "text-embedding-3-small",
            "embedding_model_version": "v1",
            "embedding_dim": 64,
        }
    )
    embedder = build_embedder(settings)
    object_store = FakeObjectStore()
    vector_store = ChromaVectorStore(base_url=settings.chroma_base_url, timeout_seconds=30.0)

    factory = get_session_factory()
    tracemalloc.start()
    try:
        async with factory() as s:
            user = UserModel(email=f"bench_{uuid4().hex[:6]}@example.com", password_hash="h")
            s.add(user)
            await s.flush()
            ws = WorkspaceModel(owner_id=user.id, name="Benchmark500WS")
            s.add(ws)
            await s.flush()
            ws_id = ws.id

            # Pre-generate 5 template payloads for realistic multi-page PDF & DOCX variety
            pdf_templates = [
                build_pdf(
                    [
                        f"Policy {k} page 1 quarterly financial metrics and compliance rules. " * 4,
                        f"Policy {k} page 2 operational controls and audit schedule details. " * 4,
                    ]
                )
                for k in range(4)
            ]
            docx_template = build_docx(
                [
                    ("heading1", "Benchmark Policy"),
                    ("p", "Standard operating requirements for distributed worker queues."),
                    ("table", [["Tier", "Limit"], ["Standard", "500 docs"]]),
                ]
            )

            for idx in range(num_docs):
                doc_id = uuid4()
                is_docx = idx % 5 == 0
                raw = docx_template if is_docx else pdf_templates[idx % len(pdf_templates)]
                key = f"workspaces/{ws_id}/{doc_id}/original"
                await object_store.put(
                    key,
                    raw,
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                    if is_docx
                    else "application/pdf",
                )
                s.add(
                    DocumentModel(
                        id=doc_id,
                        workspace_id=ws_id,
                        uploader_id=user.id,
                        kind="docx" if is_docx else "pdf",
                        filename=f"bench_{idx}.{'docx' if is_docx else 'pdf'}",
                        size_bytes=len(raw),
                        sha256=f"{uuid4().hex}{idx:08x}",
                        storage_key=key,
                        status="queued",
                    )
                )
                s.add(IngestionJobModel(document_id=doc_id, kind="ingest", state="queued"))
            await s.commit()

        t0 = time.monotonic()

        async def _worker_loop(worker_idx: int) -> int:
            processed = 0
            wid = f"bench-w-{worker_idx}"
            while True:
                async with factory() as s:
                    job = await JobRepository(s).claim_next_job(wid, 180)
                if job is None:
                    return processed
                await process_ingestion_job(
                    job,
                    worker_id=wid,
                    session_factory=factory,
                    object_store=object_store,
                    settings=settings,
                    embedder=embedder,
                    vector_store=vector_store,
                )
                processed += 1

        counts = await asyncio.gather(*(_worker_loop(i) for i in range(concurrency)))
        ingest_seconds = round(time.monotonic() - t0, 2)
        total_processed = sum(counts)

        # Measure 30 Chroma vector queries (p50/p95)
        col_name = make_collection_name(ws_id, model_id=embedder.model, dim=embedder.dim)
        q_vecs = await embedder.embed(
            [f"quarterly financial compliance policy {i}" for i in range(30)]
        )
        latencies_ms: list[float] = []
        for qv in q_vecs:
            qs = time.monotonic()
            hits = await vector_store.query(str(ws_id), qv, 10, collection_name=col_name)
            assert len(hits) > 0
            latencies_ms.append((time.monotonic() - qs) * 1000)

        latencies_sorted = sorted(latencies_ms)
        p50 = round(statistics.median(latencies_sorted), 2)
        p95 = round(latencies_sorted[int(len(latencies_sorted) * 0.95) - 1], 2)

        report = await reconcile_workspace(
            ws_id, session_factory=factory, vector_store=vector_store
        )
        async with factory() as s:
            indexed_docs = int(
                (
                    await s.execute(
                        text(
                            "SELECT count(*) FROM documents "
                            "WHERE workspace_id = :ws AND status = 'indexed'"
                        ),
                        {"ws": ws_id},
                    )
                ).scalar_one()
            )

        _current, peak_bytes = tracemalloc.get_traced_memory()
        await vector_store.delete_collection(col_name)

        return {
            "documents_requested": num_docs,
            "documents_processed": total_processed,
            "documents_indexed": indexed_docs,
            "chunks_in_pg": report.pg_chunk_count,
            "vectors_in_chroma": report.chroma_vector_count,
            "reconcile_orphans_deleted": report.orphans_deleted,
            "reconcile_missing_requeued": report.missing_documents_requeued,
            "ingest_seconds": ingest_seconds,
            "docs_per_second": round(total_processed / max(ingest_seconds, 0.01), 2),
            "query_p50_ms": p50,
            "query_p95_ms": p95,
            "peak_traced_mb": round(peak_bytes / (1024 * 1024), 2),
        }
    finally:
        tracemalloc.stop()
        await vector_store.aclose()
        await close_db()


def main() -> None:
    parser = argparse.ArgumentParser(description="DocuMind Phase 3 500+ document benchmark")
    parser.add_argument("--docs", type=int, default=505)
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()
    summary = asyncio.run(run_benchmark(num_docs=args.docs, concurrency=args.concurrency))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
