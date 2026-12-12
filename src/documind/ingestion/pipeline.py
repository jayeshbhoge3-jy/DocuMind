"""Worker ingestion pipeline: extract -> chunk -> Tx A -> embed -> Chroma -> Tx B.

Supports ingest, reindex, and delete jobs with lease heartbeat, document-level
advisory serialization against concurrent deletes, and deterministic failure handling.
"""

from __future__ import annotations

import asyncio
import contextlib
import random
import time
from collections.abc import Awaitable, Callable
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from documind.core.errors import (
    DocumentDeletedDuringIngestionError,
    LeaseLostError,
    PermanentIngestionError,
    TransientIngestionError,
)
from documind.core.logging import get_logger
from documind.core.settings import Settings
from documind.domain.models import ChunkDraft, ExtractedSection, IngestionJobDTO
from documind.domain.ports import Embedder, ObjectStore, VectorItem, VectorStore
from documind.ingestion.chunker import chunk_sections, make_chunker_version
from documind.ingestion.embedder import build_embedder, validate_vectors
from documind.ingestion.extractors import extract_docx, extract_pdf
from documind.observability import (
    NOOP_SPAN,
    NOOP_TRACER,
    ObservabilityTracer,
    ObservationSpan,
    build_ingestion_tracer,
)
from documind.retrieval.vector_store import build_vector_store, make_collection_name
from documind.storage.repositories import JobRepository, document_advisory_lock

logger = get_logger(__name__)

PipelineHook = Callable[[str, UUID], Awaitable[None]]


def compute_backoff_seconds(attempts: int, base_seconds: int = 10) -> float:
    """Compute exponential backoff with bounded jitter."""
    exponent = max(attempts - 1, 0)
    base = float(base_seconds * (2**exponent))
    jitter = random.uniform(0.0, max(base_seconds * 0.25, 0.5))
    return base + jitter


async def _heartbeat_loop(
    *,
    job_id: str,
    worker_id: str,
    session_factory: async_sessionmaker[AsyncSession],
    lease_seconds: int,
    interval_seconds: int,
    stop_event: asyncio.Event,
    work_task: asyncio.Task[None],
) -> None:
    """Periodically renew job lease; cancel work_task on lease loss or concurrent deletion."""
    job_uuid = UUID(job_id)
    while not stop_event.is_set():
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=float(interval_seconds))
            break
        except TimeoutError:
            pass

        try:
            async with session_factory() as session:
                renewed = await JobRepository(session).renew_lease(
                    job_uuid, worker_id, lease_seconds
                )
        except Exception as exc:
            logger.warning(
                "worker_heartbeat_error",
                job_id=job_id,
                worker_id=worker_id,
                error=type(exc).__name__,
            )
            continue

        if not renewed:
            logger.warning("worker_lease_lost_heartbeat", job_id=job_id, worker_id=worker_id)
            work_task.cancel()
            break


async def _embed_chunks(embedder: Embedder, chunks: list[ChunkDraft]) -> list[list[float]]:
    texts = [c.content for c in chunks]
    raw_vectors = await embedder.embed(texts)
    return validate_vectors(
        raw_vectors,
        expected_count=len(chunks),
        expected_dim=embedder.dim,
    )


def _to_vector_items(
    chunks: list[ChunkDraft],
    vectors: list[list[float]],
    *,
    embedding_model: str,
    embedding_dim: int,
) -> list[VectorItem]:
    items: list[VectorItem] = []
    for chunk, vec in zip(chunks, vectors, strict=True):
        meta: dict[str, object] = {
            "workspace_id": str(chunk.workspace_id),
            "document_id": str(chunk.document_id),
            "chunk_index": chunk.chunk_index,
            "chunker_version": chunk.chunker_version,
            "embedding_model": embedding_model,
            "embedding_dim": embedding_dim,
        }
        if chunk.page is not None:
            meta["page"] = chunk.page
        if chunk.heading is not None:
            meta["heading"] = chunk.heading
        items.append(VectorItem(id=str(chunk.id), embedding=vec, metadata=meta))
    return items


async def _extract_and_chunk(
    *,
    doc_id: UUID,
    workspace_id: UUID,
    kind: str,
    storage_key: str,
    job_id: UUID,
    worker_id: str,
    session_factory: async_sessionmaker[AsyncSession],
    object_store: ObjectStore,
    settings: Settings,
    stage_ref: list[str],
    tracer: ObservabilityTracer = NOOP_TRACER,
) -> tuple[list[ChunkDraft], float, float]:
    with tracer.start_span(
        name="ingestion.extract",
        metadata={
            "document_id": str(doc_id),
            "workspace_id": str(workspace_id),
            "job_id": str(job_id),
            "kind": kind,
        },
    ) as extract_span:
        extract_started = time.perf_counter()
        try:
            async with session_factory() as session:
                stage_ref[0] = "extract"
                await JobRepository(session).update_stage(job_id, worker_id, doc_id, "extract")

            try:
                raw_bytes = await object_store.get(storage_key)
            except Exception as exc:
                raise TransientIngestionError(
                    "STORAGE_FETCH_FAILED",
                    "Temporary error downloading document from object storage.",
                ) from exc

            sections: list[ExtractedSection]
            if kind == "pdf":
                sections = await asyncio.to_thread(
                    extract_pdf,
                    raw_bytes,
                    max_pages=settings.max_pdf_pages,
                )
            elif kind == "docx":
                sections = await asyncio.to_thread(extract_docx, raw_bytes)
            else:
                raise PermanentIngestionError("UNSUPPORTED_FILE_TYPE", f"Unsupported kind: {kind}")
            extract_ms = round((time.perf_counter() - extract_started) * 1000.0, 2)
            extract_span.update(metadata={"extract_ms": extract_ms})
        except Exception as exc:
            extract_span.update(
                level="ERROR",
                status_message=getattr(exc, "error_code", type(exc).__name__),
                metadata={
                    "error_code": getattr(exc, "error_code", "EXTRACTION_ERROR"),
                    "error_type": type(exc).__name__,
                    "extract_ms": round((time.perf_counter() - extract_started) * 1000.0, 2),
                },
            )
            raise

    with tracer.start_span(
        name="ingestion.chunk",
        metadata={
            "document_id": str(doc_id),
            "workspace_id": str(workspace_id),
            "job_id": str(job_id),
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
        },
    ) as chunk_span:
        chunk_started = time.perf_counter()
        try:
            async with session_factory() as session:
                stage_ref[0] = "chunk"
                await JobRepository(session).update_stage(job_id, worker_id, doc_id, "chunk")

            chunks: list[ChunkDraft] = await asyncio.to_thread(
                chunk_sections,
                doc_id,
                workspace_id,
                sections,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )
            chunk_ms = round((time.perf_counter() - chunk_started) * 1000.0, 2)
            if not chunks:
                raise PermanentIngestionError("NO_CHUNKS", "No indexable text chunks produced.")
            chunk_span.update(
                metadata={
                    "chunk_count": len(chunks),
                    "chunker_version": chunks[0].chunker_version,
                    "chunk_ms": chunk_ms,
                }
            )
        except Exception as exc:
            chunk_span.update(
                level="ERROR",
                status_message=getattr(exc, "error_code", type(exc).__name__),
                metadata={
                    "error_code": getattr(exc, "error_code", "CHUNKING_ERROR"),
                    "error_type": type(exc).__name__,
                    "chunk_ms": round((time.perf_counter() - chunk_started) * 1000.0, 2),
                },
            )
            raise
    return chunks, extract_ms, chunk_ms


async def _execute_ingest_steps(
    job: IngestionJobDTO,
    *,
    worker_id: str,
    session_factory: async_sessionmaker[AsyncSession],
    object_store: ObjectStore,
    embedder: Embedder,
    vector_store: VectorStore,
    settings: Settings,
    stage_ref: list[str],
    on_hook: PipelineHook | None = None,
    tracer: ObservabilityTracer = NOOP_TRACER,
    root_span: ObservationSpan = NOOP_SPAN,
) -> None:
    total_started = time.perf_counter()
    async with session_factory() as session:
        doc = await JobRepository(session).get_document_for_job(job.document_id)
        if doc is None or doc.deleted_at is not None or doc.status in ("deleting", "deleted"):
            await JobRepository(session).mark_aborted_deleted(job.id, worker_id, stage="extract")
            root_span.update(metadata={"status": "skipped", "stage": "extract"})
            logger.info("ingestion_skipped_deleted", document_id=str(job.document_id))
            return

    root_span.update(metadata={"workspace_id": str(doc.workspace_id)})
    chunks, extract_ms, chunk_ms = await _extract_and_chunk(
        doc_id=doc.id,
        workspace_id=doc.workspace_id,
        kind=doc.kind,
        storage_key=doc.storage_key,
        job_id=job.id,
        worker_id=worker_id,
        session_factory=session_factory,
        object_store=object_store,
        settings=settings,
        stage_ref=stage_ref,
        tracer=tracer,
    )
    root_span.update(
        metadata={
            "chunk_count": len(chunks),
            "chunker_version": chunks[0].chunker_version,
            "extract_ms": extract_ms,
            "chunk_ms": chunk_ms,
        }
    )

    # Mandatory Order Step 2 & 3: Tx A commits status='processing' and new chunk metadata
    # BEFORE deleting stale Chroma vectors.
    with tracer.start_span(
        name="ingestion.embed",
        metadata={
            "document_id": str(doc.id),
            "workspace_id": str(doc.workspace_id),
            "job_id": str(job.id),
            "chunk_count": len(chunks),
            "embedding_provider": settings.embedding_provider,
            "embedding_model": embedder.model,
            "embedding_dim": embedder.dim,
        },
    ) as embed_span:
        embed_started = time.perf_counter()
        try:
            async with session_factory() as session:
                stage_ref[0] = "embed"
                await JobRepository(session).persist_chunks_processing(
                    job.id, worker_id, doc.id, chunks, next_stage="embed"
                )

            # Step 5a: Generate and validate embeddings before entering the document vector lock
            vectors = await _embed_chunks(embedder, chunks)
            embed_ms = round((time.perf_counter() - embed_started) * 1000.0, 2)
            embed_span.update(metadata={"embed_ms": embed_ms})
        except Exception as exc:
            embed_span.update(
                level="ERROR",
                status_message=getattr(exc, "error_code", type(exc).__name__),
                metadata={
                    "error_code": getattr(exc, "error_code", "EMBEDDING_ERROR"),
                    "error_type": type(exc).__name__,
                    "embed_ms": round((time.perf_counter() - embed_started) * 1000.0, 2),
                },
            )
            raise

    items = _to_vector_items(
        chunks,
        vectors,
        embedding_model=embedder.model,
        embedding_dim=embedder.dim,
    )
    collection_name = make_collection_name(
        doc.workspace_id, model_id=embedder.model, dim=embedder.dim
    )

    # Step 4 & 5b: Serialized under per-document PG advisory lock
    with tracer.start_span(
        name="ingestion.index",
        metadata={
            "document_id": str(doc.id),
            "workspace_id": str(doc.workspace_id),
            "job_id": str(job.id),
            "chunk_count": len(chunks),
            "embedding_model": embedder.model,
            "embedding_dim": embedder.dim,
        },
    ) as index_span:
        index_started = time.perf_counter()
        try:
            async with document_advisory_lock(session_factory, doc.id):
                async with session_factory() as session:
                    stage_ref[0] = "index"
                    await JobRepository(session).assert_job_and_doc_active(
                        job.id, worker_id, doc.id, stage="index"
                    )

                await vector_store.delete_document_vectors(str(doc.workspace_id), str(doc.id))
                if on_hook is not None:
                    await on_hook("before_upsert", doc.id)

                # Re-verify lease + non-deleted doc right before Chroma upsert
                async with session_factory() as session:
                    await JobRepository(session).assert_job_and_doc_active(
                        job.id, worker_id, doc.id
                    )

                await vector_store.upsert(
                    str(doc.workspace_id),
                    items,
                    collection_name=collection_name,
                    expected_dim=embedder.dim,
                    embedding_model=embedder.model,
                )
                if on_hook is not None:
                    await on_hook("after_upsert", doc.id)

            # Step 6 & 7: Tx B verifies lease + non-deleted state, marks indexed, bumps version
            try:
                async with session_factory() as session:
                    new_version = await JobRepository(session).finalize_document_indexed(
                        job.id,
                        worker_id,
                        doc.id,
                        embedding_model=embedder.model,
                        embedding_version=settings.embedding_model_version,
                        embedding_dim=embedder.dim,
                    )
            except DocumentDeletedDuringIngestionError:
                async with document_advisory_lock(session_factory, doc.id):
                    await vector_store.delete_document_vectors(str(doc.workspace_id), str(doc.id))
                index_span.update(
                    metadata={
                        "status": "aborted",
                        "abort_reason": "deleted_during_ingestion",
                        "deleted_old_vectors": True,
                        "index_ms": round((time.perf_counter() - index_started) * 1000.0, 2),
                    }
                )
                raise
            index_ms = round((time.perf_counter() - index_started) * 1000.0, 2)
            index_span.update(
                metadata={
                    "index_version": new_version,
                    "deleted_old_vectors": True,
                    "index_ms": index_ms,
                }
            )
        except DocumentDeletedDuringIngestionError:
            raise
        except Exception as exc:
            index_span.update(
                level="ERROR",
                status_message=getattr(exc, "error_code", type(exc).__name__),
                metadata={
                    "error_code": getattr(exc, "error_code", "INDEXING_ERROR"),
                    "error_type": type(exc).__name__,
                    "index_ms": round((time.perf_counter() - index_started) * 1000.0, 2),
                },
            )
            raise

    total_ms = round((time.perf_counter() - total_started) * 1000.0, 2)
    root_span.update(
        metadata={
            "workspace_id": str(doc.workspace_id),
            "status": "completed",
            "chunk_count": len(chunks),
            "index_version": new_version,
            "extract_ms": extract_ms,
            "chunk_ms": chunk_ms,
            "embed_ms": embed_ms,
            "index_ms": index_ms,
            "total_ms": total_ms,
        }
    )

    logger.info(
        "ingestion_succeeded",
        document_id=str(doc.id),
        workspace_id=str(doc.workspace_id),
        job_id=str(job.id),
        chunk_count=len(chunks),
        embedding_model=embedder.model,
        embedding_dim=embedder.dim,
        index_version=new_version,
        extract_ms=extract_ms,
        chunk_ms=chunk_ms,
        embed_ms=embed_ms,
        index_ms=index_ms,
        total_ms=total_ms,
    )


async def _execute_reindex_steps(
    job: IngestionJobDTO,
    *,
    worker_id: str,
    session_factory: async_sessionmaker[AsyncSession],
    object_store: ObjectStore,
    embedder: Embedder,
    vector_store: VectorStore,
    settings: Settings,
    stage_ref: list[str],
    on_hook: PipelineHook | None = None,
    tracer: ObservabilityTracer = NOOP_TRACER,
    root_span: ObservationSpan = NOOP_SPAN,
) -> None:
    total_started = time.perf_counter()
    async with session_factory() as session:
        repo = JobRepository(session)
        doc = await repo.get_document_for_job(job.document_id)
        if doc is None or doc.deleted_at is not None or doc.status in ("deleting", "deleted"):
            await repo.mark_aborted_deleted(job.id, worker_id, stage="reindex")
            root_span.update(metadata={"status": "skipped", "stage": "reindex"})
            logger.info("reindex_skipped_deleted", document_id=str(job.document_id))
            return
        existing_chunks = await repo.get_chunks_for_document(doc.id)

    root_span.update(metadata={"workspace_id": str(doc.workspace_id)})
    target_chunker = make_chunker_version(settings.chunk_size, settings.chunk_overlap)
    rechunked: list[ChunkDraft] | None = None
    extract_ms = 0.0
    chunk_ms = 0.0
    needs_rechunk = not existing_chunks or existing_chunks[0].chunker_version != target_chunker
    if needs_rechunk:
        chunks, extract_ms, chunk_ms = await _extract_and_chunk(
            doc_id=doc.id,
            workspace_id=doc.workspace_id,
            kind=doc.kind,
            storage_key=doc.storage_key,
            job_id=job.id,
            worker_id=worker_id,
            session_factory=session_factory,
            object_store=object_store,
            settings=settings,
            stage_ref=stage_ref,
            tracer=tracer,
        )
        rechunked = chunks
    else:
        chunks = existing_chunks

    with tracer.start_span(
        name="ingestion.embed",
        metadata={
            "document_id": str(doc.id),
            "workspace_id": str(doc.workspace_id),
            "job_id": str(job.id),
            "chunk_count": len(chunks),
            "rechunked": needs_rechunk,
            "embedding_provider": settings.embedding_provider,
            "embedding_model": embedder.model,
            "embedding_dim": embedder.dim,
        },
    ) as embed_span:
        embed_started = time.perf_counter()
        try:
            async with session_factory() as session:
                stage_ref[0] = "embed"
                if needs_rechunk:
                    await JobRepository(session).persist_chunks_processing(
                        job.id, worker_id, doc.id, chunks, next_stage="embed"
                    )
                else:
                    await JobRepository(session).assert_job_and_doc_active(
                        job.id, worker_id, doc.id, stage="embed"
                    )
            vectors = await _embed_chunks(embedder, chunks)
            embed_ms = round((time.perf_counter() - embed_started) * 1000.0, 2)
            embed_span.update(metadata={"embed_ms": embed_ms})
        except Exception as exc:
            embed_span.update(
                level="ERROR",
                status_message=getattr(exc, "error_code", type(exc).__name__),
                metadata={
                    "error_code": getattr(exc, "error_code", "EMBEDDING_ERROR"),
                    "error_type": type(exc).__name__,
                    "embed_ms": round((time.perf_counter() - embed_started) * 1000.0, 2),
                },
            )
            raise

    items = _to_vector_items(
        chunks,
        vectors,
        embedding_model=embedder.model,
        embedding_dim=embedder.dim,
    )
    target_col = make_collection_name(doc.workspace_id, model_id=embedder.model, dim=embedder.dim)

    # Populate ONLY into the new collection; never delete the old active collection here!
    with tracer.start_span(
        name="ingestion.index",
        metadata={
            "document_id": str(doc.id),
            "workspace_id": str(doc.workspace_id),
            "job_id": str(job.id),
            "chunk_count": len(chunks),
            "rechunked": rechunked is not None,
            "embedding_model": embedder.model,
            "embedding_dim": embedder.dim,
        },
    ) as index_span:
        index_started = time.perf_counter()
        try:
            async with document_advisory_lock(session_factory, doc.id):
                async with session_factory() as session:
                    stage_ref[0] = "index"
                    await JobRepository(session).assert_job_and_doc_active(
                        job.id, worker_id, doc.id, stage="index"
                    )

                if rechunked is not None:
                    await vector_store.delete_document_vectors(
                        str(doc.workspace_id), str(doc.id), collection_name=target_col
                    )
                if on_hook is not None:
                    await on_hook("before_upsert", doc.id)

                async with session_factory() as session:
                    await JobRepository(session).assert_job_and_doc_active(
                        job.id, worker_id, doc.id
                    )

                await vector_store.upsert(
                    str(doc.workspace_id),
                    items,
                    collection_name=target_col,
                    expected_dim=embedder.dim,
                    embedding_model=embedder.model,
                )
                if on_hook is not None:
                    await on_hook("after_upsert", doc.id)

            try:
                async with session_factory() as session:
                    await JobRepository(session).finalize_reindex_document(
                        job.id,
                        worker_id,
                        doc.id,
                        embedding_model=embedder.model,
                        embedding_dim=embedder.dim,
                        rechunked_chunks=rechunked,
                    )
            except DocumentDeletedDuringIngestionError:
                async with document_advisory_lock(session_factory, doc.id):
                    await vector_store.delete_document_vectors(
                        str(doc.workspace_id), str(doc.id), collection_name=target_col
                    )
                index_span.update(
                    metadata={
                        "status": "aborted",
                        "abort_reason": "deleted_during_ingestion",
                        "deleted_old_vectors": True,
                        "index_ms": round((time.perf_counter() - index_started) * 1000.0, 2),
                    }
                )
                raise

            # Check whether all active documents in workspace now match target; activate if verified
            chroma_count = await vector_store.count(
                str(doc.workspace_id), collection_name=target_col
            )
            async with session_factory() as session:
                activated, old_model, old_dim = await JobRepository(
                    session
                ).try_activate_workspace_embedding(
                    doc.workspace_id,
                    target_model=embedder.model,
                    target_version=settings.embedding_model_version,
                    target_dim=embedder.dim,
                    verified_chroma_count=chroma_count,
                )

            retired_old_col = False
            if activated and old_model and old_dim is not None:
                old_col = make_collection_name(
                    doc.workspace_id, model_id=old_model, dim=int(old_dim)
                )
                if old_col != target_col:
                    await vector_store.delete_collection(old_col)
                    retired_old_col = True
                    logger.info(
                        "reindex_old_collection_retired",
                        workspace_id=str(doc.workspace_id),
                        old_collection=old_col,
                        new_collection=target_col,
                    )
            index_ms = round((time.perf_counter() - index_started) * 1000.0, 2)
            index_span.update(
                metadata={
                    "workspace_activated": activated,
                    "deleted_old_vectors": retired_old_col,
                    "index_ms": index_ms,
                }
            )
        except DocumentDeletedDuringIngestionError:
            raise
        except Exception as exc:
            index_span.update(
                level="ERROR",
                status_message=getattr(exc, "error_code", type(exc).__name__),
                metadata={
                    "error_code": getattr(exc, "error_code", "INDEXING_ERROR"),
                    "error_type": type(exc).__name__,
                    "index_ms": round((time.perf_counter() - index_started) * 1000.0, 2),
                },
            )
            raise

    total_ms = round((time.perf_counter() - total_started) * 1000.0, 2)
    root_span.update(
        metadata={
            "workspace_id": str(doc.workspace_id),
            "status": "completed",
            "rechunked": rechunked is not None,
            "chunk_count": len(chunks),
            "workspace_activated": activated,
            "deleted_old_vectors": retired_old_col,
            "extract_ms": extract_ms,
            "chunk_ms": chunk_ms,
            "embed_ms": embed_ms,
            "index_ms": index_ms,
            "total_ms": total_ms,
        }
    )

    logger.info(
        "reindex_document_succeeded",
        document_id=str(doc.id),
        workspace_id=str(doc.workspace_id),
        job_id=str(job.id),
        workspace_activated=activated,
        extract_ms=extract_ms,
        chunk_ms=chunk_ms,
        embed_ms=embed_ms,
        index_ms=index_ms,
        total_ms=total_ms,
    )


async def _execute_delete_steps(
    job: IngestionJobDTO,
    *,
    worker_id: str,
    session_factory: async_sessionmaker[AsyncSession],
    object_store: ObjectStore,
    vector_store: VectorStore,
    stage_ref: list[str],
    on_hook: PipelineHook | None = None,
    tracer: ObservabilityTracer = NOOP_TRACER,
    root_span: ObservationSpan = NOOP_SPAN,
) -> None:
    stage_ref[0] = "delete"
    with tracer.start_span(
        name="ingestion.delete",
        metadata={
            "document_id": str(job.document_id),
            "job_id": str(job.id),
        },
    ) as delete_span:
        delete_started = time.perf_counter()
        workspace_str: str | None = None
        deleted_vectors = False
        try:
            async with document_advisory_lock(session_factory, job.document_id):
                async with session_factory() as session:
                    repo = JobRepository(session)
                    doc = await repo.get_document_for_job(job.document_id)
                    variants = await repo.get_document_chunk_variants(job.document_id)

                if on_hook is not None:
                    await on_hook("before_delete_vectors", job.document_id)

                if doc is not None:
                    workspace_str = str(doc.workspace_id)
                    doc_str = str(doc.id)
                    await vector_store.delete_document_vectors(workspace_str, doc_str)
                    for model_id, dim in variants:
                        col_name = make_collection_name(
                            doc.workspace_id, model_id=model_id, dim=dim
                        )
                        await vector_store.delete_document_vectors(
                            workspace_str, doc_str, collection_name=col_name
                        )
                    with contextlib.suppress(FileNotFoundError):
                        await object_store.delete(doc.storage_key)
                    deleted_vectors = True

                async with session_factory() as session:
                    await JobRepository(session).complete_document_deleted(
                        job.id, worker_id, job.document_id
                    )
            delete_ms = round((time.perf_counter() - delete_started) * 1000.0, 2)
            delete_span.update(
                metadata={
                    "workspace_id": workspace_str,
                    "deleted_old_vectors": deleted_vectors,
                    "delete_ms": delete_ms,
                }
            )
            root_span.update(
                metadata={
                    "workspace_id": workspace_str,
                    "status": "completed",
                    "deleted_old_vectors": deleted_vectors,
                    "delete_ms": delete_ms,
                    "total_ms": delete_ms,
                }
            )
        except Exception as exc:
            delete_span.update(
                level="ERROR",
                status_message=getattr(exc, "error_code", type(exc).__name__),
                metadata={
                    "workspace_id": workspace_str,
                    "error_code": getattr(exc, "error_code", "DELETE_ERROR"),
                    "error_type": type(exc).__name__,
                    "delete_ms": round((time.perf_counter() - delete_started) * 1000.0, 2),
                },
            )
            raise

    logger.info(
        "document_deleted_cleanup_complete",
        document_id=str(job.document_id),
        job_id=str(job.id),
    )


async def _run_job_by_kind(
    job: IngestionJobDTO,
    *,
    worker_id: str,
    session_factory: async_sessionmaker[AsyncSession],
    object_store: ObjectStore,
    embedder: Embedder,
    vector_store: VectorStore,
    settings: Settings,
    stage_ref: list[str],
    on_hook: PipelineHook | None = None,
    tracer: ObservabilityTracer = NOOP_TRACER,
    root_span: ObservationSpan = NOOP_SPAN,
) -> None:
    if job.kind == "delete":
        await _execute_delete_steps(
            job,
            worker_id=worker_id,
            session_factory=session_factory,
            object_store=object_store,
            vector_store=vector_store,
            stage_ref=stage_ref,
            on_hook=on_hook,
            tracer=tracer,
            root_span=root_span,
        )
    elif job.kind == "reindex":
        await _execute_reindex_steps(
            job,
            worker_id=worker_id,
            session_factory=session_factory,
            object_store=object_store,
            embedder=embedder,
            vector_store=vector_store,
            settings=settings,
            stage_ref=stage_ref,
            on_hook=on_hook,
            tracer=tracer,
            root_span=root_span,
        )
    else:
        await _execute_ingest_steps(
            job,
            worker_id=worker_id,
            session_factory=session_factory,
            object_store=object_store,
            embedder=embedder,
            vector_store=vector_store,
            settings=settings,
            stage_ref=stage_ref,
            on_hook=on_hook,
            tracer=tracer,
            root_span=root_span,
        )


async def process_ingestion_job(
    job: IngestionJobDTO,
    *,
    worker_id: str,
    session_factory: async_sessionmaker[AsyncSession],
    object_store: ObjectStore,
    settings: Settings,
    embedder: Embedder | None = None,
    vector_store: VectorStore | None = None,
    on_hook: PipelineHook | None = None,
    tracer: ObservabilityTracer | None = None,
) -> None:
    """Execute one claimed ingestion, reindex, or delete job with lease heartbeat."""
    job_started = time.perf_counter()
    stage_ref = [job.kind if job.kind == "delete" else "extract"]
    owns_vector_store = vector_store is None
    active_embedder = embedder or build_embedder(settings)
    active_vector_store: VectorStore = (
        vector_store if vector_store is not None else build_vector_store(settings)
    )

    owns_tracer = False
    if not settings.langfuse_ingestion_is_active:
        active_tracer: ObservabilityTracer = NOOP_TRACER
    elif tracer is not None:
        active_tracer = tracer
    else:
        active_tracer = build_ingestion_tracer(settings)
        owns_tracer = True

    trace_id = str(uuid4())
    root_meta: dict[str, Any] = {
        "job_id": str(job.id),
        "document_id": str(job.document_id),
        "job_kind": job.kind,
        "attempts": job.attempts,
        "max_attempts": job.max_attempts,
        "embedding_provider": settings.embedding_provider,
        "embedding_model": active_embedder.model,
        "embedding_dim": active_embedder.dim,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
    }

    try:
        with active_tracer.start_trace(
            name=f"ingestion.{job.kind}",
            trace_id=trace_id,
            metadata=root_meta,
        ) as root_span:
            stop_heartbeat = asyncio.Event()
            work_task = asyncio.create_task(
                _run_job_by_kind(
                    job,
                    worker_id=worker_id,
                    session_factory=session_factory,
                    object_store=object_store,
                    embedder=active_embedder,
                    vector_store=active_vector_store,
                    settings=settings,
                    stage_ref=stage_ref,
                    on_hook=on_hook,
                    tracer=active_tracer,
                    root_span=root_span,
                )
            )
            heartbeat_task = asyncio.create_task(
                _heartbeat_loop(
                    job_id=str(job.id),
                    worker_id=worker_id,
                    session_factory=session_factory,
                    lease_seconds=settings.worker_lease_seconds,
                    interval_seconds=settings.worker_heartbeat_seconds,
                    stop_event=stop_heartbeat,
                    work_task=work_task,
                )
            )

            try:
                await work_task
            except asyncio.CancelledError:
                total_ms = round((time.perf_counter() - job_started) * 1000.0, 2)
                root_span.update(
                    level="WARNING",
                    status_message="cancelled",
                    metadata={
                        "status": "aborted",
                        "abort_reason": "cancelled",
                        "stage": stage_ref[0],
                        "total_ms": total_ms,
                    },
                )
                logger.warning("worker_job_cancelled", job_id=str(job.id), worker_id=worker_id)
                with contextlib.suppress(LeaseLostError, Exception):
                    async with session_factory() as session:
                        await JobRepository(session).mark_aborted_deleted(
                            job.id, worker_id, stage=stage_ref[0]
                        )
            except DocumentDeletedDuringIngestionError:
                total_ms = round((time.perf_counter() - job_started) * 1000.0, 2)
                root_span.update(
                    status_message="deleted_during_ingestion",
                    metadata={
                        "status": "aborted",
                        "abort_reason": "deleted_during_ingestion",
                        "stage": stage_ref[0],
                        "total_ms": total_ms,
                    },
                )
                logger.info(
                    "worker_aborted_deleted_doc", job_id=str(job.id), doc_id=str(job.document_id)
                )
                with contextlib.suppress(LeaseLostError):
                    async with session_factory() as session:
                        await JobRepository(session).mark_aborted_deleted(
                            job.id, worker_id, stage=stage_ref[0]
                        )
            except LeaseLostError:
                total_ms = round((time.perf_counter() - job_started) * 1000.0, 2)
                root_span.update(
                    level="WARNING",
                    status_message="lease_lost",
                    metadata={
                        "status": "aborted",
                        "abort_reason": "lease_lost",
                        "stage": stage_ref[0],
                        "total_ms": total_ms,
                    },
                )
                logger.warning("worker_lease_lost", job_id=str(job.id), worker_id=worker_id)
            except PermanentIngestionError as exc:
                total_ms = round((time.perf_counter() - job_started) * 1000.0, 2)
                root_span.update(
                    level="ERROR",
                    status_message=exc.error_code,
                    metadata={
                        "status": "error",
                        "error_code": exc.error_code,
                        "error_type": type(exc).__name__,
                        "stage": stage_ref[0],
                        "total_ms": total_ms,
                    },
                )
                logger.warning(
                    "ingestion_failed_permanent",
                    document_id=str(job.document_id),
                    job_id=str(job.id),
                    stage=stage_ref[0],
                    error_code=exc.error_code,
                    total_ms=total_ms,
                )
                with contextlib.suppress(LeaseLostError):
                    async with session_factory() as session:
                        await JobRepository(session).mark_failed_permanent(
                            job.id,
                            worker_id,
                            job.document_id,
                            stage=stage_ref[0],
                            error_code=exc.error_code,
                            error_detail=exc.detail,
                        )
            except (TransientIngestionError, Exception) as exc:
                total_ms = round((time.perf_counter() - job_started) * 1000.0, 2)
                error_code = (
                    exc.error_code
                    if isinstance(exc, TransientIngestionError)
                    else "INGESTION_ERROR"
                )
                detail = (
                    exc.detail if isinstance(exc, TransientIngestionError) else type(exc).__name__
                )
                delay = compute_backoff_seconds(job.attempts, settings.worker_retry_base_seconds)
                logger.warning(
                    "ingestion_transient_failure",
                    document_id=str(job.document_id),
                    job_id=str(job.id),
                    stage=stage_ref[0],
                    error_code=error_code,
                    attempts=job.attempts,
                    delay_seconds=round(delay, 2),
                    total_ms=total_ms,
                )
                outcome: str | None = None
                with contextlib.suppress(LeaseLostError):
                    async with session_factory() as session:
                        outcome = await JobRepository(session).schedule_retry_or_dead(
                            job.id,
                            worker_id,
                            job.document_id,
                            stage=stage_ref[0],
                            error_code=error_code,
                            error_detail=detail,
                            delay_seconds=delay,
                        )
                        if outcome == "dead":
                            logger.error(
                                "ingestion_job_dead",
                                document_id=str(job.document_id),
                                job_id=str(job.id),
                                kind=job.kind,
                                stage=stage_ref[0],
                                error_code=error_code,
                                attempts=job.attempts,
                                max_attempts=job.max_attempts,
                                total_ms=total_ms,
                            )
                root_span.update(
                    level="ERROR",
                    status_message=error_code,
                    metadata={
                        "status": (
                            "dead"
                            if outcome == "dead"
                            else "lease_lost"
                            if outcome is None
                            else "retried"
                        ),
                        "error_code": error_code,
                        "error_type": type(exc).__name__,
                        "stage": stage_ref[0],
                        "attempts": job.attempts,
                        "max_attempts": job.max_attempts,
                        "total_ms": total_ms,
                    },
                )
            finally:
                stop_heartbeat.set()
                heartbeat_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await heartbeat_task
    finally:
        if owns_tracer:
            with contextlib.suppress(Exception):
                await active_tracer.aclose()
        if owns_vector_store and hasattr(active_vector_store, "aclose"):
            await active_vector_store.aclose()
