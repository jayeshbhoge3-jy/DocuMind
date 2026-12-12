"""Workspace PostgreSQL vs ChromaDB reconciliation (PRD §5.5, ADR-004).

Distinguishes intentionally retained active and in-flight re-index collections
from true orphaned vectors and retired collections.
"""

from __future__ import annotations

from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from documind.core.logging import get_logger
from documind.domain.models import ReconciliationReportDTO
from documind.domain.ports import VectorStore
from documind.retrieval.vector_store import make_collection_name
from documind.storage.repositories import JobRepository

logger = get_logger(__name__)


async def reconcile_workspace(
    workspace_id: UUID,
    *,
    session_factory: async_sessionmaker[AsyncSession],
    vector_store: VectorStore,
) -> ReconciliationReportDTO:
    """Compare ChromaDB collections and IDs against PostgreSQL truth for one workspace."""
    async with session_factory() as session:
        repo = JobRepository(session)
        (
            active_pair,
            all_active_ids,
            by_pair,
            retained_pairs,
        ) = await repo.get_workspace_reconciliation_state(workspace_id)

    ws_str = str(workspace_id)
    retained_cols: dict[str, tuple[str, int]] = {
        make_collection_name(workspace_id, model_id=model, dim=dim): (model, dim)
        for model, dim in retained_pairs
    }
    active_col = (
        make_collection_name(workspace_id, model_id=active_pair[0], dim=int(active_pair[1]))
        if active_pair[0] is not None and active_pair[1] is not None
        else ""
    )

    existing_cols = await vector_store.list_workspace_collections(ws_str)

    total_pg_chunks = 0
    total_chroma_vectors = 0
    total_orphans_deleted = 0
    total_missing_requeued = 0
    retired_deleted = 0

    for col_name in existing_cols:
        if col_name not in retained_cols:
            await vector_store.delete_collection(col_name)
            retired_deleted += 1
            logger.info(
                "reconciler_retired_collection_deleted",
                workspace_id=ws_str,
                collection_name=col_name,
            )
            continue

        pair = retained_cols[col_name]
        # While a collection is the workspace's active collection, all active indexed
        # chunks remain served by it (even docs already populated into an in-flight target).
        pg_ids = all_active_ids if col_name == active_col else by_pair.get(pair, set())
        chroma_ids = await vector_store.list_ids(ws_str, collection_name=col_name)

        total_pg_chunks += len(pg_ids)
        total_chroma_vectors += len(chroma_ids)

        orphan_ids = sorted(chroma_ids - pg_ids)
        if orphan_ids:
            await vector_store.delete(ws_str, orphan_ids, collection_name=col_name)
            total_orphans_deleted += len(orphan_ids)

        missing_ids = (by_pair.get(pair, set()) if col_name == active_col else pg_ids) - chroma_ids
        if missing_ids:
            async with session_factory() as session:
                total_missing_requeued += await JobRepository(
                    session
                ).queue_missing_reindex_for_chunks(workspace_id, missing_ids)

    # Also detect active PG chunks whose target collection does not exist yet in Chroma
    for pair, pg_ids in by_pair.items():
        col_name = make_collection_name(workspace_id, model_id=pair[0], dim=pair[1])
        if col_name not in existing_cols and pg_ids:
            total_pg_chunks += len(pg_ids)
            async with session_factory() as session:
                total_missing_requeued += await JobRepository(
                    session
                ).queue_missing_reindex_for_chunks(workspace_id, pg_ids)

    logger.info(
        "reconciliation_completed",
        workspace_id=ws_str,
        active_collection=active_col or "none",
        pg_chunk_count=total_pg_chunks,
        chroma_vector_count=total_chroma_vectors,
        orphans_deleted=total_orphans_deleted,
        missing_documents_requeued=total_missing_requeued,
        retired_collections_deleted=retired_deleted,
    )
    return ReconciliationReportDTO(
        workspace_id=workspace_id,
        collection_name=active_col,
        pg_chunk_count=total_pg_chunks,
        chroma_vector_count=total_chroma_vectors,
        orphans_deleted=total_orphans_deleted,
        missing_documents_requeued=total_missing_requeued,
        retired_collections_deleted=retired_deleted,
    )
