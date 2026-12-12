"""SQLAlchemy repositories for PostgreSQL data access.

Every workspace-scoped method requires workspace_id and/or user_id as an explicit
typed argument so omitting tenant isolation fails type-checking (PRD §10.2).
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import UUID

from sqlalchemy import delete, func, or_, select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from documind.core.errors import (
    ConflictError,
    DocumentDeletedDuringIngestionError,
    LeaseLostError,
    NotFoundError,
)
from documind.domain.models import (
    ChunkDraft,
    DocumentDTO,
    IngestionJobDTO,
    UserAuthDTO,
    UserDTO,
    VerifiedChunkDTO,
    WorkspaceDTO,
)
from documind.storage.models import (
    ChunkModel,
    DocumentModel,
    IngestionJobModel,
    MembershipModel,
    UserModel,
    WorkspaceModel,
)


def _to_user_dto(row: UserModel) -> UserDTO:
    return UserDTO(
        id=row.id,
        email=row.email,
        status=row.status,
        created_at=row.created_at,
    )


def _to_user_auth_dto(row: UserModel) -> UserAuthDTO:
    return UserAuthDTO(
        id=row.id,
        email=row.email,
        password_hash=row.password_hash,
        status=row.status,
        created_at=row.created_at,
    )


class UserRepository:
    """Data access for user accounts."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_by_id(self, user_id: UUID) -> UserAuthDTO | None:
        """Fetch a user by UUID."""
        stmt = select(UserModel).where(UserModel.id == user_id)
        row = (await self._session.execute(stmt)).scalar_one_or_none()
        return _to_user_auth_dto(row) if row is not None else None

    async def get_by_email(self, email: str) -> UserAuthDTO | None:
        """Fetch a user by email (case-insensitive)."""
        normalized = email.strip().lower()
        stmt = select(UserModel).where(func.lower(UserModel.email) == normalized)
        row = (await self._session.execute(stmt)).scalar_one_or_none()
        return _to_user_auth_dto(row) if row is not None else None

    async def create(self, email: str, password_hash: str) -> UserDTO:
        """Create a new active user. Handles concurrent duplicate emails safely."""
        normalized = email.strip().lower()
        user = UserModel(email=normalized, password_hash=password_hash, status="active")
        self._session.add(user)
        try:
            await self._session.commit()
            await self._session.refresh(user)
        except IntegrityError as exc:
            await self._session.rollback()
            raise ConflictError(
                code="EMAIL_ALREADY_EXISTS",
                message="An account with this email already exists.",
            ) from exc
        return _to_user_dto(user)


def _to_workspace_dto(ws: WorkspaceModel, role: str) -> WorkspaceDTO:
    return WorkspaceDTO(
        id=ws.id,
        owner_id=ws.owner_id,
        name=ws.name,
        index_version=ws.index_version,
        created_at=ws.created_at,
        role=role,
        active_embedding_model=ws.active_embedding_model,
        active_embedding_version=ws.active_embedding_version,
        active_embedding_dim=ws.active_embedding_dim,
    )


class WorkspaceRepository:
    """Data access for workspaces and memberships."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create_with_owner(self, owner_id: UUID, name: str) -> WorkspaceDTO:
        """Atomically create a workspace and its owner membership."""
        ws = WorkspaceModel(owner_id=owner_id, name=name.strip(), index_version=0)
        self._session.add(ws)
        await self._session.flush()

        membership = MembershipModel(
            workspace_id=ws.id,
            user_id=owner_id,
            role="owner",
        )
        self._session.add(membership)
        await self._session.commit()
        await self._session.refresh(ws)

        return _to_workspace_dto(ws, "owner")

    async def list_for_user(self, user_id: UUID) -> list[WorkspaceDTO]:
        """List all workspaces where the user holds a membership."""
        stmt = (
            select(WorkspaceModel, MembershipModel.role)
            .join(MembershipModel, MembershipModel.workspace_id == WorkspaceModel.id)
            .where(MembershipModel.user_id == user_id)
            .order_by(WorkspaceModel.created_at.desc())
        )
        rows = (await self._session.execute(stmt)).all()
        return [_to_workspace_dto(ws, role) for ws, role in rows]

    async def get_for_member(self, workspace_id: UUID, user_id: UUID) -> WorkspaceDTO | None:
        """Fetch a workspace only if the user is a member."""
        stmt = (
            select(WorkspaceModel, MembershipModel.role)
            .join(MembershipModel, MembershipModel.workspace_id == WorkspaceModel.id)
            .where(
                WorkspaceModel.id == workspace_id,
                MembershipModel.user_id == user_id,
            )
        )
        row = (await self._session.execute(stmt)).one_or_none()
        if row is None:
            return None
        ws, role = row
        return _to_workspace_dto(ws, role)


def _to_document_dto(
    row: DocumentModel,
    *,
    latest_stage: str | None = None,
    latest_error_detail: str | None = None,
) -> DocumentDTO:
    return DocumentDTO(
        id=row.id,
        workspace_id=row.workspace_id,
        uploader_id=row.uploader_id,
        kind=row.kind,
        filename=row.filename,
        source_url=row.source_url,
        size_bytes=row.size_bytes,
        sha256=row.sha256,
        storage_key=row.storage_key,
        status=row.status,
        error_code=row.error_code,
        deleted_at=row.deleted_at,
        created_at=row.created_at,
        latest_stage=latest_stage,
        latest_error_detail=latest_error_detail,
    )


def _to_job_dto(row: IngestionJobModel) -> IngestionJobDTO:
    return IngestionJobDTO(
        id=row.id,
        document_id=row.document_id,
        kind=row.kind,
        state=row.state,
        stage=row.stage,
        attempts=row.attempts,
        max_attempts=row.max_attempts,
        run_after=row.run_after,
        locked_at=row.locked_at,
        locked_by=row.locked_by,
        lease_expires_at=row.lease_expires_at,
        error_code=row.error_code,
        error_detail=row.error_detail,
        created_at=row.created_at,
        finished_at=row.finished_at,
    )


class DocumentRepository:
    """Data access for documents and chunk persistence with tenant checks."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_active_by_sha256(self, workspace_id: UUID, sha256: str) -> DocumentDTO | None:
        """Check whether an active document with the same SHA-256 exists in workspace."""
        stmt = select(DocumentModel).where(
            DocumentModel.workspace_id == workspace_id,
            DocumentModel.sha256 == sha256,
            DocumentModel.deleted_at.is_(None),
        )
        row = (await self._session.execute(stmt)).scalar_one_or_none()
        return _to_document_dto(row) if row is not None else None

    async def create_with_job(
        self,
        *,
        doc_id: UUID,
        workspace_id: UUID,
        uploader_id: UUID,
        kind: str,
        filename: str,
        size_bytes: int,
        sha256: str,
        storage_key: str,
    ) -> tuple[DocumentDTO, IngestionJobDTO]:
        """Atomically create a queued document and its initial ingest job."""
        doc = DocumentModel(
            id=doc_id,
            workspace_id=workspace_id,
            uploader_id=uploader_id,
            kind=kind,
            filename=filename,
            size_bytes=size_bytes,
            sha256=sha256,
            storage_key=storage_key,
            status="queued",
        )
        job = IngestionJobModel(
            document_id=doc_id,
            kind="ingest",
            state="queued",
            attempts=0,
            max_attempts=3,
        )
        self._session.add(doc)
        self._session.add(job)
        try:
            await self._session.commit()
            await self._session.refresh(doc)
            await self._session.refresh(job)
        except IntegrityError as exc:
            await self._session.rollback()
            raise ConflictError(
                code="DOCUMENT_ALREADY_EXISTS",
                message="This document already exists in the workspace.",
            ) from exc
        return _to_document_dto(doc), _to_job_dto(job)

    async def list_for_workspace(
        self, workspace_id: UUID, *, limit: int, offset: int
    ) -> tuple[list[DocumentDTO], int]:
        """List non-deleted documents inside an authorized workspace."""
        base_filter = (
            DocumentModel.workspace_id == workspace_id,
            DocumentModel.deleted_at.is_(None),
        )
        count_stmt = select(func.count()).select_from(DocumentModel).where(*base_filter)
        total = int((await self._session.execute(count_stmt)).scalar_one())

        stmt = (
            select(DocumentModel)
            .where(*base_filter)
            .order_by(DocumentModel.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        rows = (await self._session.execute(stmt)).scalars().all()
        return [_to_document_dto(r) for r in rows], total

    async def get_for_member(self, document_id: UUID, user_id: UUID) -> DocumentDTO | None:
        """Fetch document and latest job stage only if user is a member of its workspace."""
        stmt = (
            select(DocumentModel)
            .join(MembershipModel, MembershipModel.workspace_id == DocumentModel.workspace_id)
            .where(
                DocumentModel.id == document_id,
                MembershipModel.user_id == user_id,
                DocumentModel.deleted_at.is_(None),
            )
        )
        doc = (await self._session.execute(stmt)).scalar_one_or_none()
        if doc is None:
            return None

        job_stmt = (
            select(IngestionJobModel)
            .where(IngestionJobModel.document_id == doc.id)
            .order_by(IngestionJobModel.created_at.desc())
            .limit(1)
        )
        latest_job = (await self._session.execute(job_stmt)).scalar_one_or_none()
        return _to_document_dto(
            doc,
            latest_stage=latest_job.stage if latest_job else None,
            latest_error_detail=latest_job.error_detail if latest_job else None,
        )

    async def retry_failed(
        self, document_id: UUID, user_id: UUID
    ) -> tuple[DocumentDTO, IngestionJobDTO]:
        """Re-queue a failed document atomically while preserving previous job history."""
        stmt = (
            select(DocumentModel)
            .join(MembershipModel, MembershipModel.workspace_id == DocumentModel.workspace_id)
            .where(
                DocumentModel.id == document_id,
                MembershipModel.user_id == user_id,
                DocumentModel.deleted_at.is_(None),
            )
            .with_for_update()
        )
        doc = (await self._session.execute(stmt)).scalar_one_or_none()
        if doc is None:
            raise NotFoundError("Document not found")

        if doc.status != "failed":
            raise ConflictError(
                code="INVALID_DOCUMENT_STATE",
                message="Only failed documents can be retried.",
            )

        doc.status = "queued"
        doc.error_code = None
        new_job = IngestionJobModel(
            document_id=doc.id,
            kind="ingest",
            state="queued",
            attempts=0,
            max_attempts=3,
        )
        self._session.add(new_job)
        try:
            await self._session.commit()
            await self._session.refresh(doc)
            await self._session.refresh(new_job)
        except IntegrityError as exc:
            await self._session.rollback()
            raise ConflictError(
                code="RETRY_ALREADY_IN_PROGRESS",
                message="An ingestion job is already active for this document.",
            ) from exc

        return _to_document_dto(doc), _to_job_dto(new_job)

    async def request_delete(
        self, document_id: UUID, user_id: UUID
    ) -> tuple[DocumentDTO, IngestionJobDTO]:
        """Soft-delete a document immediately and enqueue idempotent cleanup job."""
        stmt = (
            select(DocumentModel)
            .join(MembershipModel, MembershipModel.workspace_id == DocumentModel.workspace_id)
            .where(
                DocumentModel.id == document_id,
                MembershipModel.user_id == user_id,
            )
            .with_for_update()
        )
        doc = (await self._session.execute(stmt)).scalar_one_or_none()
        if doc is None:
            raise NotFoundError("Document not found")

        already_deleting = doc.deleted_at is not None or doc.status in ("deleting", "deleted")
        if not already_deleting:
            doc.status = "deleting"
            doc.deleted_at = func.now()
            await self._session.execute(
                update(WorkspaceModel)
                .where(WorkspaceModel.id == doc.workspace_id)
                .values(index_version=WorkspaceModel.index_version + 1)
            )
            await self._session.execute(
                update(IngestionJobModel)
                .where(
                    IngestionJobModel.document_id == doc.id,
                    IngestionJobModel.kind.in_(("ingest", "reindex")),
                    IngestionJobModel.state == "queued",
                )
                .values(
                    state="failed",
                    error_code="DOCUMENT_DELETED",
                    error_detail="Cancelled because document was deleted.",
                    finished_at=func.now(),
                )
            )

        existing_delete = (
            await self._session.execute(
                select(IngestionJobModel)
                .where(
                    IngestionJobModel.document_id == doc.id,
                    IngestionJobModel.kind == "delete",
                    IngestionJobModel.state.in_(("queued", "running")),
                )
                .order_by(IngestionJobModel.created_at.desc())
                .limit(1)
            )
        ).scalar_one_or_none()

        if existing_delete is not None:
            await self._session.commit()
            await self._session.refresh(doc)
            return _to_document_dto(doc), _to_job_dto(existing_delete)

        if doc.status == "deleted":
            last_delete = (
                await self._session.execute(
                    select(IngestionJobModel)
                    .where(
                        IngestionJobModel.document_id == doc.id,
                        IngestionJobModel.kind == "delete",
                    )
                    .order_by(IngestionJobModel.created_at.desc())
                    .limit(1)
                )
            ).scalar_one_or_none()
            if last_delete is not None:
                await self._session.commit()
                await self._session.refresh(doc)
                return _to_document_dto(doc), _to_job_dto(last_delete)

        delete_job = IngestionJobModel(
            document_id=doc.id,
            kind="delete",
            state="queued",
            attempts=0,
            max_attempts=3,
        )
        self._session.add(delete_job)
        try:
            await self._session.commit()
            await self._session.refresh(doc)
            await self._session.refresh(delete_job)
            return _to_document_dto(doc), _to_job_dto(delete_job)
        except IntegrityError:
            await self._session.rollback()
            concurrent_delete = (
                await self._session.execute(
                    select(IngestionJobModel)
                    .where(
                        IngestionJobModel.document_id == document_id,
                        IngestionJobModel.kind == "delete",
                    )
                    .order_by(IngestionJobModel.created_at.desc())
                    .limit(1)
                )
            ).scalar_one()
            doc_fresh = (
                await self._session.execute(
                    select(DocumentModel).where(DocumentModel.id == document_id)
                )
            ).scalar_one()
            return _to_document_dto(doc_fresh), _to_job_dto(concurrent_delete)

    async def queue_workspace_reindex(
        self,
        workspace_id: UUID,
        user_id: UUID,
        *,
        target_model: str,
        target_dim: int,
        chunker_version: str,
    ) -> list[tuple[UUID, UUID]]:
        """Queue reindex jobs for active indexed documents matching stale embeddings/chunker."""
        ws_stmt = (
            select(WorkspaceModel)
            .join(MembershipModel, MembershipModel.workspace_id == WorkspaceModel.id)
            .where(WorkspaceModel.id == workspace_id, MembershipModel.user_id == user_id)
            .with_for_update()
        )
        ws = (await self._session.execute(ws_stmt)).scalar_one_or_none()
        if ws is None:
            raise NotFoundError("Workspace not found")

        stale_chunk_exists = (
            select(ChunkModel.id)
            .where(
                ChunkModel.document_id == DocumentModel.id,
                or_(
                    ChunkModel.embedding_model != target_model,
                    ChunkModel.embedding_dim != target_dim,
                    ChunkModel.chunker_version != chunker_version,
                ),
            )
            .exists()
        )
        no_chunks_exist = (
            ~select(ChunkModel.id).where(ChunkModel.document_id == DocumentModel.id).exists()
        )
        active_reindex_exists = (
            select(IngestionJobModel.id)
            .where(
                IngestionJobModel.document_id == DocumentModel.id,
                IngestionJobModel.kind == "reindex",
                IngestionJobModel.state.in_(("queued", "running")),
            )
            .exists()
        )

        docs_stmt = select(DocumentModel).where(
            DocumentModel.workspace_id == workspace_id,
            DocumentModel.deleted_at.is_(None),
            DocumentModel.status == "indexed",
            or_(stale_chunk_exists, no_chunks_exist),
            ~active_reindex_exists,
        )
        docs = (await self._session.execute(docs_stmt)).scalars().all()
        created: list[tuple[UUID, UUID]] = []
        for doc in docs:
            job = IngestionJobModel(
                document_id=doc.id,
                kind="reindex",
                state="queued",
                attempts=0,
                max_attempts=3,
            )
            self._session.add(job)
            await self._session.flush()
            created.append((doc.id, job.id))
        await self._session.commit()
        return created

    async def get_workspace_active_embedding(
        self, workspace_id: UUID
    ) -> tuple[str | None, str | None, int | None]:
        """Return active (model, version, dim) stored in PostgreSQL for workspace."""
        row = (
            await self._session.execute(
                select(
                    WorkspaceModel.active_embedding_model,
                    WorkspaceModel.active_embedding_version,
                    WorkspaceModel.active_embedding_dim,
                ).where(WorkspaceModel.id == workspace_id)
            )
        ).one_or_none()
        if row is None:
            return None, None, None
        return row[0], row[1], row[2]

    async def get_workspace_index_version(self, workspace_id: UUID) -> int | None:
        """Return current workspaces.index_version for telemetry correlation."""
        val = (
            await self._session.execute(
                select(WorkspaceModel.index_version).where(WorkspaceModel.id == workspace_id)
            )
        ).scalar_one_or_none()
        return int(val) if val is not None else None

    async def verify_active_chunks(
        self, workspace_id: UUID, chunk_ids: list[UUID]
    ) -> list[ChunkDraft]:
        """Verify candidate chunk IDs against PostgreSQL tenant and deleted_at truth rules."""
        if not chunk_ids:
            return []
        stmt = (
            select(ChunkModel)
            .join(
                DocumentModel,
                (DocumentModel.id == ChunkModel.document_id)
                & (DocumentModel.workspace_id == ChunkModel.workspace_id),
            )
            .where(
                ChunkModel.id.in_(chunk_ids),
                ChunkModel.workspace_id == workspace_id,
                DocumentModel.workspace_id == workspace_id,
                DocumentModel.deleted_at.is_(None),
                DocumentModel.status == "indexed",
            )
        )
        rows = (await self._session.execute(stmt)).scalars().all()
        by_id = {
            row.id: ChunkDraft(
                id=row.id,
                document_id=row.document_id,
                workspace_id=row.workspace_id,
                chunk_index=row.chunk_index,
                content=row.content,
                page=row.page,
                heading=row.heading,
                token_count=row.token_count,
                content_hash=row.content_hash,
                chunker_version=row.chunker_version,
                embedding_model=row.embedding_model,
                embedding_dim=row.embedding_dim,
            )
            for row in rows
        }
        return [by_id[cid] for cid in chunk_ids if cid in by_id]

    async def verify_active_chunks_with_source(
        self, workspace_id: UUID, chunk_ids: list[UUID]
    ) -> list[VerifiedChunkDTO]:
        """Verify candidate chunk IDs against PostgreSQL and attach document provenance."""
        if not chunk_ids:
            return []
        stmt = (
            select(ChunkModel, DocumentModel.filename, DocumentModel.source_url)
            .join(
                DocumentModel,
                (DocumentModel.id == ChunkModel.document_id)
                & (DocumentModel.workspace_id == ChunkModel.workspace_id),
            )
            .where(
                ChunkModel.id.in_(chunk_ids),
                ChunkModel.workspace_id == workspace_id,
                DocumentModel.workspace_id == workspace_id,
                DocumentModel.deleted_at.is_(None),
                DocumentModel.status == "indexed",
            )
        )
        rows = (await self._session.execute(stmt)).all()
        by_id = {
            row.id: VerifiedChunkDTO(
                id=row.id,
                document_id=row.document_id,
                workspace_id=row.workspace_id,
                chunk_index=row.chunk_index,
                content=row.content,
                page=row.page,
                heading=row.heading,
                filename=filename,
                source_url=source_url,
                token_count=row.token_count,
                chunker_version=row.chunker_version,
            )
            for row, filename, source_url in rows
        }
        return [by_id[cid] for cid in chunk_ids if cid in by_id]


class LexicalRepository:
    """Snapshot-consistent PostgreSQL reader for workspace BM25 index builds."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def get_index_version(self, workspace_id: UUID) -> int | None:
        """Read current workspaces.index_version using an independent session."""
        async with self._session_factory() as session:
            val = (
                await session.execute(
                    select(WorkspaceModel.index_version).where(WorkspaceModel.id == workspace_id)
                )
            ).scalar_one_or_none()
            return int(val) if val is not None else None

    async def load_snapshot(self, workspace_id: UUID) -> tuple[int, list[tuple[UUID, str]]] | None:
        """Read index_version and active chunks inside a single REPEATABLE READ snapshot."""
        async with self._session_factory() as session:
            conn = await session.connection(
                execution_options={"isolation_level": "REPEATABLE READ"}
            )
            await conn.execute(text("SET TRANSACTION READ ONLY"))
            ver = (
                await session.execute(
                    select(WorkspaceModel.index_version).where(WorkspaceModel.id == workspace_id)
                )
            ).scalar_one_or_none()
            if ver is None:
                await session.rollback()
                return None

            rows = (
                await session.execute(
                    select(ChunkModel.id, ChunkModel.content)
                    .join(
                        DocumentModel,
                        (DocumentModel.id == ChunkModel.document_id)
                        & (DocumentModel.workspace_id == ChunkModel.workspace_id),
                    )
                    .where(
                        ChunkModel.workspace_id == workspace_id,
                        DocumentModel.workspace_id == workspace_id,
                        DocumentModel.deleted_at.is_(None),
                        DocumentModel.status == "indexed",
                    )
                    .order_by(ChunkModel.document_id.asc(), ChunkModel.chunk_index.asc())
                )
            ).all()
            snapshot = (int(ver), [(row_id, content) for row_id, content in rows])
            await session.commit()
            return snapshot


@asynccontextmanager
async def document_advisory_lock(
    session_factory: async_sessionmaker[AsyncSession],
    document_id: UUID,
) -> AsyncIterator[None]:
    """Acquire a PostgreSQL session advisory lock scoped to document_id."""
    async with session_factory() as session:
        await session.execute(
            text("SELECT pg_advisory_lock(hashtextextended(:doc_key, 0))"),
            {"doc_key": str(document_id)},
        )
        try:
            yield
        finally:
            try:
                await asyncio.shield(
                    session.execute(
                        text("SELECT pg_advisory_unlock(hashtextextended(:doc_key, 0))"),
                        {"doc_key": str(document_id)},
                    )
                )
                await asyncio.shield(session.rollback())
            except Exception:
                await session.invalidate()


class JobRepository:
    """PostgreSQL-backed queue claiming, lease renewal, and worker-safe persistence."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def claim_next_job(self, worker_id: str, lease_seconds: int) -> IngestionJobDTO | None:
        """Atomically claim one ready job using FOR UPDATE SKIP LOCKED.

        Serializes against active ingestion: never claims a delete job while an unexpired
        ingest/reindex job for the same document_id is still running.
        """
        stmt = text(
            """
            UPDATE ingestion_jobs
            SET    state = 'running',
                   locked_at = now(),
                   locked_by = :worker_id,
                   lease_expires_at = now() + make_interval(secs => :lease_seconds),
                   attempts = attempts + 1
            WHERE  id = (
                SELECT j.id FROM ingestion_jobs j
                WHERE  j.state = 'queued'
                  AND  j.run_after <= now()
                  AND  (
                      j.kind <> 'delete'
                      OR NOT EXISTS (
                          SELECT 1 FROM ingestion_jobs other
                          WHERE  other.document_id = j.document_id
                            AND  other.kind IN ('ingest', 'reindex')
                            AND  other.state = 'running'
                            AND  other.lease_expires_at > now()
                      )
                  )
                ORDER  BY j.created_at
                FOR UPDATE OF j SKIP LOCKED
                LIMIT  1
            )
            RETURNING id
            """
        )
        row = (
            await self._session.execute(
                stmt, {"worker_id": worker_id, "lease_seconds": lease_seconds}
            )
        ).first()
        await self._session.commit()
        if row is None:
            return None

        job = (
            await self._session.execute(
                select(IngestionJobModel).where(IngestionJobModel.id == row[0])
            )
        ).scalar_one()
        return _to_job_dto(job)

    async def renew_lease(self, job_id: UUID, worker_id: str, lease_seconds: int) -> bool:
        """Extend an unexpired lease; aborts ingest/reindex jobs if document was deleted."""
        stmt = text(
            """
            UPDATE ingestion_jobs j
            SET    lease_expires_at = now() + make_interval(secs => :lease_seconds)
            FROM   documents d
            WHERE  j.id = :job_id
              AND  j.document_id = d.id
              AND  j.state = 'running'
              AND  j.locked_by = :worker_id
              AND  j.lease_expires_at > now()
              AND  (
                  j.kind = 'delete'
                  OR (d.deleted_at IS NULL AND d.status NOT IN ('deleting', 'deleted'))
              )
            RETURNING j.id
            """
        )
        row = (
            await self._session.execute(
                stmt,
                {"job_id": job_id, "worker_id": worker_id, "lease_seconds": lease_seconds},
            )
        ).first()
        await self._session.commit()
        return row is not None

    async def get_document_for_job(self, document_id: UUID) -> DocumentDTO | None:
        """Load document metadata for worker processing."""
        row = (
            await self._session.execute(
                select(DocumentModel).where(DocumentModel.id == document_id)
            )
        ).scalar_one_or_none()
        return _to_document_dto(row) if row is not None else None

    async def _lock_owned_job(self, job_id: UUID, worker_id: str) -> IngestionJobModel:
        """Lock active job row inside current transaction, verifying unexpired ownership."""
        stmt = text(
            """
            SELECT id FROM ingestion_jobs
            WHERE  id = :job_id
              AND  state = 'running'
              AND  locked_by = :worker_id
              AND  lease_expires_at > now()
            FOR UPDATE
            """
        )
        row = (
            await self._session.execute(stmt, {"job_id": job_id, "worker_id": worker_id})
        ).first()
        if row is None:
            await self._session.rollback()
            raise LeaseLostError(f"Lost lease ownership on job {job_id}")
        job = (
            await self._session.execute(
                select(IngestionJobModel).where(IngestionJobModel.id == job_id)
            )
        ).scalar_one()
        return job

    async def _lock_active_doc(self, document_id: UUID) -> DocumentModel:
        """Lock document row inside current transaction and verify it is not deleted."""
        doc = (
            await self._session.execute(
                select(DocumentModel).where(DocumentModel.id == document_id).with_for_update()
            )
        ).scalar_one_or_none()
        if doc is None or doc.deleted_at is not None or doc.status in ("deleting", "deleted"):
            await self._session.rollback()
            raise DocumentDeletedDuringIngestionError(
                f"Document {document_id} was deleted during ingestion."
            )
        return doc

    async def update_stage(
        self,
        job_id: UUID,
        worker_id: str,
        document_id: UUID,
        stage: str,
    ) -> None:
        """Update job stage and mark document processing while holding lease lock."""
        try:
            job = await self._lock_owned_job(job_id, worker_id)
            doc = await self._lock_active_doc(document_id)
            job.stage = stage
            if doc.status == "queued":
                doc.status = "processing"
            await self._session.commit()
        except (LeaseLostError, DocumentDeletedDuringIngestionError):
            raise
        except Exception:
            await self._session.rollback()
            raise

    async def assert_job_and_doc_active(
        self,
        job_id: UUID,
        worker_id: str,
        document_id: UUID,
        *,
        stage: str | None = None,
    ) -> None:
        """Verify unexpired job ownership and non-deleted document state atomically."""
        try:
            job = await self._lock_owned_job(job_id, worker_id)
            await self._lock_active_doc(document_id)
            if stage is not None:
                job.stage = stage
            await self._session.commit()
        except (LeaseLostError, DocumentDeletedDuringIngestionError):
            raise
        except Exception:
            await self._session.rollback()
            raise

    async def persist_chunks_processing(
        self,
        job_id: UUID,
        worker_id: str,
        document_id: UUID,
        chunks: list[ChunkDraft],
        *,
        next_stage: str = "embed",
    ) -> None:
        """Tx A: set document processing and persist chunk metadata before Chroma writes."""
        try:
            job = await self._lock_owned_job(job_id, worker_id)
            doc = await self._lock_active_doc(document_id)
            doc.status = "processing"
            doc.error_code = None
            await self._session.execute(
                delete(ChunkModel).where(ChunkModel.document_id == document_id)
            )
            self._session.add_all(
                [
                    ChunkModel(
                        id=c.id,
                        document_id=c.document_id,
                        workspace_id=c.workspace_id,
                        chunk_index=c.chunk_index,
                        content=c.content,
                        page=c.page,
                        heading=c.heading,
                        token_count=c.token_count,
                        content_hash=c.content_hash,
                        chunker_version=c.chunker_version,
                        embedding_model="pending",
                        embedding_dim=0,
                    )
                    for c in chunks
                ]
            )
            job.stage = next_stage
            await self._session.commit()
        except (LeaseLostError, DocumentDeletedDuringIngestionError):
            raise
        except Exception:
            await self._session.rollback()
            raise

    async def finalize_document_indexed(
        self,
        job_id: UUID,
        worker_id: str,
        document_id: UUID,
        *,
        embedding_model: str,
        embedding_version: str,
        embedding_dim: int,
    ) -> int:
        """Tx B: verify lease/doc, stamp chunk model/dim, mark indexed, bump index_version."""
        try:
            job = await self._lock_owned_job(job_id, worker_id)
            doc = await self._lock_active_doc(document_id)
            ws = (
                await self._session.execute(
                    select(WorkspaceModel)
                    .where(WorkspaceModel.id == doc.workspace_id)
                    .with_for_update()
                )
            ).scalar_one()

            await self._session.execute(
                update(ChunkModel)
                .where(ChunkModel.document_id == document_id)
                .values(embedding_model=embedding_model, embedding_dim=embedding_dim)
            )
            doc.status = "indexed"
            doc.error_code = None

            if ws.active_embedding_model is None:
                ws.active_embedding_model = embedding_model
                ws.active_embedding_version = embedding_version
                ws.active_embedding_dim = embedding_dim
            ws.index_version = ws.index_version + 1
            new_version = int(ws.index_version)

            job.state = "succeeded"
            job.stage = "indexed"
            job.locked_at = None
            job.locked_by = None
            job.lease_expires_at = None
            job.error_code = None
            job.error_detail = None
            job.finished_at = func.now()
            await self._session.commit()
            return new_version
        except (LeaseLostError, DocumentDeletedDuringIngestionError):
            raise
        except Exception:
            await self._session.rollback()
            raise

    async def finalize_reindex_document(
        self,
        job_id: UUID,
        worker_id: str,
        document_id: UUID,
        *,
        embedding_model: str,
        embedding_dim: int,
        rechunked_chunks: list[ChunkDraft] | None = None,
    ) -> UUID:
        """Mark reindex job succeeded and record model/dim without switching collection."""
        try:
            job = await self._lock_owned_job(job_id, worker_id)
            doc = await self._lock_active_doc(document_id)
            if rechunked_chunks is not None:
                await self._session.execute(
                    delete(ChunkModel).where(ChunkModel.document_id == document_id)
                )
                self._session.add_all(
                    [
                        ChunkModel(
                            id=c.id,
                            document_id=c.document_id,
                            workspace_id=c.workspace_id,
                            chunk_index=c.chunk_index,
                            content=c.content,
                            page=c.page,
                            heading=c.heading,
                            token_count=c.token_count,
                            content_hash=c.content_hash,
                            chunker_version=c.chunker_version,
                            embedding_model=embedding_model,
                            embedding_dim=embedding_dim,
                        )
                        for c in rechunked_chunks
                    ]
                )
                await self._session.execute(
                    update(WorkspaceModel)
                    .where(WorkspaceModel.id == doc.workspace_id)
                    .values(index_version=WorkspaceModel.index_version + 1)
                )
            else:
                await self._session.execute(
                    update(ChunkModel)
                    .where(ChunkModel.document_id == document_id)
                    .values(embedding_model=embedding_model, embedding_dim=embedding_dim)
                )

            doc.status = "indexed"
            doc.error_code = None
            job.state = "succeeded"
            job.stage = "indexed"
            job.locked_at = None
            job.locked_by = None
            job.lease_expires_at = None
            job.error_code = None
            job.error_detail = None
            job.finished_at = func.now()
            ws_id = doc.workspace_id
            await self._session.commit()
            return ws_id
        except (LeaseLostError, DocumentDeletedDuringIngestionError):
            raise
        except Exception:
            await self._session.rollback()
            raise

    async def try_activate_workspace_embedding(
        self,
        workspace_id: UUID,
        *,
        target_model: str,
        target_version: str,
        target_dim: int,
        verified_chroma_count: int,
    ) -> tuple[bool, str | None, int | None]:
        """Atomically activate new workspace embedding collection once all active docs match."""
        ws = (
            await self._session.execute(
                select(WorkspaceModel).where(WorkspaceModel.id == workspace_id).with_for_update()
            )
        ).scalar_one_or_none()
        if ws is None:
            return False, None, None

        stale_docs = (
            await self._session.execute(
                select(func.count())
                .select_from(DocumentModel)
                .join(ChunkModel, ChunkModel.document_id == DocumentModel.id)
                .where(
                    DocumentModel.workspace_id == workspace_id,
                    DocumentModel.deleted_at.is_(None),
                    DocumentModel.status.in_(("indexed", "processing")),
                    or_(
                        ChunkModel.embedding_model != target_model,
                        ChunkModel.embedding_dim != target_dim,
                    ),
                )
            )
        ).scalar_one()
        if int(stale_docs) > 0:
            await self._session.rollback()
            return False, None, None

        active_reindex_jobs = (
            await self._session.execute(
                select(func.count())
                .select_from(IngestionJobModel)
                .join(DocumentModel, DocumentModel.id == IngestionJobModel.document_id)
                .where(
                    DocumentModel.workspace_id == workspace_id,
                    DocumentModel.deleted_at.is_(None),
                    IngestionJobModel.kind == "reindex",
                    IngestionJobModel.state.in_(("queued", "running")),
                )
            )
        ).scalar_one()
        if int(active_reindex_jobs) > 0:
            await self._session.rollback()
            return False, None, None

        pg_chunk_count = int(
            (
                await self._session.execute(
                    select(func.count())
                    .select_from(ChunkModel)
                    .join(DocumentModel, DocumentModel.id == ChunkModel.document_id)
                    .where(
                        ChunkModel.workspace_id == workspace_id,
                        DocumentModel.deleted_at.is_(None),
                        DocumentModel.status == "indexed",
                        ChunkModel.embedding_model == target_model,
                        ChunkModel.embedding_dim == target_dim,
                    )
                )
            ).scalar_one()
        )
        if verified_chroma_count < pg_chunk_count:
            await self._session.rollback()
            return False, None, None

        old_model = ws.active_embedding_model
        old_dim = ws.active_embedding_dim
        if (
            old_model == target_model
            and old_dim == target_dim
            and ws.active_embedding_version == target_version
        ):
            await self._session.commit()
            return False, None, None

        ws.active_embedding_model = target_model
        ws.active_embedding_version = target_version
        ws.active_embedding_dim = target_dim
        ws.index_version = ws.index_version + 1
        await self._session.commit()
        return True, old_model, old_dim

    async def get_chunks_for_document(self, document_id: UUID) -> list[ChunkDraft]:
        """Load persisted chunks for a document ordered by chunk_index."""
        stmt = (
            select(ChunkModel)
            .where(ChunkModel.document_id == document_id)
            .order_by(ChunkModel.chunk_index.asc())
        )
        rows = (await self._session.execute(stmt)).scalars().all()
        return [
            ChunkDraft(
                id=r.id,
                document_id=r.document_id,
                workspace_id=r.workspace_id,
                chunk_index=r.chunk_index,
                content=r.content,
                page=r.page,
                heading=r.heading,
                token_count=r.token_count,
                content_hash=r.content_hash,
                chunker_version=r.chunker_version,
                embedding_model=r.embedding_model,
                embedding_dim=r.embedding_dim,
            )
            for r in rows
        ]

    async def get_document_chunk_variants(self, document_id: UUID) -> list[tuple[str, int]]:
        """Return distinct non-pending (embedding_model, embedding_dim) pairs for a document."""
        rows = (
            await self._session.execute(
                select(ChunkModel.embedding_model, ChunkModel.embedding_dim)
                .where(
                    ChunkModel.document_id == document_id,
                    ChunkModel.embedding_dim > 0,
                )
                .distinct()
            )
        ).all()
        return [(str(r[0]), int(r[1])) for r in rows]

    async def complete_document_deleted(
        self, job_id: UUID, worker_id: str, document_id: UUID
    ) -> None:
        """Delete PG chunks, mark document deleted, bump index_version, and finish job."""
        try:
            job = await self._lock_owned_job(job_id, worker_id)
            doc = (
                await self._session.execute(
                    select(DocumentModel).where(DocumentModel.id == document_id).with_for_update()
                )
            ).scalar_one_or_none()
            if doc is not None:
                ws = (
                    await self._session.execute(
                        select(WorkspaceModel)
                        .where(WorkspaceModel.id == doc.workspace_id)
                        .with_for_update()
                    )
                ).scalar_one()
                await self._session.execute(
                    delete(ChunkModel).where(ChunkModel.document_id == document_id)
                )
                doc.status = "deleted"
                doc.error_code = None
                if doc.deleted_at is None:
                    doc.deleted_at = func.now()
                ws.index_version = ws.index_version + 1

            job.state = "succeeded"
            job.stage = "deleted"
            job.locked_at = None
            job.locked_by = None
            job.lease_expires_at = None
            job.error_code = None
            job.error_detail = None
            job.finished_at = func.now()
            await self._session.commit()
        except LeaseLostError:
            raise
        except Exception:
            await self._session.rollback()
            raise

    async def mark_aborted_deleted(self, job_id: UUID, worker_id: str, *, stage: str) -> None:
        """Close out an ingest/reindex job cleanly without modifying deleted document state."""
        try:
            job = await self._lock_owned_job(job_id, worker_id)
            job.state = "failed"
            job.stage = stage
            job.locked_at = None
            job.locked_by = None
            job.lease_expires_at = None
            job.error_code = "DOCUMENT_DELETED"
            job.error_detail = "Aborted because document was deleted concurrently."
            job.finished_at = func.now()
            await self._session.commit()
        except LeaseLostError:
            raise
        except Exception:
            await self._session.rollback()
            raise

    async def get_workspace_reconciliation_state(
        self, workspace_id: UUID
    ) -> tuple[
        tuple[str | None, int | None],
        set[str],
        dict[tuple[str, int], set[str]],
        set[tuple[str, int]],
    ]:
        """Return active embedding, all active chunk IDs, chunks by (model, dim), and retained."""
        ws = (
            await self._session.execute(
                select(WorkspaceModel).where(WorkspaceModel.id == workspace_id)
            )
        ).scalar_one_or_none()
        active_pair: tuple[str | None, int | None] = (
            (ws.active_embedding_model, ws.active_embedding_dim) if ws is not None else (None, None)
        )

        rows = (
            await self._session.execute(
                select(ChunkModel.id, ChunkModel.embedding_model, ChunkModel.embedding_dim)
                .join(DocumentModel, DocumentModel.id == ChunkModel.document_id)
                .where(
                    ChunkModel.workspace_id == workspace_id,
                    DocumentModel.deleted_at.is_(None),
                    DocumentModel.status == "indexed",
                    ChunkModel.embedding_dim > 0,
                )
            )
        ).all()
        all_active_ids: set[str] = set()
        by_pair: dict[tuple[str, int], set[str]] = {}
        retained_pairs: set[tuple[str, int]] = set()
        for cid, model, dim in rows:
            cid_str = str(cid)
            all_active_ids.add(cid_str)
            pair = (str(model), int(dim))
            by_pair.setdefault(pair, set()).add(cid_str)
            retained_pairs.add(pair)

        if active_pair[0] is not None and active_pair[1] is not None:
            retained_pairs.add((active_pair[0], int(active_pair[1])))

        return active_pair, all_active_ids, by_pair, retained_pairs

    async def queue_missing_reindex_for_chunks(
        self, workspace_id: UUID, missing_chunk_ids: set[str]
    ) -> int:
        """Enqueue idempotent reindex jobs for active indexed documents missing Chroma vectors."""
        if not missing_chunk_ids:
            return 0
        chunk_uuids = [UUID(cid) for cid in missing_chunk_ids]
        doc_ids = (
            (
                await self._session.execute(
                    select(ChunkModel.document_id)
                    .join(DocumentModel, DocumentModel.id == ChunkModel.document_id)
                    .where(
                        ChunkModel.workspace_id == workspace_id,
                        ChunkModel.id.in_(chunk_uuids),
                        DocumentModel.deleted_at.is_(None),
                        DocumentModel.status == "indexed",
                    )
                    .distinct()
                )
            )
            .scalars()
            .all()
        )
        requeued = 0
        for doc_id in doc_ids:
            active_exists = (
                await self._session.execute(
                    select(IngestionJobModel.id).where(
                        IngestionJobModel.document_id == doc_id,
                        IngestionJobModel.kind == "reindex",
                        IngestionJobModel.state.in_(("queued", "running")),
                    )
                )
            ).scalar_one_or_none()
            if active_exists is not None:
                continue
            self._session.add(
                IngestionJobModel(
                    document_id=doc_id,
                    kind="reindex",
                    state="queued",
                    attempts=0,
                    max_attempts=3,
                )
            )
            requeued += 1
        await self._session.commit()
        return requeued

    async def save_chunks_and_mark_indexed(
        self,
        job_id: UUID,
        worker_id: str,
        document_id: UUID,
        chunks: list[ChunkDraft],
    ) -> None:
        """Legacy atomic chunk persistence + index helper preserved for job-queue tests."""
        try:
            job = await self._lock_owned_job(job_id, worker_id)
            doc = await self._lock_active_doc(document_id)
            await self._session.execute(
                delete(ChunkModel).where(ChunkModel.document_id == document_id)
            )
            self._session.add_all(
                [
                    ChunkModel(
                        id=c.id,
                        document_id=c.document_id,
                        workspace_id=c.workspace_id,
                        chunk_index=c.chunk_index,
                        content=c.content,
                        page=c.page,
                        heading=c.heading,
                        token_count=c.token_count,
                        content_hash=c.content_hash,
                        chunker_version=c.chunker_version,
                        embedding_model=c.embedding_model,
                        embedding_dim=c.embedding_dim,
                    )
                    for c in chunks
                ]
            )
            doc.status = "indexed"
            doc.error_code = None
            job.state = "succeeded"
            job.stage = "chunks_persisted"
            job.locked_at = None
            job.locked_by = None
            job.lease_expires_at = None
            job.error_code = None
            job.error_detail = None
            job.finished_at = func.now()
            await self._session.commit()
        except (LeaseLostError, DocumentDeletedDuringIngestionError):
            raise
        except Exception:
            await self._session.rollback()
            raise

    async def mark_failed_permanent(
        self,
        job_id: UUID,
        worker_id: str,
        document_id: UUID,
        *,
        stage: str,
        error_code: str,
        error_detail: str,
    ) -> None:
        """Mark job and document permanently failed under unexpired lease lock."""
        try:
            job = await self._lock_owned_job(job_id, worker_id)
            await self._session.execute(
                update(DocumentModel)
                .where(
                    DocumentModel.id == document_id,
                    DocumentModel.deleted_at.is_(None),
                    ~DocumentModel.status.in_(("deleting", "deleted")),
                )
                .values(status="failed", error_code=error_code)
            )
            job.state = "failed"
            job.stage = stage
            job.locked_at = None
            job.locked_by = None
            job.lease_expires_at = None
            job.error_code = error_code
            job.error_detail = error_detail
            job.finished_at = func.now()
            await self._session.commit()
        except LeaseLostError:
            raise
        except Exception:
            await self._session.rollback()
            raise

    async def schedule_retry_or_dead(
        self,
        job_id: UUID,
        worker_id: str,
        document_id: UUID,
        *,
        stage: str,
        error_code: str,
        error_detail: str,
        delay_seconds: float,
    ) -> str:
        """Schedule exponential-backoff retry or transition to dead if attempts exhausted."""
        try:
            job = await self._lock_owned_job(job_id, worker_id)
            doc = (
                await self._session.execute(
                    select(DocumentModel).where(DocumentModel.id == document_id)
                )
            ).scalar_one_or_none()
            doc_deleted = (
                doc is None or doc.deleted_at is not None or doc.status in ("deleting", "deleted")
            )
            if job.kind != "delete" and doc_deleted:
                job.state = "failed"
                job.stage = stage
                job.locked_at = None
                job.locked_by = None
                job.lease_expires_at = None
                job.error_code = "DOCUMENT_DELETED"
                job.error_detail = "Aborted retry because document was deleted."
                job.finished_at = func.now()
                await self._session.commit()
                return "failed"

            if job.attempts < job.max_attempts:
                stmt = text(
                    """
                    UPDATE ingestion_jobs
                    SET    state = 'queued',
                           stage = :stage,
                           locked_at = NULL,
                           locked_by = NULL,
                           lease_expires_at = NULL,
                           run_after = now() + make_interval(secs => :delay_seconds),
                           error_code = :error_code,
                           error_detail = :error_detail
                    WHERE  id = :job_id AND state = 'running' AND locked_by = :worker_id
                    """
                )
                await self._session.execute(
                    stmt,
                    {
                        "job_id": job_id,
                        "worker_id": worker_id,
                        "stage": stage,
                        "delay_seconds": delay_seconds,
                        "error_code": error_code,
                        "error_detail": error_detail,
                    },
                )
                if job.kind != "delete":
                    await self._session.execute(
                        update(DocumentModel)
                        .where(
                            DocumentModel.id == document_id,
                            DocumentModel.deleted_at.is_(None),
                            ~DocumentModel.status.in_(("deleting", "deleted")),
                        )
                        .values(status="queued", error_code=error_code)
                    )
                await self._session.commit()
                return "queued"

            job.state = "dead"
            job.stage = stage
            job.locked_at = None
            job.locked_by = None
            job.lease_expires_at = None
            job.error_code = error_code
            job.error_detail = error_detail
            job.finished_at = func.now()
            if job.kind != "delete":
                await self._session.execute(
                    update(DocumentModel)
                    .where(
                        DocumentModel.id == document_id,
                        DocumentModel.deleted_at.is_(None),
                        ~DocumentModel.status.in_(("deleting", "deleted")),
                    )
                    .values(status="failed", error_code=error_code)
                )
            await self._session.commit()
            return "dead"
        except LeaseLostError:
            raise
        except Exception:
            await self._session.rollback()
            raise

    async def reap_expired_leases(self) -> tuple[int, int]:
        """Reclaim running jobs whose lease_expires_at has passed."""
        stmt = (
            select(IngestionJobModel)
            .where(
                IngestionJobModel.state == "running",
                IngestionJobModel.lease_expires_at < func.now(),
            )
            .with_for_update(skip_locked=True)
        )
        expired = (await self._session.execute(stmt)).scalars().all()
        requeued = 0
        dead = 0

        for job in expired:
            doc = (
                await self._session.execute(
                    select(DocumentModel).where(DocumentModel.id == job.document_id)
                )
            ).scalar_one_or_none()
            doc_deleted = (
                doc is None or doc.deleted_at is not None or doc.status in ("deleting", "deleted")
            )
            job.locked_at = None
            job.locked_by = None
            job.lease_expires_at = None

            if job.kind != "delete" and doc_deleted:
                job.state = "failed"
                job.error_code = "DOCUMENT_DELETED"
                job.error_detail = "Reaped expired job on deleted document."
                job.finished_at = func.now()
                continue

            if job.attempts < job.max_attempts:
                job.state = "queued"
                requeued += 1
            else:
                job.state = "dead"
                job.error_code = "WORKER_LEASE_EXPIRED"
                job.error_detail = "Worker lease expired after maximum attempts."
                job.finished_at = func.now()
                if job.kind != "delete":
                    await self._session.execute(
                        update(DocumentModel)
                        .where(
                            DocumentModel.id == job.document_id,
                            DocumentModel.deleted_at.is_(None),
                            ~DocumentModel.status.in_(("deleting", "deleted")),
                        )
                        .values(status="failed", error_code="WORKER_LEASE_EXPIRED")
                    )
                dead += 1

        await self._session.commit()
        return requeued, dead


from documind.storage.conversation_repository import (  # noqa: E402, F401
    ConversationRepository,
)
from documind.storage.idempotency_repository import (  # noqa: E402, F401
    HttpIdempotencyRepository,
)
from documind.storage.quota_repository import (  # noqa: E402, F401
    UsageQuotaRepository,
    run_ledger_txn_with_retry,
)
