"""Document upload, status, signed download, and retry service."""

from __future__ import annotations

import asyncio
import contextlib
from uuid import UUID, uuid4

from documind.core.errors import DocuMindError, NotFoundError, ValidationError
from documind.core.logging import get_logger
from documind.core.settings import Settings
from documind.domain.models import ChunkDraft, DocumentDTO, IngestionJobDTO
from documind.domain.ports import Embedder, ObjectStore, VectorStore
from documind.ingestion.chunker import make_chunker_version
from documind.ingestion.embedder import make_embedding_model_id
from documind.ingestion.validators import (
    CONTENT_TYPES,
    AsyncReadableFile,
    StagedUpload,
    stage_upload_preflight,
    validate_file_bytes,
)
from documind.retrieval.vector_store import make_collection_name
from documind.storage.repositories import DocumentRepository

logger = get_logger(__name__)

# Bounded per-process upload concurrency semaphore
_upload_semaphores: dict[int, asyncio.Semaphore] = {}


def _get_upload_semaphore(limit: int) -> asyncio.Semaphore:
    sem = _upload_semaphores.get(limit)
    if sem is None:
        sem = asyncio.Semaphore(limit)
        _upload_semaphores[limit] = sem
    return sem


class DocumentService:
    """Coordinates secure multi-file upload preflight, deduplication, and document queries."""

    def __init__(
        self,
        repo: DocumentRepository,
        object_store: ObjectStore,
        settings: Settings,
    ) -> None:
        self._repo = repo
        self._store = object_store
        self._settings = settings

    async def upload_documents(
        self,
        *,
        workspace_id: UUID,
        uploader_id: UUID,
        files: list[AsyncReadableFile],
    ) -> tuple[list[tuple[DocumentDTO, IngestionJobDTO]], list[tuple[str, str, str]]]:
        """Run two-pass preflight staging and independent per-file persistence.

        Pass 1 bounds memory/disk across the entire batch (25 MB/file, 50 MB total)
        before any MinIO write or DB commit occurs.
        Pass 2 validates and persists each staged file independently.
        """
        if not files:
            raise ValidationError("EMPTY_UPLOAD", "At least one file is required.")

        if len(files) > self._settings.max_files_per_upload:
            raise ValidationError(
                "TOO_MANY_FILES",
                f"Maximum {self._settings.max_files_per_upload} files allowed per request.",
            )

        semaphore = _get_upload_semaphore(self._settings.max_concurrent_uploads)
        staged: list[StagedUpload] = []
        try:
            async with semaphore:
                # Pass 1: Bounded preflight staging (zero MinIO/DB side effects)
                remaining_request_bytes = self._settings.max_request_upload_bytes
                for upload in files:
                    part = await stage_upload_preflight(
                        upload,
                        max_file_bytes=self._settings.max_upload_bytes,
                        remaining_request_bytes=remaining_request_bytes,
                    )
                    staged.append(part)
                    remaining_request_bytes -= part.size_bytes

                # Pass 2: Independent per-file validation & persistence
                accepted: list[tuple[DocumentDTO, IngestionJobDTO]] = []
                rejected: list[tuple[str, str, str]] = []
                first_error: DocuMindError | None = None

                await self._store.ensure_bucket()

                for part in staged:
                    try:
                        data = part.read_bytes()
                        kind = validate_file_bytes(
                            part.filename,
                            data,
                            max_upload_bytes=self._settings.max_upload_bytes,
                        )
                        existing = await self._repo.get_active_by_sha256(
                            workspace_id=workspace_id, sha256=part.sha256
                        )
                        if existing is not None:
                            raise DocuMindError(
                                code="DOCUMENT_ALREADY_EXISTS",
                                message="This document already exists in the workspace.",
                                status_code=409,
                            )

                        doc_id = uuid4()
                        storage_key = f"workspaces/{workspace_id}/{doc_id}/original"
                        await self._store.put(
                            key=storage_key,
                            data=data,
                            content_type=CONTENT_TYPES[kind],
                        )
                        try:
                            doc, job = await self._repo.create_with_job(
                                doc_id=doc_id,
                                workspace_id=workspace_id,
                                uploader_id=uploader_id,
                                kind=kind,
                                filename=part.filename,
                                size_bytes=part.size_bytes,
                                sha256=part.sha256,
                                storage_key=storage_key,
                            )
                        except Exception:
                            # Compensating cleanup so failed/raced DB inserts leave no MinIO orphan
                            await self._store.delete(storage_key)
                            raise

                        logger.info(
                            "document_queued",
                            document_id=str(doc.id),
                            workspace_id=str(workspace_id),
                            job_id=str(job.id),
                            kind=kind,
                            size_bytes=part.size_bytes,
                        )
                        accepted.append((doc, job))
                    except DocuMindError as exc:
                        if first_error is None:
                            first_error = exc
                        rejected.append((part.filename, exc.code, exc.message))
                    finally:
                        part.close()

                if not accepted and first_error is not None:
                    raise first_error

                return accepted, rejected
        finally:
            for part in staged:
                part.close()
            for upload in files:
                with contextlib.suppress(Exception):
                    await upload.close()

    async def list_documents(
        self, workspace_id: UUID, *, limit: int = 20, offset: int = 0
    ) -> tuple[list[DocumentDTO], int]:
        """List non-deleted documents in an authorized workspace."""
        return await self._repo.list_for_workspace(workspace_id, limit=limit, offset=offset)

    async def get_document(self, document_id: UUID, user_id: UUID) -> DocumentDTO:
        """Fetch document only if user belongs to its workspace; otherwise 404."""
        doc = await self._repo.get_for_member(document_id=document_id, user_id=user_id)
        if doc is None:
            raise NotFoundError("Document not found")
        return doc

    async def get_download_url(
        self, document_id: UUID, user_id: UUID
    ) -> tuple[str, int, str | None]:
        """Generate a short-lived pre-signed download URL for an authorized document."""
        doc = await self.get_document(document_id=document_id, user_id=user_id)
        ttl = self._settings.signed_url_ttl_seconds
        url = await self._store.signed_url(doc.storage_key, ttl, filename=doc.filename)
        return url, ttl, doc.filename

    async def retry_document(
        self, document_id: UUID, user_id: UUID
    ) -> tuple[DocumentDTO, IngestionJobDTO]:
        """Retry a failed document if user is a member of its workspace."""
        doc, job = await self._repo.retry_failed(document_id=document_id, user_id=user_id)
        logger.info(
            "document_retry_queued",
            document_id=str(doc.id),
            workspace_id=str(doc.workspace_id),
            job_id=str(job.id),
        )
        return doc, job

    async def delete_document(
        self, document_id: UUID, user_id: UUID
    ) -> tuple[DocumentDTO, IngestionJobDTO]:
        """Soft-delete document immediately and queue idempotent cleanup."""
        doc, job = await self._repo.request_delete(document_id=document_id, user_id=user_id)
        logger.info(
            "document_delete_queued",
            document_id=str(doc.id),
            workspace_id=str(doc.workspace_id),
            job_id=str(job.id),
            status=doc.status,
        )
        return doc, job

    async def reindex_workspace(self, workspace_id: UUID, user_id: UUID) -> list[tuple[UUID, UUID]]:
        """Queue reindex jobs for workspace documents needing current embedding/chunker."""
        target_model = make_embedding_model_id(
            self._settings.embedding_provider,
            self._settings.embedding_model,
            self._settings.embedding_model_version,
        )
        chunker_version = make_chunker_version(
            self._settings.chunk_size, self._settings.chunk_overlap
        )
        queued = await self._repo.queue_workspace_reindex(
            workspace_id=workspace_id,
            user_id=user_id,
            target_model=target_model,
            target_dim=self._settings.embedding_dim,
            chunker_version=chunker_version,
        )
        logger.info(
            "workspace_reindex_queued",
            workspace_id=str(workspace_id),
            queued_count=len(queued),
            target_model=target_model,
            target_dim=self._settings.embedding_dim,
        )
        return queued

    async def query_workspace_vectors(
        self,
        *,
        workspace_id: UUID,
        query_text: str,
        top_k: int,
        embedder: Embedder,
        vector_store: VectorStore,
    ) -> list[tuple[ChunkDraft, float]]:
        """Query the workspace's active Chroma collection and filter via PostgreSQL truth."""
        active_model, _active_ver, active_dim = await self._repo.get_workspace_active_embedding(
            workspace_id
        )
        if active_model is None or active_dim is None:
            return []
        if active_model != embedder.model or int(active_dim) != embedder.dim:
            return []

        collection_name = make_collection_name(
            workspace_id, model_id=active_model, dim=int(active_dim)
        )
        query_vec = (await embedder.embed([query_text]))[0]
        hits = await vector_store.query(
            str(workspace_id), query_vec, top_k, collection_name=collection_name
        )
        if not hits:
            return []

        score_by_id = {UUID(h.chunk_id): h.score for h in hits}
        verified_chunks = await self._repo.verify_active_chunks(
            workspace_id, list(score_by_id.keys())
        )
        return [(chunk, score_by_id[chunk.id]) for chunk in verified_chunks]
