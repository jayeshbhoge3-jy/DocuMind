"""Document upload, status, download, and retry API routes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, File, Query, Request, UploadFile, status

from documind.api.deps import (
    ActiveWorkspace,
    AppSettings,
    CurrentUser,
    DbSession,
    verify_csrf_origin,
)
from documind.api.schemas import (
    DocumentDeleteResponse,
    DocumentDownloadResponse,
    DocumentListResponse,
    DocumentResponse,
    DocumentUploadBatchResponse,
    DocumentUploadErrorItem,
    DocumentUploadItemResponse,
    WorkspaceReindexResponse,
)
from documind.core.errors import PayloadTooLargeError
from documind.domain.models import DocumentDTO
from documind.domain.ports import ObjectStore
from documind.ingestion.validators import AsyncReadableFile
from documind.services.document_service import DocumentService
from documind.storage.object_store import S3ObjectStore
from documind.storage.repositories import DocumentRepository

router = APIRouter(tags=["documents"])

_MULTIPART_OVERHEAD_BYTES = 1024 * 1024  # 1 MB allowance for multipart headers/boundaries


def get_object_store(settings: AppSettings) -> ObjectStore:
    """Build S3ObjectStore configured from validated settings."""
    return S3ObjectStore(
        endpoint_url=settings.object_store_endpoint,
        public_endpoint_url=settings.effective_object_store_public_endpoint,
        bucket=settings.object_store_bucket,
        access_key=settings.object_store_access_key,
        secret_key=settings.object_store_secret_key,
        region=settings.object_store_region,
        addressing_style=settings.object_store_addressing_style,
        use_iam_role=settings.object_store_use_iam_role,
    )


ObjectStoreDep = Annotated[ObjectStore, Depends(get_object_store)]


def _to_document_response(doc: DocumentDTO) -> DocumentResponse:
    return DocumentResponse(
        id=doc.id,
        workspace_id=doc.workspace_id,
        kind=doc.kind,
        filename=doc.filename,
        size_bytes=doc.size_bytes,
        status=doc.status,
        stage=doc.latest_stage,
        error_code=doc.error_code,
        error_detail=doc.latest_error_detail,
        created_at=doc.created_at,
    )


@router.post(
    "/workspaces/{workspace_id}/documents",
    response_model=DocumentUploadBatchResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(verify_csrf_origin)],
)
async def upload_documents(
    request: Request,
    workspace: ActiveWorkspace,
    current_user: CurrentUser,
    session: DbSession,
    settings: AppSettings,
    files: Annotated[list[UploadFile], File(...)],
    object_store: ObjectStoreDep,
) -> DocumentUploadBatchResponse:
    """Upload one or more PDF/DOCX documents to an authorized workspace."""
    content_length = request.headers.get("content-length")
    if (
        content_length is not None
        and content_length.isdigit()
        and int(content_length) > settings.max_request_upload_bytes + _MULTIPART_OVERHEAD_BYTES
    ):
        raise PayloadTooLargeError("Total upload request exceeds maximum allowed size.")

    service = DocumentService(DocumentRepository(session), object_store, settings)
    readable_files: Sequence[AsyncReadableFile] = files
    accepted, rejected = await service.upload_documents(
        workspace_id=workspace.id,
        uploader_id=current_user.id,
        files=list(readable_files),
    )

    return DocumentUploadBatchResponse(
        documents=[
            DocumentUploadItemResponse(
                document_id=doc.id,
                job_id=job.id,
                filename=doc.filename or "document",
                kind=doc.kind,
                size_bytes=doc.size_bytes or 0,
                status=doc.status,
            )
            for doc, job in accepted
        ],
        errors=[
            DocumentUploadErrorItem(filename=fn, code=code, message=msg)
            for fn, code, msg in rejected
        ],
    )


@router.get(
    "/workspaces/{workspace_id}/documents",
    response_model=DocumentListResponse,
)
async def list_workspace_documents(
    workspace: ActiveWorkspace,
    session: DbSession,
    settings: AppSettings,
    object_store: ObjectStoreDep,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> DocumentListResponse:
    """List documents inside an authorized workspace."""
    service = DocumentService(DocumentRepository(session), object_store, settings)
    items, total = await service.list_documents(workspace.id, limit=limit, offset=offset)
    return DocumentListResponse(
        items=[_to_document_response(d) for d in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/documents/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: UUID,
    current_user: CurrentUser,
    session: DbSession,
    settings: AppSettings,
    object_store: ObjectStoreDep,
) -> DocumentResponse:
    """Get document status and metadata; returns 404 for non-members."""
    service = DocumentService(DocumentRepository(session), object_store, settings)
    doc = await service.get_document(document_id=document_id, user_id=current_user.id)
    return _to_document_response(doc)


@router.get("/documents/{document_id}/file", response_model=DocumentDownloadResponse)
async def get_document_file(
    document_id: UUID,
    current_user: CurrentUser,
    session: DbSession,
    settings: AppSettings,
    object_store: ObjectStoreDep,
) -> DocumentDownloadResponse:
    """Return a short-lived pre-signed attachment URL for the original file."""
    service = DocumentService(DocumentRepository(session), object_store, settings)
    url, ttl, filename = await service.get_download_url(
        document_id=document_id, user_id=current_user.id
    )
    return DocumentDownloadResponse(url=url, expires_in_seconds=ttl, filename=filename)


@router.post(
    "/documents/{document_id}/retry",
    response_model=DocumentUploadItemResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(verify_csrf_origin)],
)
async def retry_document(
    document_id: UUID,
    current_user: CurrentUser,
    session: DbSession,
    settings: AppSettings,
    object_store: ObjectStoreDep,
) -> DocumentUploadItemResponse:
    """Retry ingestion for a failed document; preserves previous job history."""
    service = DocumentService(DocumentRepository(session), object_store, settings)
    doc, job = await service.retry_document(document_id=document_id, user_id=current_user.id)
    return DocumentUploadItemResponse(
        document_id=doc.id,
        job_id=job.id,
        filename=doc.filename or "document",
        kind=doc.kind,
        size_bytes=doc.size_bytes or 0,
        status=doc.status,
    )


@router.delete(
    "/documents/{document_id}",
    response_model=DocumentDeleteResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(verify_csrf_origin)],
)
async def delete_document(
    document_id: UUID,
    current_user: CurrentUser,
    session: DbSession,
    settings: AppSettings,
    object_store: ObjectStoreDep,
) -> DocumentDeleteResponse:
    """Soft-delete a document immediately and enqueue async vector/storage cleanup."""
    service = DocumentService(DocumentRepository(session), object_store, settings)
    doc, job = await service.delete_document(document_id=document_id, user_id=current_user.id)
    return DocumentDeleteResponse(document_id=doc.id, job_id=job.id, status=doc.status)


@router.post(
    "/workspaces/{workspace_id}/reindex",
    response_model=WorkspaceReindexResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(verify_csrf_origin)],
)
async def reindex_workspace(
    workspace: ActiveWorkspace,
    current_user: CurrentUser,
    session: DbSession,
    settings: AppSettings,
    object_store: ObjectStoreDep,
) -> WorkspaceReindexResponse:
    """Queue non-destructive re-indexing for workspace documents with stale embeddings."""
    service = DocumentService(DocumentRepository(session), object_store, settings)
    queued = await service.reindex_workspace(workspace_id=workspace.id, user_id=current_user.id)
    return WorkspaceReindexResponse(
        workspace_id=workspace.id,
        queued_documents=len(queued),
        job_ids=[job_id for _doc_id, job_id in queued],
    )
