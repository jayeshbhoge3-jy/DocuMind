import { useMemo, useRef, useState, type ChangeEvent, type DragEvent } from "react";
import { ApiError, getDocumentDownloadUrl } from "../api/client";
import type { DocumentResponse, DocumentUploadErrorItem } from "../api/types";
import {
  useDeleteDocumentMutation,
  useDocumentsQuery,
  useReindexWorkspaceMutation,
  useRetryDocumentMutation,
  useUploadDocumentsMutation,
} from "../state/workspaceHooks";
import { isSafeHttpUrl } from "../utils/markdown";

interface DocumentsPanelProps {
  workspaceId: string | null;
  variant?: "compact" | "library";
}

type StatusFilter = "all" | "indexed" | "processing" | "failed";
type KindFilter = "all" | "pdf" | "docx";
type SortOrder = "newest" | "oldest" | "name" | "size";

function formatBytes(bytes: number | null): string {
  if (bytes === null || bytes < 0) {
    return "";
  }
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatDate(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return "";
  }
  return date.toLocaleDateString(undefined, {
    month: "short",
    day: "numeric",
    year: "numeric",
  });
}

function statusBadgeClass(status: string): string {
  switch (status) {
    case "indexed":
      return "badge-success";
    case "failed":
      return "badge-danger";
    case "processing":
    case "queued":
      return "badge-info";
    default:
      return "badge-neutral";
  }
}

function UploadCloudIcon() {
  return (
    <svg
      aria-hidden="true"
      width="22"
      height="22"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <path d="M12 16V8" />
      <path d="m8.5 11.5 3.5-3.5 3.5 3.5" />
      <path d="M20 16.5a4.5 4.5 0 0 0-1.4-8.78A6 6 0 0 0 7 6.8a4.5 4.5 0 0 0-1 8.88" />
    </svg>
  );
}

export function DocumentsPanel({
  workspaceId,
  variant = "compact",
}: DocumentsPanelProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<number | null>(null);
  const [scopedError, setScopedError] = useState<{ workspaceId: string; message: string } | null>(
    null,
  );
  const [scopedStatus, setScopedStatus] = useState<{ workspaceId: string; message: string } | null>(
    null,
  );
  const [scopedConfirmDelete, setScopedConfirmDelete] = useState<{
    workspaceId: string;
    docId: string;
  } | null>(null);
  const [pendingDocId, setPendingDocId] = useState<string | null>(null);
  const [rejectedFiles, setRejectedFiles] = useState<DocumentUploadErrorItem[]>([]);

  const [searchQuery, setSearchQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState<StatusFilter>("all");
  const [kindFilter, setKindFilter] = useState<KindFilter>("all");
  const [sortOrder, setSortOrder] = useState<SortOrder>("newest");

  const docsQuery = useDocumentsQuery(workspaceId);
  const uploadMutation = useUploadDocumentsMutation(workspaceId);
  const retryMutation = useRetryDocumentMutation(workspaceId);
  const deleteMutation = useDeleteDocumentMutation(workspaceId);
  const reindexMutation = useReindexWorkspaceMutation(workspaceId);

  const docs = useMemo(() => docsQuery.data?.items ?? [], [docsQuery.data?.items]);
  const totalDocs = docsQuery.data?.total ?? docs.length;

  const summary = useMemo(() => {
    let indexed = 0;
    let processing = 0;
    let failed = 0;
    for (const d of docs) {
      if (d.status === "indexed") {
        indexed += 1;
      } else if (d.status === "queued" || d.status === "processing") {
        processing += 1;
      } else if (d.status === "failed") {
        failed += 1;
      }
    }
    return { indexed, processing, failed };
  }, [docs]);

  const filteredDocs = useMemo(() => {
    const query = searchQuery.trim().toLowerCase();
    const filtered = docs.filter((doc) => {
      if (statusFilter === "indexed" && doc.status !== "indexed") {
        return false;
      }
      if (
        statusFilter === "processing" &&
        doc.status !== "queued" &&
        doc.status !== "processing"
      ) {
        return false;
      }
      if (statusFilter === "failed" && doc.status !== "failed") {
        return false;
      }
      if (kindFilter !== "all" && doc.kind.toLowerCase() !== kindFilter) {
        return false;
      }
      if (query) {
        const hay = `${doc.filename ?? ""} ${doc.kind} ${doc.status} ${doc.error_code ?? ""}`.toLowerCase();
        if (!hay.includes(query)) {
          return false;
        }
      }
      return true;
    });

    const sorted = [...filtered];
    sorted.sort((a, b) => {
      switch (sortOrder) {
        case "oldest":
          return new Date(a.created_at).getTime() - new Date(b.created_at).getTime();
        case "name":
          return (a.filename ?? "").localeCompare(b.filename ?? "");
        case "size":
          return (b.size_bytes ?? -1) - (a.size_bytes ?? -1);
        case "newest":
        default:
          return new Date(b.created_at).getTime() - new Date(a.created_at).getTime();
      }
    });
    return sorted;
  }, [docs, kindFilter, searchQuery, sortOrder, statusFilter]);

  const hasActiveFilters =
    Boolean(searchQuery.trim()) || statusFilter !== "all" || kindFilter !== "all";

  const actionError =
    workspaceId && scopedError?.workspaceId === workspaceId ? scopedError.message : null;
  const actionStatus =
    workspaceId && scopedStatus?.workspaceId === workspaceId ? scopedStatus.message : null;
  const confirmDeleteId =
    workspaceId && scopedConfirmDelete?.workspaceId === workspaceId
      ? scopedConfirmDelete.docId
      : null;

  function setError(message: string | null) {
    setScopedError(workspaceId && message ? { workspaceId, message } : null);
  }

  function setStatus(message: string | null) {
    setScopedStatus(workspaceId && message ? { workspaceId, message } : null);
  }

  async function handleFiles(fileList: FileList | null) {
    if (!workspaceId || !fileList || fileList.length === 0) {
      return;
    }
    const files = Array.from(fileList);
    setError(null);
    setStatus(null);
    setRejectedFiles([]);
    setUploadProgress(0);
    try {
      const result = await uploadMutation.mutateAsync({
        files,
        onProgress: (pct) => setUploadProgress(pct),
      });
      if (result.documents.length > 0) {
        setStatus(`Queued ${result.documents.length} document(s) for indexing.`);
      }
      if (result.errors.length > 0) {
        setRejectedFiles(result.errors);
      }
    } catch (err) {
      if (err instanceof ApiError) {
        setError(`${err.code}: ${err.message}`);
      } else {
        setError("Document upload failed.");
      }
    } finally {
      setUploadProgress(null);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
    }
  }

  function onFileChange(event: ChangeEvent<HTMLInputElement>) {
    void handleFiles(event.target.files);
  }

  function onDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setIsDragging(false);
    void handleFiles(event.dataTransfer.files);
  }

  async function handleRetry(doc: DocumentResponse) {
    setError(null);
    setStatus(null);
    setPendingDocId(doc.id);
    try {
      await retryMutation.mutateAsync(doc.id);
      setStatus(`Queued retry for ${doc.filename || "document"}.`);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to retry document.");
    } finally {
      setPendingDocId(null);
    }
  }

  async function handleConfirmDelete(doc: DocumentResponse) {
    setError(null);
    setStatus(null);
    setPendingDocId(doc.id);
    try {
      await deleteMutation.mutateAsync(doc.id);
      setScopedConfirmDelete(null);
      setStatus(`Deleted ${doc.filename || "document"}.`);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to delete document.");
    } finally {
      setPendingDocId(null);
    }
  }

  async function handleDownload(doc: DocumentResponse) {
    setError(null);
    try {
      const dl = await getDocumentDownloadUrl(doc.id);
      if (!isSafeHttpUrl(dl.url)) {
        setError("Received an unsafe download URL from server.");
        return;
      }
      window.open(dl.url, "_blank", "noopener,noreferrer");
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to get download link.");
    }
  }

  async function handleReindex() {
    if (!workspaceId) {
      return;
    }
    setError(null);
    setStatus(null);
    try {
      const result = await reindexMutation.mutateAsync();
      if (result.queued_documents > 0) {
        setStatus(`Queued ${result.queued_documents} document(s) for reindexing.`);
      } else {
        setStatus("All workspace documents are already up to date.");
      }
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to start workspace reindex.");
    }
  }

  if (!workspaceId) {
    return (
      <div className="panel-empty">Select or create a workspace to manage documents.</div>
    );
  }

  const isLibrary = variant === "library";

  return (
    <div className={isLibrary ? "orbital-view-stack" : "docs-compact-stack"}>
      {isLibrary && (
        <section className="glass-panel view-hero-card">
          <div className="view-hero-copy">
            <div className="view-eyebrow">Knowledge Ingestion</div>
            <h1 className="view-title">Document Library</h1>
            <p className="view-subtitle">
              Upload PDF and DOCX files, monitor extraction and indexing stages, and manage source
              documents for hybrid retrieval.
            </p>
          </div>
          <div className="view-hero-actions">
            <div className="doc-stat-pills">
              <span className="badge badge-neutral">{totalDocs} total</span>
              <span className="badge badge-success">{summary.indexed} indexed</span>
              {summary.processing > 0 && (
                <span className="badge badge-info">{summary.processing} processing</span>
              )}
              {summary.failed > 0 && (
                <span className="badge badge-danger">{summary.failed} failed</span>
              )}
            </div>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={reindexMutation.isPending || docs.length === 0}
              aria-busy={reindexMutation.isPending}
              onClick={() => void handleReindex()}
            >
              {reindexMutation.isPending ? "Reindexing..." : "Reindex workspace"}
            </button>
          </div>
        </section>
      )}

      <div className={isLibrary ? "glass-panel docs-library-surface" : "docs-compact-stack"}>
        <div
          className={`dropzone ${isLibrary ? "dropzone-library" : ""} ${isDragging ? "dragging" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={onDrop}
          onClick={() => fileInputRef.current?.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              fileInputRef.current?.click();
            }
          }}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.docx,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            multiple
            onChange={onFileChange}
            aria-label="Upload PDF or DOCX documents"
            style={{ display: "none" }}
          />
          <div className="dropzone-icon" aria-hidden="true">
            <UploadCloudIcon />
          </div>
          <div className="dropzone-title">Upload PDF or DOCX files</div>
          <div className="dropzone-subtitle">
            Drag and drop or click to select multiple files
          </div>
        </div>

        {uploadProgress !== null && (
          <div aria-label="Upload progress" className="upload-progress-box">
            <div className="upload-progress-head">
              <span>Uploading files...</span>
              <span>{uploadProgress}%</span>
            </div>
            <div className="progress-track">
              <div className="progress-bar" style={{ width: `${uploadProgress}%` }} />
            </div>
          </div>
        )}

        {!isLibrary && (
          <div className="docs-compact-bar">
            <span className="docs-count-label">
              {docs.length} {docs.length === 1 ? "document" : "documents"}
            </span>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={reindexMutation.isPending || docs.length === 0}
              aria-busy={reindexMutation.isPending}
              onClick={() => void handleReindex()}
            >
              {reindexMutation.isPending ? "Reindexing..." : "Reindex workspace"}
            </button>
          </div>
        )}

        {actionStatus && (
          <div className="banner banner-success" role="status">
            <span>{actionStatus}</span>
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={() => setStatus(null)}
            >
              Dismiss
            </button>
          </div>
        )}

        {actionError && (
          <div className="banner banner-error" role="alert">
            <span>{actionError}</span>
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={() => setError(null)}
            >
              Dismiss
            </button>
          </div>
        )}

        {rejectedFiles.length > 0 && (
          <div className="banner banner-warning" role="alert">
            <div style={{ display: "flex", flexDirection: "column", gap: "4px" }}>
              <strong>Some files were rejected:</strong>
              {rejectedFiles.map((item, idx) => (
                <div key={`${item.filename}-${idx}`} style={{ fontSize: "12px" }}>
                  <code>{item.filename}</code> — {item.code}: {item.message}
                </div>
              ))}
            </div>
          </div>
        )}

        {(isLibrary || docs.length > 0) && (
          <div className={isLibrary ? "docs-toolbar" : "docs-toolbar docs-toolbar-compact"}>
            <div className="docs-search-wrap">
              <input
                type="search"
                className="input docs-search-input"
                placeholder="Search documents by filename or error..."
                aria-label="Search documents"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
              />
              {searchQuery && (
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  aria-label="Clear document search"
                  onClick={() => setSearchQuery("")}
                >
                  Clear
                </button>
              )}
            </div>

            <div className="docs-filter-controls">
              <select
                className="input docs-select"
                aria-label="Filter by status"
                value={statusFilter}
                onChange={(e) => setStatusFilter(e.target.value as StatusFilter)}
              >
                <option value="all">All statuses</option>
                <option value="indexed">Indexed</option>
                <option value="processing">Processing</option>
                <option value="failed">Failed</option>
              </select>

              {isLibrary && (
                <select
                  className="input docs-select"
                  aria-label="Filter by file type"
                  value={kindFilter}
                  onChange={(e) => setKindFilter(e.target.value as KindFilter)}
                >
                  <option value="all">All types</option>
                  <option value="pdf">PDF</option>
                  <option value="docx">DOCX</option>
                </select>
              )}

              <select
                className="input docs-select"
                aria-label="Sort documents"
                value={sortOrder}
                onChange={(e) => setSortOrder(e.target.value as SortOrder)}
              >
                <option value="newest">Newest first</option>
                <option value="oldest">Oldest first</option>
                <option value="name">Name (A–Z)</option>
                <option value="size">Largest first</option>
              </select>
            </div>
          </div>
        )}

        {hasActiveFilters && docs.length > 0 && (
          <div className="docs-filter-summary">
            <span>
              Showing {filteredDocs.length} of {docs.length} loaded documents
            </span>
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={() => {
                setSearchQuery("");
                setStatusFilter("all");
                setKindFilter("all");
              }}
            >
              Reset filters
            </button>
          </div>
        )}

        {docsQuery.isLoading ? (
          <div className="panel-empty">Loading documents...</div>
        ) : docsQuery.isError ? (
          <div className="banner banner-error" role="alert">
            Failed to load workspace documents.
          </div>
        ) : docs.length === 0 ? (
          <div className="panel-empty">
            No documents uploaded yet. Upload PDF or DOCX files to ground chat answers.
          </div>
        ) : filteredDocs.length === 0 ? (
          <div className="panel-empty">
            No documents match your current search or filter criteria.
          </div>
        ) : (
          <div className={isLibrary ? "doc-library-grid" : "doc-compact-list"}>
            {filteredDocs.map((doc) => {
              const sizeText = formatBytes(doc.size_bytes);
              const dateText = formatDate(doc.created_at);
              return (
                <article
                  key={doc.id}
                  className={`doc-card ${isLibrary ? "doc-library-card" : ""}`}
                  data-testid={`document-card-${doc.id}`}
                >
                  <div className="doc-card-head">
                    <div className="doc-card-title-wrap">
                      <div className="doc-card-title" title={doc.filename ?? doc.id}>
                        {doc.filename || "Untitled document"}
                      </div>
                      <div className="doc-card-meta">
                        <span className="doc-kind-pill">{doc.kind.toUpperCase()}</span>
                        {sizeText && <span>{sizeText}</span>}
                        {dateText && <span>{dateText}</span>}
                        {doc.stage && doc.status === "processing" && (
                          <span className="doc-stage-text">stage: {doc.stage}</span>
                        )}
                      </div>
                    </div>
                    <span className={`badge ${statusBadgeClass(doc.status)}`}>{doc.status}</span>
                  </div>

                  {doc.status === "failed" && (doc.error_code || doc.error_detail) && (
                    <div className="doc-error-callout">
                      <strong>{doc.error_code || "INGESTION_ERROR"}:</strong>{" "}
                      {doc.error_detail || "Processing failed."}
                    </div>
                  )}

                  <div className="doc-card-actions">
                    {doc.status === "failed" && (
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        disabled={retryMutation.isPending && pendingDocId === doc.id}
                        aria-busy={retryMutation.isPending && pendingDocId === doc.id}
                        onClick={() => void handleRetry(doc)}
                      >
                        {retryMutation.isPending && pendingDocId === doc.id ? "Retrying..." : "Retry"}
                      </button>
                    )}
                    {doc.status !== "deleted" && (
                      <>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={() => void handleDownload(doc)}
                        >
                          Download
                        </button>
                        {confirmDeleteId === doc.id ? (
                          <div
                            role="group"
                            aria-label={`Confirm deletion of ${doc.filename || "document"}`}
                            className="doc-delete-confirm"
                          >
                            <span className="doc-delete-prompt">Delete?</span>
                            <button
                              type="button"
                              className="btn btn-danger btn-sm"
                              disabled={deleteMutation.isPending && pendingDocId === doc.id}
                              aria-busy={deleteMutation.isPending && pendingDocId === doc.id}
                              onClick={() => void handleConfirmDelete(doc)}
                            >
                              {deleteMutation.isPending && pendingDocId === doc.id
                                ? "Deleting..."
                                : "Confirm delete"}
                            </button>
                            <button
                              type="button"
                              className="btn btn-ghost btn-sm"
                              disabled={deleteMutation.isPending && pendingDocId === doc.id}
                              onClick={() => setScopedConfirmDelete(null)}
                            >
                              Cancel
                            </button>
                          </div>
                        ) : (
                          <button
                            type="button"
                            className="btn btn-danger btn-sm"
                            disabled={deleteMutation.isPending && pendingDocId === doc.id}
                            onClick={() =>
                              setScopedConfirmDelete(
                                workspaceId ? { workspaceId, docId: doc.id } : null,
                              )
                            }
                          >
                            Delete
                          </button>
                        )}
                      </>
                    )}
                  </div>
                </article>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
