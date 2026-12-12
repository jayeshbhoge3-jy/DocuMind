import { useState, type FormEvent } from "react";
import { useQueries, useQueryClient } from "@tanstack/react-query";
import { ApiError, listDocuments, reindexWorkspace } from "../api/client";
import type { WorkspaceResponse } from "../api/types";
import { queryKeys } from "../state/workspaceHooks";
import type { AppView } from "../utils/conversationGroups";

interface WorkspacesViewProps {
  workspaces: WorkspaceResponse[];
  activeWorkspaceId: string | null;
  isCreatingWorkspace: boolean;
  workspaceError: string | null;
  onSelectWorkspace: (workspaceId: string) => void;
  onCreateWorkspace: (name: string) => Promise<void>;
  onNavigateView: (view: AppView) => void;
}

function formatDate(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return "—";
  }
  return date.toLocaleDateString(undefined, {
    month: "short",
    day: "numeric",
    year: "numeric",
  });
}

export function WorkspacesView({
  workspaces,
  activeWorkspaceId,
  isCreatingWorkspace,
  workspaceError,
  onSelectWorkspace,
  onCreateWorkspace,
  onNavigateView,
}: WorkspacesViewProps) {
  const queryClient = useQueryClient();
  const [newName, setNewName] = useState("");
  const [localError, setLocalError] = useState<string | null>(null);
  const [actionStatus, setActionStatus] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [reindexingId, setReindexingId] = useState<string | null>(null);

  const docQueries = useQueries({
    queries: workspaces.map((ws) => ({
      queryKey: queryKeys.documents(ws.id),
      queryFn: () => listDocuments(ws.id, 100, 0),
      enabled: Boolean(ws.id),
    })),
  });

  async function handleCreateSubmit(event: FormEvent) {
    event.preventDefault();
    const trimmed = newName.trim();
    if (!trimmed) {
      setLocalError("Please enter a workspace name.");
      return;
    }
    setLocalError(null);
    setActionError(null);
    setActionStatus(null);
    try {
      await onCreateWorkspace(trimmed);
      setNewName("");
      setActionStatus(`Created workspace "${trimmed}".`);
    } catch {
      // Surface API error via workspaceError prop
    }
  }

  async function handleReindex(ws: WorkspaceResponse) {
    setActionError(null);
    setActionStatus(null);
    setReindexingId(ws.id);
    try {
      const result = await reindexWorkspace(ws.id);
      await queryClient.invalidateQueries({ queryKey: queryKeys.documents(ws.id) });
      await queryClient.invalidateQueries({ queryKey: queryKeys.workspaces });
      if (result.queued_documents > 0) {
        setActionStatus(
          `Queued ${result.queued_documents} document(s) for reindexing in "${ws.name}".`,
        );
      } else {
        setActionStatus(`All documents in "${ws.name}" are already up to date.`);
      }
    } catch (err) {
      setActionError(
        err instanceof ApiError ? err.message : `Failed to reindex "${ws.name}".`,
      );
    } finally {
      setReindexingId(null);
    }
  }

  return (
    <div className="orbital-view-stack">
      <section className="glass-panel view-hero-card">
        <div className="view-hero-copy">
          <div className="view-eyebrow">Isolated Knowledge Enclaves</div>
          <h1 className="view-title">Workspaces</h1>
          <p className="view-subtitle">
            Each workspace isolates uploaded documents, vector/BM25 indexes, and conversation
            threads.
          </p>
        </div>
        <div className="view-hero-actions">
          <span className="badge badge-info">
            {workspaces.length} {workspaces.length === 1 ? "workspace" : "workspaces"}
          </span>
        </div>
      </section>

      <section className="glass-panel workspace-create-card" aria-label="Create workspace">
        <div className="panel-card-header" style={{ marginBottom: "10px" }}>
          <div>
            <h2 className="panel-card-title">Create New Workspace</h2>
            <p className="panel-card-subtitle">
              Spin up a dedicated document and chat environment
            </p>
          </div>
        </div>
        <form onSubmit={(e) => void handleCreateSubmit(e)} className="workspace-create-form">
          <input
            type="text"
            className="input"
            placeholder="e.g. Security Compliance or Product Specs"
            aria-label="Create workspace name"
            value={newName}
            onChange={(e) => {
              setNewName(e.target.value);
              setLocalError(null);
            }}
            disabled={isCreatingWorkspace}
          />
          <button
            type="submit"
            className="btn btn-primary"
            disabled={isCreatingWorkspace || !newName.trim()}
            aria-busy={isCreatingWorkspace}
          >
            {isCreatingWorkspace ? "Creating..." : "Create Workspace"}
          </button>
        </form>
        {(localError || workspaceError) && (
          <div className="banner banner-error" role="alert" style={{ marginTop: "10px" }}>
            <span>{localError ?? workspaceError}</span>
          </div>
        )}
      </section>

      {actionStatus && (
        <div className="banner banner-success" role="status">
          <span>{actionStatus}</span>
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={() => setActionStatus(null)}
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
            onClick={() => setActionError(null)}
          >
            Dismiss
          </button>
        </div>
      )}

      {workspaces.length === 0 ? (
        <div className="glass-panel panel-empty">
          No workspaces yet. Create your first workspace above to upload documents and start
          chatting.
        </div>
      ) : (
        <div className="workspace-card-grid">
          {workspaces.map((ws, idx) => {
            const isActive = ws.id === activeWorkspaceId;
            const docQuery = docQueries[idx];
            const totalDocs = docQuery?.data?.total ?? null;
            const indexedDocs = docQuery?.data?.items
              ? docQuery.data.items.filter((d) => d.status === "indexed").length
              : null;

            return (
              <article
                key={ws.id}
                className={`glass-panel workspace-card ${isActive ? "active" : ""}`}
                data-testid={`workspace-card-${ws.id}`}
              >
                <div className="workspace-card-top">
                  <div className="workspace-card-heading">
                    <h2 className="workspace-card-name">{ws.name}</h2>
                    <div className="workspace-card-badges">
                      {isActive && <span className="badge badge-info">Active</span>}
                      <span className="badge badge-neutral">{ws.role}</span>
                    </div>
                  </div>
                  <span className="workspace-version-pill">v{ws.index_version}</span>
                </div>

                <div className="workspace-card-metrics">
                  <div className="workspace-metric">
                    <span className="workspace-metric-label">Documents</span>
                    <strong className="workspace-metric-value">
                      {docQuery?.isLoading
                        ? "Loading..."
                        : docQuery?.isError
                          ? "Unavailable"
                          : totalDocs ?? 0}
                    </strong>
                  </div>
                  <div className="workspace-metric">
                    <span className="workspace-metric-label">Indexed</span>
                    <strong className="workspace-metric-value">
                      {docQuery?.isLoading
                        ? "—"
                        : docQuery?.isError
                          ? "—"
                          : indexedDocs ?? 0}
                    </strong>
                  </div>
                  <div className="workspace-metric">
                    <span className="workspace-metric-label">Created</span>
                    <span className="workspace-metric-date">{formatDate(ws.created_at)}</span>
                  </div>
                </div>

                <div className="workspace-card-actions">
                  {!isActive && (
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => onSelectWorkspace(ws.id)}
                    >
                      Select
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    onClick={() => {
                      onSelectWorkspace(ws.id);
                      onNavigateView("chat");
                    }}
                  >
                    Open Chat
                  </button>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() => {
                      onSelectWorkspace(ws.id);
                      onNavigateView("documents");
                    }}
                  >
                    Documents
                  </button>
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    disabled={
                      reindexingId === ws.id ||
                      Boolean(docQuery?.data && docQuery.data.total === 0)
                    }
                    aria-busy={reindexingId === ws.id}
                    onClick={() => void handleReindex(ws)}
                  >
                    {reindexingId === ws.id ? "Reindexing..." : "Reindex"}
                  </button>
                </div>
              </article>
            );
          })}
        </div>
      )}
    </div>
  );
}
