import type {
  ConversationSummaryResponse,
  DocumentResponse,
  WorkspaceResponse,
} from "../api/types";
import { useConversationsQuery, useDocumentsQuery } from "../state/workspaceHooks";
import type { AppView } from "../utils/conversationGroups";

interface DashboardViewProps {
  workspace: WorkspaceResponse | null;
  workspacesCount: number;
  onNavigateView: (view: AppView) => void;
  onOpenConversation: (conversationId: string) => void;
  onStartNewChat: () => void;
}

function formatBytes(bytes: number | null): string {
  if (bytes === null || bytes < 0) {
    return "—";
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
    return "—";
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

export function DashboardView({
  workspace,
  workspacesCount,
  onNavigateView,
  onOpenConversation,
  onStartNewChat,
}: DashboardViewProps) {
  const workspaceId = workspace?.id ?? null;
  const docsQuery = useDocumentsQuery(workspaceId);
  const convsQuery = useConversationsQuery(workspaceId);

  const docs: DocumentResponse[] = docsQuery.data?.items ?? [];
  const totalDocs = docsQuery.data?.total ?? docs.length;
  const indexedDocs = docs.filter((d) => d.status === "indexed").length;
  const processingDocs = docs.filter(
    (d) => d.status === "queued" || d.status === "processing",
  ).length;
  const failedDocs = docs.filter((d) => d.status === "failed").length;

  const conversations: ConversationSummaryResponse[] = convsQuery.data?.items ?? [];
  const totalConversations =
    typeof convsQuery.data?.total === "number"
      ? convsQuery.data.total
      : conversations.length;

  const recentDocs = [...docs]
    .sort((a, b) => new Date(b.created_at).getTime() - new Date(a.created_at).getTime())
    .slice(0, 5);

  const recentConversations = [...conversations]
    .sort((a, b) => new Date(b.updated_at).getTime() - new Date(a.updated_at).getTime())
    .slice(0, 5);

  const docsSampleTruncated = totalDocs > docs.length;

  return (
    <div className="orbital-view-stack">
      <section className="glass-panel view-hero-card">
        <div className="view-hero-copy">
          <div className="view-eyebrow">Workspace Telemetry</div>
          <h1 className="view-title">Dashboard</h1>
          <p className="view-subtitle">
            {workspace
              ? `Live ingestion metrics, document readiness, and recent inquiry activity for ${workspace.name}.`
              : "Select or create a workspace to view document metrics and activity."}
          </p>
        </div>
        <div className="view-hero-actions">
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => onNavigateView("documents")}
          >
            Upload Documents
          </button>
          <button
            type="button"
            className="btn btn-primary btn-sm"
            onClick={onStartNewChat}
          >
            Start Chat
          </button>
        </div>
      </section>

      {docsQuery.isError && (
        <div className="banner banner-error" role="alert">
          Failed to load document statistics for this workspace.
        </div>
      )}

      <section className="kpi-grid" aria-label="Document intelligence metrics">
        <article className="glass-panel kpi-card">
          <div className="kpi-label">Total Documents</div>
          <div className="kpi-value">{docsQuery.isLoading ? "—" : totalDocs}</div>
          <div className="kpi-meta">
            {docsSampleTruncated
              ? `Latest ${docs.length} loaded of ${totalDocs}`
              : "Across active workspace"}
          </div>
        </article>

        <article className="glass-panel kpi-card kpi-card-success">
          <div className="kpi-label">Processed &amp; Indexed</div>
          <div className="kpi-value">{docsQuery.isLoading ? "—" : indexedDocs}</div>
          <div className="kpi-meta">
            {totalDocs > 0 && !docsSampleTruncated
              ? `${Math.round((indexedDocs / totalDocs) * 100)}% ready for retrieval`
              : "Ready for hybrid search"}
          </div>
        </article>

        <article className="glass-panel kpi-card kpi-card-warning">
          <div className="kpi-label">Processing / Failed</div>
          <div className="kpi-value">
            {docsQuery.isLoading ? "—" : processingDocs + failedDocs}
          </div>
          <div className="kpi-meta">
            {processingDocs} active · {failedDocs} failed
          </div>
        </article>

        <article className="glass-panel kpi-card kpi-card-accent">
          <div className="kpi-label">Conversations</div>
          <div className="kpi-value">{convsQuery.isLoading ? "—" : totalConversations}</div>
          <div className="kpi-meta">
            {workspacesCount} {workspacesCount === 1 ? "workspace" : "workspaces"} available
          </div>
        </article>
      </section>

      {workspace && (
        <section className="glass-panel overview-strip" aria-label="Workspace overview">
          <div className="overview-item">
            <span className="overview-label">Active Workspace</span>
            <strong className="overview-value">{workspace.name}</strong>
          </div>
          <div className="overview-item">
            <span className="overview-label">Role</span>
            <span className="badge badge-info">{workspace.role}</span>
          </div>
          <div className="overview-item">
            <span className="overview-label">Index Version</span>
            <span className="overview-mono">v{workspace.index_version}</span>
          </div>
          <div className="overview-item">
            <span className="overview-label">Created</span>
            <span className="overview-value-muted">{formatDate(workspace.created_at)}</span>
          </div>
          <div className="overview-action">
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={() => onNavigateView("workspaces")}
            >
              Manage Workspaces
            </button>
          </div>
        </section>
      )}

      <div className="dashboard-columns">
        <section className="glass-panel panel-card" aria-label="Recent documents">
          <div className="panel-card-header">
            <div>
              <h2 className="panel-card-title">Recent Documents</h2>
              <p className="panel-card-subtitle">Latest files queued or indexed in this workspace</p>
            </div>
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={() => onNavigateView("documents")}
            >
              View all
            </button>
          </div>

          {docsQuery.isLoading ? (
            <div className="panel-empty">Loading documents...</div>
          ) : recentDocs.length === 0 ? (
            <div className="panel-empty">
              <p style={{ margin: "0 0 10px" }}>No documents uploaded to this workspace yet.</p>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => onNavigateView("documents")}
              >
                Upload PDF or DOCX
              </button>
            </div>
          ) : (
            <div className="panel-list">
              {recentDocs.map((doc) => (
                <div key={doc.id} className="panel-list-row">
                  <div className="panel-list-main">
                    <div className="panel-list-title" title={doc.filename ?? doc.id}>
                      {doc.filename || "Untitled document"}
                    </div>
                    <div className="panel-list-meta">
                      {doc.kind.toUpperCase()} · {formatBytes(doc.size_bytes)} ·{" "}
                      {formatDate(doc.created_at)}
                    </div>
                  </div>
                  <span className={`badge ${statusBadgeClass(doc.status)}`}>{doc.status}</span>
                </div>
              ))}
            </div>
          )}
        </section>

        <section className="glass-panel panel-card" aria-label="Recent conversations">
          <div className="panel-card-header">
            <div>
              <h2 className="panel-card-title">Recent Conversations</h2>
              <p className="panel-card-subtitle">Resume existing grounded Q&amp;A threads</p>
            </div>
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={onStartNewChat}
            >
              New chat
            </button>
          </div>

          {convsQuery.isError ? (
            <div className="banner banner-error" role="alert">
              Failed to load conversation activity.
            </div>
          ) : convsQuery.isLoading ? (
            <div className="panel-empty">Loading conversations...</div>
          ) : recentConversations.length === 0 ? (
            <div className="panel-empty">
              <p style={{ margin: "0 0 10px" }}>No conversations started in this workspace yet.</p>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={onStartNewChat}
              >
                Ask your first question
              </button>
            </div>
          ) : (
            <div className="panel-list">
              {recentConversations.map((conv) => (
                <button
                  key={conv.id}
                  type="button"
                  className="panel-list-row panel-list-row-btn"
                  onClick={() => onOpenConversation(conv.id)}
                >
                  <div className="panel-list-main">
                    <div className="panel-list-title">{conv.title || "Untitled conversation"}</div>
                    <div className="panel-list-meta">
                      {conv.message_count} {conv.message_count === 1 ? "message" : "messages"} ·
                      Updated {formatDate(conv.updated_at)}
                    </div>
                  </div>
                  <span className="badge badge-neutral">Open</span>
                </button>
              ))}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
