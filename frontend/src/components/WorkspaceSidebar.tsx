import { useMemo, useState, type FormEvent } from "react";
import type { ConversationSummaryResponse, WorkspaceResponse } from "../api/types";
import { groupConversationsByDate, type AppView } from "../utils/conversationGroups";

interface WorkspaceSidebarProps {
  userEmail: string;
  workspaces: WorkspaceResponse[];
  activeWorkspaceId: string | null;
  activeView: AppView;
  conversations: ConversationSummaryResponse[];
  conversationsTotal: number | null;
  isLoadingMoreConversations: boolean;
  loadMoreError: string | null;
  activeConversationId: string | null;
  isCreatingWorkspace: boolean;
  workspaceError: string | null;
  isCollapsed: boolean;
  isOpenMobile: boolean;
  onToggleCollapse: () => void;
  onCloseMobile: () => void;
  onNavigateView: (view: AppView) => void;
  onSelectWorkspace: (workspaceId: string) => void;
  onCreateWorkspace: (name: string) => Promise<void>;
  onSelectConversation: (conversationId: string | null) => void;
  onLoadMoreConversations: () => void;
  onLogout: () => Promise<void>;
}

function OrbitalMark() {
  return (
    <svg
      aria-hidden="true"
      width="18"
      height="18"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <circle cx="12" cy="12" r="4" />
      <ellipse cx="12" cy="12" rx="10" ry="4.2" transform="rotate(-24 12 12)" />
    </svg>
  );
}

function NavIcon({ view }: { view: AppView }) {
  const props = {
    "aria-hidden": true as const,
    width: 16,
    height: 16,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.8,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
  };

  switch (view) {
    case "dashboard":
      return (
        <svg {...props}>
          <rect x="3" y="3" width="7" height="7" rx="1.5" />
          <rect x="14" y="3" width="7" height="7" rx="1.5" />
          <rect x="3" y="14" width="7" height="7" rx="1.5" />
          <rect x="14" y="14" width="7" height="7" rx="1.5" />
        </svg>
      );
    case "chat":
      return (
        <svg {...props}>
          <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" />
        </svg>
      );
    case "documents":
      return (
        <svg {...props}>
          <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
          <path d="M14 2v6h6" />
        </svg>
      );
    case "workspaces":
      return (
        <svg {...props}>
          <circle cx="12" cy="12" r="9" />
          <path d="M3.6 9h16.8" />
          <path d="M3.6 15h16.8" />
          <path d="M12 3a14 14 0 0 1 0 18" />
        </svg>
      );
    case "settings":
      return (
        <svg {...props}>
          <circle cx="12" cy="12" r="3" />
          <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33h.09a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82v.09a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z" />
        </svg>
      );
  }
}

const NAV_ITEMS: ReadonlyArray<{ view: AppView; label: string }> = [
  { view: "dashboard", label: "Dashboard" },
  { view: "chat", label: "Chat" },
  { view: "documents", label: "Documents" },
  { view: "workspaces", label: "Workspaces" },
  { view: "settings", label: "Settings" },
];

export function WorkspaceSidebar({
  userEmail,
  workspaces,
  activeWorkspaceId,
  activeView,
  conversations,
  conversationsTotal,
  isLoadingMoreConversations,
  loadMoreError,
  activeConversationId,
  isCreatingWorkspace,
  workspaceError,
  isCollapsed,
  isOpenMobile,
  onToggleCollapse,
  onCloseMobile,
  onNavigateView,
  onSelectWorkspace,
  onCreateWorkspace,
  onSelectConversation,
  onLoadMoreConversations,
  onLogout,
}: WorkspaceSidebarProps) {
  const [showCreate, setShowCreate] = useState(false);
  const [newName, setNewName] = useState("");
  const [localError, setLocalError] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState("");

  const filteredConversations = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) {
      return conversations;
    }
    return conversations.filter((conv) =>
      (conv.title || "Untitled conversation").toLowerCase().includes(q),
    );
  }, [conversations, searchQuery]);

  const groupedConversations = useMemo(
    () => groupConversationsByDate(filteredConversations),
    [filteredConversations],
  );

  const hasMoreConversations =
    conversationsTotal !== null && conversations.length < conversationsTotal;

  async function handleCreateSubmit(event: FormEvent) {
    event.preventDefault();
    const trimmed = newName.trim();
    if (!trimmed) {
      setLocalError("Workspace name is required.");
      return;
    }
    setLocalError(null);
    await onCreateWorkspace(trimmed);
    setNewName("");
    setShowCreate(false);
  }

  return (
    <aside
      className={`sidebar ${isCollapsed ? "collapsed" : ""} ${isOpenMobile ? "open" : ""}`}
      aria-label="Workspace navigation"
    >
      <div className="sidebar-section">
        <div className="sidebar-brand-row">
          <div className="sidebar-brand">
            <span className="auth-logo sidebar-logo" aria-hidden="true">
              <OrbitalMark />
            </span>
            {!isCollapsed && (
              <div className="sidebar-brand-text">
                <div className="sidebar-brand-title">DocuMind</div>
                <div className="sidebar-brand-sub">Orbital Workspace</div>
              </div>
            )}
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
            <button
              type="button"
              className="btn btn-ghost btn-sm desktop-only sidebar-collapse-btn"
              aria-label={isCollapsed ? "Expand sidebar" : "Collapse sidebar"}
              aria-expanded={!isCollapsed}
              title={isCollapsed ? "Expand sidebar" : "Collapse sidebar"}
              onClick={onToggleCollapse}
            >
              {isCollapsed ? "»" : "«"}
            </button>
            <button
              type="button"
              className="btn btn-secondary btn-sm mobile-nav-only"
              onClick={onCloseMobile}
            >
              Close
            </button>
          </div>
        </div>

        {!isCollapsed && (
          <>
            <label htmlFor="workspace-selector" className="sidebar-field-label">
              Workspace
            </label>
            <div style={{ display: "flex", gap: "6px" }}>
              <select
                id="workspace-selector"
                aria-label="Active workspace"
                className="sidebar-select"
                value={activeWorkspaceId ?? ""}
                onChange={(e) => onSelectWorkspace(e.target.value)}
              >
                {workspaces.map((ws) => (
                  <option key={ws.id} value={ws.id}>
                    {ws.name}
                  </option>
                ))}
              </select>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => setShowCreate((prev) => !prev)}
                title="Create workspace"
              >
                + New
              </button>
            </div>

            {showCreate && (
              <form
                onSubmit={(e) => void handleCreateSubmit(e)}
                style={{ marginTop: "10px", display: "flex", flexDirection: "column", gap: "6px" }}
              >
                <input
                  type="text"
                  className="input sidebar-input"
                  placeholder="Workspace name"
                  aria-label="New workspace name"
                  value={newName}
                  onChange={(e) => setNewName(e.target.value)}
                  maxLength={120}
                />
                {(localError || workspaceError) && (
                  <div style={{ fontSize: "12px", color: "var(--status-danger-text)" }}>
                    {localError || workspaceError}
                  </div>
                )}
                <div style={{ display: "flex", gap: "6px" }}>
                  <button
                    type="submit"
                    className="btn btn-primary btn-sm"
                    disabled={isCreatingWorkspace}
                  >
                    {isCreatingWorkspace ? "Creating..." : "Create"}
                  </button>
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    onClick={() => setShowCreate(false)}
                  >
                    Cancel
                  </button>
                </div>
              </form>
            )}
          </>
        )}
      </div>

      <div className="sidebar-section" style={{ paddingTop: "10px", paddingBottom: "10px" }}>
        <button
          type="button"
          className="btn btn-primary sidebar-new-chat-btn"
          disabled={!activeWorkspaceId}
          title="New Chat"
          onClick={() => {
            onSelectConversation(null);
            onNavigateView("chat");
            onCloseMobile();
          }}
        >
          {isCollapsed ? "+" : "+ New Chat"}
        </button>

        <nav className="sidebar-nav" aria-label="Primary navigation">
          {NAV_ITEMS.map((item) => {
            const isActive = activeView === item.view;
            return (
              <button
                key={item.view}
                type="button"
                className={`sidebar-nav-item ${isActive ? "active" : ""}`}
                aria-current={isActive ? "page" : undefined}
                title={item.label}
                onClick={() => {
                  onNavigateView(item.view);
                  onCloseMobile();
                }}
              >
                <NavIcon view={item.view} />
                {!isCollapsed && <span>{item.label}</span>}
              </button>
            );
          })}
        </nav>
      </div>

      {!isCollapsed ? (
        <>
          <div className="sidebar-history-header">
            <span className="sidebar-field-label" style={{ marginBottom: 0 }}>
              Conversations
            </span>
            <div className="sidebar-search-wrap">
              <input
                type="search"
                className="input sidebar-search-input"
                aria-label="Search conversations"
                placeholder="Search conversations..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
              />
              {searchQuery && (
                <button
                  type="button"
                  className="btn btn-ghost btn-sm sidebar-search-clear"
                  aria-label="Clear conversation search"
                  onClick={() => setSearchQuery("")}
                >
                  ×
                </button>
              )}
            </div>
          </div>

          <div className="sidebar-scroll" aria-label="Conversation history">
            {conversations.length === 0 ? (
              <div className="sidebar-empty">
                No conversations yet. Ask a question about your uploaded documents.
              </div>
            ) : groupedConversations.length === 0 ? (
              <div className="sidebar-empty">
                No conversations match &ldquo;{searchQuery.trim()}&rdquo;.
              </div>
            ) : (
              groupedConversations.map((group) => (
                <div key={group.label} className="sidebar-group">
                  <div className="sidebar-group-label">{group.label}</div>
                  <div role="list" aria-label={group.label} className="sidebar-group-list">
                    {group.items.map((conv) => (
                      <button
                        key={conv.id}
                        type="button"
                        role="listitem"
                        className={`sidebar-item ${
                          activeView === "chat" && activeConversationId === conv.id ? "active" : ""
                        }`}
                        onClick={() => {
                          onSelectConversation(conv.id);
                          onNavigateView("chat");
                          onCloseMobile();
                        }}
                      >
                        <span className="sidebar-item-title">
                          {conv.title || "Untitled conversation"}
                        </span>
                        <span className="sidebar-item-meta">{conv.message_count} messages</span>
                      </button>
                    ))}
                  </div>
                </div>
              ))
            )}

            {loadMoreError && (
              <div style={{ fontSize: "12px", color: "var(--status-danger-text)", padding: "4px" }}>
                {loadMoreError}
              </div>
            )}

            {hasMoreConversations && (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                style={{ marginTop: "6px", width: "100%" }}
                disabled={isLoadingMoreConversations}
                aria-busy={isLoadingMoreConversations}
                onClick={onLoadMoreConversations}
              >
                {isLoadingMoreConversations ? "Loading..." : "Load more"}
              </button>
            )}
          </div>
        </>
      ) : (
        <div className="sidebar-scroll" aria-hidden="true" />
      )}

      <div className="sidebar-footer">
        {!isCollapsed && (
          <div className="sidebar-user-email" title={userEmail}>
            {userEmail}
          </div>
        )}
        <button
          type="button"
          className="btn btn-secondary btn-sm"
          title="Log out"
          onClick={() => void onLogout()}
        >
          {isCollapsed ? "Exit" : "Log out"}
        </button>
      </div>
    </aside>
  );
}
