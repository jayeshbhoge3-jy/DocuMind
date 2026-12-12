import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { ApiError } from "../api/client";
import type { CitationResponse } from "../api/types";
import { ChatWorkspace } from "../components/ChatWorkspace";
import { CitationPanel } from "../components/CitationPanel";
import { CosmicBackdrop } from "../components/CosmicBackdrop";
import { DashboardView } from "../components/DashboardView";
import { DocumentsPanel } from "../components/DocumentsPanel";
import { SettingsView } from "../components/SettingsView";
import { WorkspaceSidebar } from "../components/WorkspaceSidebar";
import { WorkspacesView } from "../components/WorkspacesView";
import { useAuth } from "../state/useAuth";
import {
  useConversationsQuery,
  useCreateWorkspaceMutation,
  useLoadMoreConversationsMutation,
  useWorkspacesQuery,
} from "../state/workspaceHooks";
import type { AppView } from "../utils/conversationGroups";

const VIEW_PATHS: Record<AppView, string> = {
  chat: "/",
  dashboard: "/dashboard",
  documents: "/documents",
  workspaces: "/workspaces",
  settings: "/settings",
};

const VIEW_LABELS: Record<AppView, string> = {
  chat: "Chat",
  dashboard: "Dashboard",
  documents: "Documents",
  workspaces: "Workspaces",
  settings: "Settings",
};

interface WorkspacePageProps {
  activeView?: AppView;
}

export function WorkspacePage({ activeView = "chat" }: WorkspacePageProps) {
  const navigate = useNavigate();
  const { user, logout } = useAuth();
  const workspacesQuery = useWorkspacesQuery(Boolean(user));
  const createWorkspaceMutation = useCreateWorkspaceMutation();

  const [activeWorkspaceId, setActiveWorkspaceId] = useState<string | null>(null);
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null);
  const [rightTab, setRightTab] = useState<"documents" | "citations">("documents");
  const [activeCitations, setActiveCitations] = useState<CitationResponse[]>([]);
  const [selectedCitationIndex, setSelectedCitationIndex] = useState<number | null>(null);
  const [workspaceError, setWorkspaceError] = useState<string | null>(null);
  const [loadMoreError, setLoadMoreError] = useState<string | null>(null);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [sidebarOpenMobile, setSidebarOpenMobile] = useState(false);
  const [drawerOpenMobile, setDrawerOpenMobile] = useState(false);

  const workspaces = useMemo(() => workspacesQuery.data ?? [], [workspacesQuery.data]);

  useEffect(() => {
    if (workspaces.length === 0) {
      setActiveWorkspaceId(null);
      return;
    }
    const stillExists = activeWorkspaceId && workspaces.some((w) => w.id === activeWorkspaceId);
    if (!stillExists) {
      setActiveWorkspaceId(workspaces[0]!.id);
      setActiveConversationId(null);
      setActiveCitations([]);
      setSelectedCitationIndex(null);
    }
  }, [workspaces, activeWorkspaceId]);

  useEffect(() => {
    if (!sidebarOpenMobile && !drawerOpenMobile) {
      return;
    }
    function handleKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") {
        setSidebarOpenMobile(false);
        setDrawerOpenMobile(false);
      }
    }
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [sidebarOpenMobile, drawerOpenMobile]);

  const conversationsQuery = useConversationsQuery(activeWorkspaceId);
  const loadMoreMutation = useLoadMoreConversationsMutation(activeWorkspaceId);
  const conversations = conversationsQuery.data?.items ?? [];
  const conversationsTotal =
    typeof conversationsQuery.data?.total === "number" ? conversationsQuery.data.total : null;
  const activeWorkspace = workspaces.find((w) => w.id === activeWorkspaceId) ?? null;

  function handleNavigateView(view: AppView) {
    const target = VIEW_PATHS[view];
    navigate(target);
  }

  function handleSelectWorkspace(wsId: string) {
    setActiveWorkspaceId(wsId);
    setActiveConversationId(null);
    setActiveCitations([]);
    setSelectedCitationIndex(null);
    setLoadMoreError(null);
  }

  async function handleCreateWorkspace(name: string) {
    setWorkspaceError(null);
    try {
      const created = await createWorkspaceMutation.mutateAsync(name);
      setActiveWorkspaceId(created.id);
      setActiveConversationId(null);
      setActiveCitations([]);
      setSelectedCitationIndex(null);
      setLoadMoreError(null);
    } catch (err) {
      setWorkspaceError(
        err instanceof ApiError ? err.message : "Could not create workspace.",
      );
      throw err;
    }
  }

  async function handleLoadMoreConversations() {
    if (!activeWorkspaceId || loadMoreMutation.isPending) {
      return;
    }
    setLoadMoreError(null);
    try {
      await loadMoreMutation.mutateAsync({ offset: conversations.length });
    } catch (err) {
      setLoadMoreError(
        err instanceof ApiError ? err.message : "Failed to load more conversations.",
      );
    }
  }

  function handleInspectCitations(citations: CitationResponse[], focusIndex?: number) {
    setActiveCitations(citations);
    setSelectedCitationIndex(focusIndex ?? null);
    setRightTab("citations");
    if (focusIndex !== undefined) {
      setDrawerOpenMobile(true);
    }
  }

  const showRightDrawer = activeView === "chat";
  const shellClasses = [
    "app-shell",
    sidebarCollapsed ? "sidebar-collapsed" : "",
    !showRightDrawer ? "no-right-drawer" : "",
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <div className="workspace-root">
      <CosmicBackdrop variant="workspace" />

      {(sidebarOpenMobile || drawerOpenMobile) && (
        <div
          className="drawer-backdrop"
          aria-hidden="true"
          onClick={() => {
            setSidebarOpenMobile(false);
            setDrawerOpenMobile(false);
          }}
        />
      )}

      <div className={shellClasses}>
        <WorkspaceSidebar
          userEmail={user?.email ?? ""}
          workspaces={workspaces}
          activeWorkspaceId={activeWorkspaceId}
          activeView={activeView}
          conversations={conversations}
          conversationsTotal={conversationsTotal}
          isLoadingMoreConversations={loadMoreMutation.isPending}
          loadMoreError={loadMoreError}
          activeConversationId={activeConversationId}
          isCreatingWorkspace={createWorkspaceMutation.isPending}
          workspaceError={workspaceError}
          isCollapsed={sidebarCollapsed && !sidebarOpenMobile}
          isOpenMobile={sidebarOpenMobile}
          onToggleCollapse={() => setSidebarCollapsed((v) => !v)}
          onCloseMobile={() => setSidebarOpenMobile(false)}
          onNavigateView={handleNavigateView}
          onSelectWorkspace={handleSelectWorkspace}
          onCreateWorkspace={handleCreateWorkspace}
          onSelectConversation={(convId) => {
            setActiveConversationId(convId);
            setActiveCitations([]);
            setSelectedCitationIndex(null);
          }}
          onLoadMoreConversations={() => void handleLoadMoreConversations()}
          onLogout={logout}
        />

        <main className="main-pane">
          <header className="topbar">
            <div style={{ display: "flex", alignItems: "center", gap: "10px", minWidth: 0 }}>
              <button
                type="button"
                className="btn btn-secondary btn-sm mobile-nav-only"
                aria-label="Open navigation menu"
                aria-expanded={sidebarOpenMobile}
                onClick={() => setSidebarOpenMobile((v) => !v)}
              >
                Menu
              </button>
              <div className="topbar-title-group">
                <span className="topbar-workspace-name">
                  {activeWorkspace ? activeWorkspace.name : "No workspace selected"}
                </span>
                <span className="badge badge-info">{VIEW_LABELS[activeView]}</span>
              </div>
            </div>

            {showRightDrawer && (
              <button
                type="button"
                className="btn btn-secondary btn-sm mobile-only"
                aria-expanded={drawerOpenMobile}
                onClick={() => setDrawerOpenMobile((v) => !v)}
              >
                {rightTab === "citations" ? `Citations (${activeCitations.length})` : "Documents"}
              </button>
            )}
          </header>

          {workspacesQuery.isError ? (
            <div style={{ padding: "24px" }}>
              <div className="banner banner-error" role="alert">
                Failed to load workspaces.
              </div>
            </div>
          ) : workspaces.length === 0 &&
            !workspacesQuery.isLoading &&
            activeView !== "workspaces" &&
            activeView !== "settings" ? (
            <div className="glass-panel onboarding-card">
              <h2 style={{ marginTop: 0, fontSize: "18px" }}>Create your first workspace</h2>
              <p style={{ color: "var(--text-secondary)", fontSize: "13px" }}>
                Workspaces isolate uploaded PDF/DOCX documents and conversation threads.
              </p>
              <FirstWorkspaceForm
                isPending={createWorkspaceMutation.isPending}
                error={workspaceError}
                onCreate={handleCreateWorkspace}
              />
            </div>
          ) : activeView === "chat" ? (
            <ChatWorkspace
              workspaceId={activeWorkspaceId}
              conversationId={activeConversationId}
              selectedCitationIndex={selectedCitationIndex}
              onConversationCreated={(convId) => setActiveConversationId(convId)}
              onInspectCitations={handleInspectCitations}
            />
          ) : activeView === "dashboard" ? (
            <div className="view-scroll-container">
              <div className="view-inner">
                <DashboardView
                  workspace={activeWorkspace}
                  workspacesCount={workspaces.length}
                  onNavigateView={handleNavigateView}
                  onOpenConversation={(convId) => {
                    setActiveConversationId(convId);
                    setActiveCitations([]);
                    setSelectedCitationIndex(null);
                    handleNavigateView("chat");
                  }}
                  onStartNewChat={() => {
                    setActiveConversationId(null);
                    setActiveCitations([]);
                    setSelectedCitationIndex(null);
                    handleNavigateView("chat");
                  }}
                />
              </div>
            </div>
          ) : activeView === "documents" ? (
            <div className="view-scroll-container">
              <div className="view-inner">
                <DocumentsPanel workspaceId={activeWorkspaceId} variant="library" />
              </div>
            </div>
          ) : activeView === "workspaces" ? (
            <div className="view-scroll-container">
              <div className="view-inner">
                <WorkspacesView
                  workspaces={workspaces}
                  activeWorkspaceId={activeWorkspaceId}
                  isCreatingWorkspace={createWorkspaceMutation.isPending}
                  workspaceError={workspaceError}
                  onSelectWorkspace={handleSelectWorkspace}
                  onCreateWorkspace={handleCreateWorkspace}
                  onNavigateView={handleNavigateView}
                />
              </div>
            </div>
          ) : (
            <div className="view-scroll-container">
              <div className="view-inner">
                <SettingsView
                  user={user}
                  workspaces={workspaces}
                  activeWorkspace={activeWorkspace}
                  onSelectWorkspace={handleSelectWorkspace}
                  onNavigateView={handleNavigateView}
                  onLogout={logout}
                />
              </div>
            </div>
          )}
        </main>

        {showRightDrawer && (
          <aside
            className={`right-drawer ${drawerOpenMobile ? "open" : ""}`}
            aria-label="Documents and citations panel"
          >
            <div className="drawer-tabs" role="tablist">
              <button
                type="button"
                role="tab"
                aria-selected={rightTab === "documents"}
                className={`drawer-tab ${rightTab === "documents" ? "active" : ""}`}
                onClick={() => setRightTab("documents")}
              >
                Documents
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={rightTab === "citations"}
                className={`drawer-tab ${rightTab === "citations" ? "active" : ""}`}
                onClick={() => setRightTab("citations")}
              >
                Citations ({activeCitations.length})
              </button>
            </div>

            <div className="drawer-body">
              {rightTab === "documents" ? (
                <DocumentsPanel workspaceId={activeWorkspaceId} />
              ) : (
                <CitationPanel
                  citations={activeCitations}
                  highlightedIndex={selectedCitationIndex}
                />
              )}
            </div>
          </aside>
        )}
      </div>
    </div>
  );
}

function FirstWorkspaceForm({
  isPending,
  error,
  onCreate,
}: {
  isPending: boolean;
  error: string | null;
  onCreate: (name: string) => Promise<void>;
}) {
  const [name, setName] = useState("");
  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        const trimmed = name.trim();
        if (trimmed) {
          void onCreate(trimmed);
        }
      }}
      style={{ display: "flex", flexDirection: "column", gap: "10px" }}
    >
      <input
        type="text"
        className="input"
        placeholder="e.g. Engineering Handbook"
        aria-label="Workspace name"
        value={name}
        onChange={(e) => setName(e.target.value)}
        required
      />
      {error && <div className="banner banner-error">{error}</div>}
      <button type="submit" className="btn btn-primary" disabled={isPending}>
        {isPending ? "Creating..." : "Create workspace"}
      </button>
    </form>
  );
}
