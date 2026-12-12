import { useEffect, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import {
  ApiError,
  getCurrentUser,
  getReadinessHealth,
  reindexWorkspace,
} from "../api/client";
import type { HealthReadyResponse, UserResponse, WorkspaceResponse } from "../api/types";
import { queryKeys } from "../state/workspaceHooks";
import type { AppView } from "../utils/conversationGroups";

interface SettingsViewProps {
  user: UserResponse | null;
  workspaces: WorkspaceResponse[];
  activeWorkspace: WorkspaceResponse | null;
  onSelectWorkspace: (workspaceId: string) => void;
  onNavigateView: (view: AppView) => void;
  onLogout: () => Promise<void>;
}

function formatDate(iso: string | undefined): string {
  if (!iso) {
    return "—";
  }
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

function dependencyLabel(key: string): string {
  switch (key) {
    case "postgresql":
      return "PostgreSQL";
    case "chromadb":
      return "ChromaDB";
    case "object_storage":
      return "Object Storage";
    case "reranker":
      return "Reranker";
    default:
      return key;
  }
}

function healthBadgeClass(status: string): string {
  if (status === "up" || status === "ready" || status === "healthy") {
    return "badge-success";
  }
  if (status === "loading") {
    return "badge-info";
  }
  return "badge-danger";
}

export function SettingsView({
  user,
  workspaces,
  activeWorkspace,
  onSelectWorkspace,
  onNavigateView,
  onLogout,
}: SettingsViewProps) {
  const queryClient = useQueryClient();

  const [verifyingSession, setVerifyingSession] = useState(false);
  const [sessionStatus, setSessionStatus] = useState<string | null>(null);
  const [sessionError, setSessionError] = useState<string | null>(null);
  const [loggingOut, setLoggingOut] = useState(false);

  const [reindexing, setReindexing] = useState(false);
  const [workspaceStatus, setWorkspaceStatus] = useState<string | null>(null);
  const [workspaceError, setWorkspaceError] = useState<string | null>(null);

  const [checkingHealth, setCheckingHealth] = useState(false);
  const [healthData, setHealthData] = useState<HealthReadyResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  const [prefersReducedMotion, setPrefersReducedMotion] = useState(false);

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
      return;
    }
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    setPrefersReducedMotion(mq.matches);
    const handler = (event: MediaQueryListEvent) => setPrefersReducedMotion(event.matches);
    if (typeof mq.addEventListener === "function") {
      mq.addEventListener("change", handler);
      return () => mq.removeEventListener("change", handler);
    }
    return undefined;
  }, []);

  async function handleVerifySession() {
    setSessionError(null);
    setSessionStatus(null);
    setVerifyingSession(true);
    try {
      const current = await getCurrentUser();
      setSessionStatus(`Session verified for ${current.email} (${current.status}).`);
    } catch (err) {
      setSessionError(
        err instanceof ApiError ? err.message : "Failed to verify active session.",
      );
    } finally {
      setVerifyingSession(false);
    }
  }

  async function handleSignOut() {
    setSessionError(null);
    setLoggingOut(true);
    try {
      await onLogout();
    } catch (err) {
      setSessionError(err instanceof ApiError ? err.message : "Failed to sign out.");
      setLoggingOut(false);
    }
  }

  async function handleReindexWorkspace() {
    if (!activeWorkspace) {
      return;
    }
    setWorkspaceError(null);
    setWorkspaceStatus(null);
    setReindexing(true);
    try {
      const result = await reindexWorkspace(activeWorkspace.id);
      await queryClient.invalidateQueries({
        queryKey: queryKeys.documents(activeWorkspace.id),
      });
      await queryClient.invalidateQueries({ queryKey: queryKeys.workspaces });
      if (result.queued_documents > 0) {
        setWorkspaceStatus(
          `Queued ${result.queued_documents} document(s) for reindexing in "${activeWorkspace.name}".`,
        );
      } else {
        setWorkspaceStatus(
          `All documents in "${activeWorkspace.name}" are already up to date.`,
        );
      }
    } catch (err) {
      setWorkspaceError(
        err instanceof ApiError
          ? err.message
          : "Failed to trigger workspace reindex.",
      );
    } finally {
      setReindexing(false);
    }
  }

  async function handleCheckHealth() {
    setHealthError(null);
    setCheckingHealth(true);
    try {
      const data = await getReadinessHealth();
      setHealthData(data);
    } catch (err) {
      setHealthError(
        err instanceof ApiError
          ? err.message
          : "Unable to reach service readiness endpoint.",
      );
    } finally {
      setCheckingHealth(false);
    }
  }

  return (
    <div className="orbital-view-stack">
      <section className="glass-panel view-hero-card">
        <div className="view-hero-copy">
          <div className="view-eyebrow">Account &amp; Environment</div>
          <h1 className="view-title">Settings</h1>
          <p className="view-subtitle">
            Inspect your authenticated profile, manage the active workspace index, and check
            backend service readiness.
          </p>
        </div>
        <div className="view-hero-actions">
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => onNavigateView("chat")}
          >
            Back to Chat
          </button>
        </div>
      </section>

      <div className="settings-grid">
        <section className="glass-panel settings-card" aria-label="Account and session">
          <div className="panel-card-header">
            <div>
              <h2 className="panel-card-title">Account &amp; Session</h2>
              <p className="panel-card-subtitle">
                Authenticated via server-issued httpOnly session cookie
              </p>
            </div>
            <span className={`badge ${user?.status === "active" ? "badge-success" : "badge-neutral"}`}>
              {user?.status ?? "unknown"}
            </span>
          </div>

          <dl className="settings-kv-grid">
            <div className="settings-kv-item">
              <dt className="settings-kv-label">Email Address</dt>
              <dd className="settings-kv-value">{user?.email ?? "—"}</dd>
            </div>
            <div className="settings-kv-item">
              <dt className="settings-kv-label">Account ID</dt>
              <dd className="settings-kv-value settings-mono">{user?.id ?? "—"}</dd>
            </div>
            <div className="settings-kv-item">
              <dt className="settings-kv-label">Member Since</dt>
              <dd className="settings-kv-value">{formatDate(user?.created_at)}</dd>
            </div>
            <div className="settings-kv-item">
              <dt className="settings-kv-label">Browser Token Storage</dt>
              <dd className="settings-kv-value">Disabled (cookie-only)</dd>
            </div>
          </dl>

          {sessionStatus && (
            <div className="banner banner-success" role="status">
              <span>{sessionStatus}</span>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => setSessionStatus(null)}
              >
                Dismiss
              </button>
            </div>
          )}

          {sessionError && (
            <div className="banner banner-error" role="alert">
              <span>{sessionError}</span>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => setSessionError(null)}
              >
                Dismiss
              </button>
            </div>
          )}

          <div className="settings-actions-row">
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={verifyingSession}
              aria-busy={verifyingSession}
              onClick={() => void handleVerifySession()}
            >
              {verifyingSession ? "Verifying..." : "Verify session"}
            </button>
            <button
              type="button"
              className="btn btn-danger btn-sm"
              disabled={loggingOut}
              aria-busy={loggingOut}
              onClick={() => void handleSignOut()}
            >
              {loggingOut ? "Signing out..." : "Sign out"}
            </button>
          </div>
        </section>

        <section className="glass-panel settings-card" aria-label="Workspace settings">
          <div className="panel-card-header">
            <div>
              <h2 className="panel-card-title">Workspace Context</h2>
              <p className="panel-card-subtitle">
                Switch active workspace or queue document reindexing
              </p>
            </div>
            {activeWorkspace && (
              <span className="workspace-version-pill">v{activeWorkspace.index_version}</span>
            )}
          </div>

          {workspaces.length > 0 ? (
            <div className="field-group">
              <label htmlFor="settings-workspace-select" className="field-label">
                Active Workspace
              </label>
              <select
                id="settings-workspace-select"
                className="input"
                value={activeWorkspace?.id ?? ""}
                onChange={(e) => {
                  setWorkspaceStatus(null);
                  setWorkspaceError(null);
                  onSelectWorkspace(e.target.value);
                }}
              >
                {workspaces.map((ws) => (
                  <option key={ws.id} value={ws.id}>
                    {ws.name} ({ws.role})
                  </option>
                ))}
              </select>
            </div>
          ) : (
            <div className="panel-empty">No workspaces created yet.</div>
          )}

          {activeWorkspace && (
            <dl className="settings-kv-grid">
              <div className="settings-kv-item">
                <dt className="settings-kv-label">Role</dt>
                <dd className="settings-kv-value">{activeWorkspace.role}</dd>
              </div>
              <div className="settings-kv-item">
                <dt className="settings-kv-label">Created</dt>
                <dd className="settings-kv-value">{formatDate(activeWorkspace.created_at)}</dd>
              </div>
            </dl>
          )}

          {workspaceStatus && (
            <div className="banner banner-success" role="status">
              <span>{workspaceStatus}</span>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => setWorkspaceStatus(null)}
              >
                Dismiss
              </button>
            </div>
          )}

          {workspaceError && (
            <div className="banner banner-error" role="alert">
              <span>{workspaceError}</span>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => setWorkspaceError(null)}
              >
                Dismiss
              </button>
            </div>
          )}

          <div className="settings-actions-row">
            <button
              type="button"
              className="btn btn-primary btn-sm"
              disabled={!activeWorkspace || reindexing}
              aria-busy={reindexing}
              onClick={() => void handleReindexWorkspace()}
            >
              {reindexing ? "Reindexing..." : "Reindex active workspace"}
            </button>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => onNavigateView("workspaces")}
            >
              Manage workspaces
            </button>
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={() => onNavigateView("documents")}
            >
              Documents
            </button>
          </div>
        </section>

        <section className="glass-panel settings-card" aria-label="Service readiness">
          <div className="panel-card-header">
            <div>
              <h2 className="panel-card-title">System Diagnostics</h2>
              <p className="panel-card-subtitle">
                Live dependency readiness from <code>/api/v1/health/ready</code>
              </p>
            </div>
            {healthData && (
              <span className={`badge ${healthBadgeClass(healthData.status)}`}>
                {healthData.status}
              </span>
            )}
          </div>

          {healthError && (
            <div className="banner banner-error" role="alert">
              <span>{healthError}</span>
            </div>
          )}

          {healthData ? (
            <div className="settings-health-grid">
              {Object.entries(healthData.checks).map(([key, dep]) => (
                <div key={key} className="settings-health-row">
                  <div>
                    <div className="settings-kv-value">{dependencyLabel(key)}</div>
                    <div className="settings-kv-label">
                      {typeof dep.latency_ms === "number"
                        ? `${dep.latency_ms} ms`
                        : dep.provider
                          ? `${dep.provider}${dep.model ? ` · ${dep.model}` : ""}`
                          : dep.error ?? "Checked"}
                    </div>
                  </div>
                  <span className={`badge ${healthBadgeClass(dep.status)}`}>{dep.status}</span>
                </div>
              ))}
            </div>
          ) : (
            <div className="panel-empty">
              Run a readiness check to inspect PostgreSQL, ChromaDB, Object Storage, and Reranker
              status.
            </div>
          )}

          <div className="settings-actions-row">
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={checkingHealth}
              aria-busy={checkingHealth}
              onClick={() => void handleCheckHealth()}
            >
              {checkingHealth ? "Checking..." : "Check service health"}
            </button>
          </div>
        </section>

        <section className="glass-panel settings-card" aria-label="Appearance and accessibility">
          <div className="panel-card-header">
            <div>
              <h2 className="panel-card-title">Display &amp; Accessibility</h2>
              <p className="panel-card-subtitle">
                Environment defaults detected from your browser
              </p>
            </div>
            <span className="badge badge-info">Orbital Obsidian</span>
          </div>

          <dl className="settings-kv-grid">
            <div className="settings-kv-item">
              <dt className="settings-kv-label">Theme Palette</dt>
              <dd className="settings-kv-value">Orbital Obsidian (Dark)</dd>
            </div>
            <div className="settings-kv-item">
              <dt className="settings-kv-label">Motion Preference</dt>
              <dd className="settings-kv-value">
                {prefersReducedMotion ? "Reduced motion active" : "Standard subtle motion"}
              </dd>
            </div>
          </dl>

          <p className="settings-note">
            Motion preferences follow your system <code>prefers-reduced-motion</code> setting
            automatically. Account-level server preferences are not stored on this backend.
          </p>
        </section>
      </div>
    </div>
  );
}
