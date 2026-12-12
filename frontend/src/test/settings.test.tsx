import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import * as apiClient from "../api/client";
import type { UserResponse, WorkspaceResponse } from "../api/types";
import { SettingsView } from "../components/SettingsView";

describe("UI-5 SettingsView", () => {
  it("renders profile/workspace details and supports session verification, workspace switch, reindex, health check, and logout", async () => {
    const user = userEvent.setup();
    const currentUser: UserResponse = {
      id: "user-123",
      email: "commander@documind.ai",
      status: "active",
      created_at: "2026-12-01T00:00:00Z",
    };
    const workspaces: WorkspaceResponse[] = [
      {
        id: "ws-1",
        owner_id: "user-123",
        name: "Core Handbook",
        index_version: 5,
        role: "owner",
        created_at: "2026-12-02T00:00:00Z",
      },
      {
        id: "ws-2",
        owner_id: "user-123",
        name: "Legal Contracts",
        index_version: 2,
        role: "owner",
        created_at: "2026-12-03T00:00:00Z",
      },
    ];

    const verifySpy = vi.spyOn(apiClient, "getCurrentUser").mockResolvedValue(currentUser);
    const reindexSpy = vi.spyOn(apiClient, "reindexWorkspace").mockResolvedValue({
      workspace_id: "ws-1",
      queued_documents: 3,
      job_ids: ["j1", "j2", "j3"],
    });
    const healthSpy = vi.spyOn(apiClient, "getReadinessHealth").mockResolvedValue({
      status: "healthy",
      checks: {
        postgresql: { status: "up", latency_ms: 4.2 },
        chromadb: { status: "up", latency_ms: 8.1 },
        object_storage: { status: "up", latency_ms: 11.4 },
        reranker: { status: "ready", provider: "fastembed", model: "BAAI/bge-reranker-base" },
      },
    });
    const onSelectWorkspace = vi.fn();
    const onNavigateView = vi.fn();
    const onLogout = vi.fn().mockResolvedValue(undefined);

    const client = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });

    render(
      <QueryClientProvider client={client}>
        <SettingsView
          user={currentUser}
          workspaces={workspaces}
          activeWorkspace={workspaces[0]!}
          onSelectWorkspace={onSelectWorkspace}
          onNavigateView={onNavigateView}
          onLogout={onLogout}
        />
      </QueryClientProvider>,
    );

    expect(screen.getByRole("heading", { name: "Settings" })).toBeInTheDocument();
    expect(screen.getByText("commander@documind.ai")).toBeInTheDocument();
    expect(screen.getByText("user-123")).toBeInTheDocument();
    expect(screen.getByText("Disabled (cookie-only)")).toBeInTheDocument();
    expect(screen.getByText("v5")).toBeInTheDocument();

    // Verify session action
    await user.click(screen.getByRole("button", { name: "Verify session" }));
    expect(verifySpy).toHaveBeenCalledTimes(1);
    expect(await screen.findByRole("status")).toHaveTextContent(
      "Session verified for commander@documind.ai (active).",
    );

    // Switch active workspace
    await user.selectOptions(screen.getByLabelText("Active Workspace"), "ws-2");
    expect(onSelectWorkspace).toHaveBeenCalledWith("ws-2");

    // Reindex active workspace
    await user.click(screen.getByRole("button", { name: "Reindex active workspace" }));
    expect(reindexSpy).toHaveBeenCalledWith("ws-1");
    expect(
      await screen.findByText('Queued 3 document(s) for reindexing in "Core Handbook".'),
    ).toBeInTheDocument();

    // Check readiness diagnostics
    await user.click(screen.getByRole("button", { name: "Check service health" }));
    await waitFor(() => {
      expect(healthSpy).toHaveBeenCalledTimes(1);
    });
    expect(screen.getByText("PostgreSQL")).toBeInTheDocument();
    expect(screen.getByText("ChromaDB")).toBeInTheDocument();
    expect(screen.getByText("Object Storage")).toBeInTheDocument();
    expect(screen.getByText("Reranker")).toBeInTheDocument();
    expect(screen.getByText("healthy")).toBeInTheDocument();

    // Sign out
    await user.click(screen.getByRole("button", { name: "Sign out" }));
    expect(onLogout).toHaveBeenCalledTimes(1);

    expect(window.localStorage.length).toBe(0);
    expect(window.sessionStorage.length).toBe(0);
  });
});
