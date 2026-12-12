import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import * as apiClient from "../api/client";
import type { WorkspaceResponse } from "../api/types";
import { DashboardView } from "../components/DashboardView";
import { WorkspacesView } from "../components/WorkspacesView";

function makeClient() {
  return new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
}

describe("UI-4 DashboardView and WorkspacesView", () => {
  it("renders real document metrics, recent docs/conversations, and navigation actions on DashboardView", async () => {
    const user = userEvent.setup();
    const ws: WorkspaceResponse = {
      id: "ws-1",
      owner_id: "u1",
      name: "Orbital Research",
      index_version: 4,
      role: "owner",
      created_at: "2026-12-01T00:00:00Z",
    };

    vi.spyOn(apiClient, "listDocuments").mockResolvedValue({
      total: 3,
      limit: 100,
      offset: 0,
      items: [
        {
          id: "d1",
          workspace_id: "ws-1",
          kind: "pdf",
          filename: "roadmap.pdf",
          size_bytes: 10240,
          status: "indexed",
          stage: "completed",
          error_code: null,
          error_detail: null,
          created_at: "2026-12-10T00:00:00Z",
        },
        {
          id: "d2",
          workspace_id: "ws-1",
          kind: "docx",
          filename: "draft.docx",
          size_bytes: 4096,
          status: "processing",
          stage: "chunking",
          error_code: null,
          error_detail: null,
          created_at: "2026-12-11T00:00:00Z",
        },
        {
          id: "d3",
          workspace_id: "ws-1",
          kind: "pdf",
          filename: "broken.pdf",
          size_bytes: 2048,
          status: "failed",
          stage: "extracting",
          error_code: "NO_TEXT_LAYER",
          error_detail: "Missing text.",
          created_at: "2026-12-09T00:00:00Z",
        },
      ],
    });

    vi.spyOn(apiClient, "listConversations").mockResolvedValue({
      total: 1,
      items: [
        {
          id: "conv-1",
          workspace_id: "ws-1",
          title: "Q4 Architecture Review",
          message_count: 4,
          snapshot_max_seq: 4,
          created_at: "2026-12-10T00:00:00Z",
          updated_at: "2026-12-11T08:00:00Z",
        },
      ],
    });

    const onNavigateView = vi.fn();
    const onOpenConversation = vi.fn();
    const onStartNewChat = vi.fn();

    render(
      <QueryClientProvider client={makeClient()}>
        <DashboardView
          workspace={ws}
          workspacesCount={2}
          onNavigateView={onNavigateView}
          onOpenConversation={onOpenConversation}
          onStartNewChat={onStartNewChat}
        />
      </QueryClientProvider>,
    );

    expect(screen.getByRole("heading", { name: "Dashboard" })).toBeInTheDocument();
    await screen.findByText("roadmap.pdf");
    expect(screen.getByText("1 active · 1 failed")).toBeInTheDocument();
    expect(screen.getByText("v4")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Q4 Architecture Review/i }));
    expect(onOpenConversation).toHaveBeenCalledWith("conv-1");

    await user.click(screen.getByRole("button", { name: "Upload Documents" }));
    expect(onNavigateView).toHaveBeenCalledWith("documents");

    await user.click(screen.getByRole("button", { name: "Start Chat" }));
    expect(onStartNewChat).toHaveBeenCalledTimes(1);
  });

  it("renders workspace cards with document counts, creation, selection, and reindex", async () => {
    const user = userEvent.setup();
    const workspaces: WorkspaceResponse[] = [
      {
        id: "ws-1",
        owner_id: "u1",
        name: "Core Docs",
        index_version: 2,
        role: "owner",
        created_at: "2026-12-01T00:00:00Z",
      },
      {
        id: "ws-2",
        owner_id: "u1",
        name: "Legal Archive",
        index_version: 1,
        role: "owner",
        created_at: "2026-12-02T00:00:00Z",
      },
    ];

    vi.spyOn(apiClient, "listDocuments").mockImplementation(async (wsId) => {
      if (wsId === "ws-1") {
        return {
          total: 2,
          limit: 100,
          offset: 0,
          items: [
            {
              id: "d1",
              workspace_id: "ws-1",
              kind: "pdf",
              filename: "a.pdf",
              size_bytes: 100,
              status: "indexed",
              stage: "completed",
              error_code: null,
              error_detail: null,
              created_at: "2026-12-01T00:00:00Z",
            },
            {
              id: "d2",
              workspace_id: "ws-1",
              kind: "pdf",
              filename: "b.pdf",
              size_bytes: 100,
              status: "failed",
              stage: "extracting",
              error_code: "ERR",
              error_detail: "Err",
              created_at: "2026-12-01T00:00:00Z",
            },
          ],
        };
      }
      return { total: 0, limit: 100, offset: 0, items: [] };
    });

    const reindexSpy = vi.spyOn(apiClient, "reindexWorkspace").mockResolvedValue({
      workspace_id: "ws-1",
      queued_documents: 2,
      job_ids: ["j1", "j2"],
    });
    const onSelectWorkspace = vi.fn();
    const onCreateWorkspace = vi.fn().mockResolvedValue(undefined);
    const onNavigateView = vi.fn();

    render(
      <QueryClientProvider client={makeClient()}>
        <WorkspacesView
          workspaces={workspaces}
          activeWorkspaceId="ws-1"
          isCreatingWorkspace={false}
          workspaceError={null}
          onSelectWorkspace={onSelectWorkspace}
          onCreateWorkspace={onCreateWorkspace}
          onNavigateView={onNavigateView}
        />
      </QueryClientProvider>,
    );

    expect(screen.getByRole("heading", { name: "Workspaces" })).toBeInTheDocument();
    await screen.findByText("Core Docs");
    expect(screen.getByText("Active")).toBeInTheDocument();

    // Create new workspace
    await user.type(screen.getByLabelText("Create workspace name"), "Security Ops");
    await user.click(screen.getByRole("button", { name: "Create Workspace" }));
    await waitFor(() => {
      expect(onCreateWorkspace).toHaveBeenCalledWith("Security Ops");
    });

    // Reindex first workspace
    const reindexButtons = screen.getAllByRole("button", { name: "Reindex" });
    await user.click(reindexButtons[0]!);
    expect(reindexSpy).toHaveBeenCalledWith("ws-1");
    expect(await screen.findByRole("status")).toHaveTextContent(
      'Queued 2 document(s) for reindexing in "Core Docs".',
    );

    // Select second workspace
    await user.click(screen.getByRole("button", { name: "Select" }));
    expect(onSelectWorkspace).toHaveBeenCalledWith("ws-2");
  });
});
