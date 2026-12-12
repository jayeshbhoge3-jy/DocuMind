import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import App from "../App";
import * as apiClient from "../api/client";
import type { ConversationSummaryResponse } from "../api/types";
import * as authModule from "../state/useAuth";
import { groupConversationsByDate } from "../utils/conversationGroups";

function makeConversation(
  id: string,
  title: string,
  updatedAt: string,
): ConversationSummaryResponse {
  return {
    id,
    workspace_id: "ws-1",
    title,
    message_count: 2,
    snapshot_max_seq: 2,
    created_at: updatedAt,
    updated_at: updatedAt,
  };
}

describe("UI-2 Navigation Shell, Sidebar & Conversation History", () => {
  it("groups conversations chronologically into Today, Yesterday, Previous 7 Days, and Earlier", () => {
    const now = new Date(2026, 11, 11, 14, 0, 0);
    const items = [
      makeConversation("c1", "Today thread", new Date(2026, 11, 11, 9, 30, 0).toISOString()),
      makeConversation("c2", "Yesterday thread", new Date(2026, 11, 10, 18, 0, 0).toISOString()),
      makeConversation("c3", "Week thread", new Date(2026, 11, 6, 12, 0, 0).toISOString()),
      makeConversation("c4", "Old thread", new Date(2026, 10, 15, 12, 0, 0).toISOString()),
    ];

    const groups = groupConversationsByDate(items, now);
    expect(groups.map((g) => g.label)).toEqual([
      "Today",
      "Yesterday",
      "Previous 7 Days",
      "Earlier",
    ]);
    expect(groups.map((g) => g.items[0]?.id)).toEqual(["c1", "c2", "c3", "c4"]);
  });

  it("supports navigation routes, conversation search, Load more pagination, and sidebar collapse", async () => {
    const user = userEvent.setup();

    vi.spyOn(authModule, "useAuth").mockReturnValue({
      user: { id: "u1", email: "pilot@documind.ai", status: "active", created_at: "" },
      isLoading: false,
      login: vi.fn(),
      register: vi.fn(),
      logout: vi.fn(),
      refreshSession: vi.fn(),
    });

    vi.spyOn(apiClient, "listWorkspaces").mockResolvedValue([
      {
        id: "ws-1",
        owner_id: "u1",
        name: "Orbital Docs",
        index_version: 3,
        role: "owner",
        created_at: "2026-12-01T00:00:00Z",
      },
    ]);

    vi.spyOn(apiClient, "listDocuments").mockResolvedValue({
      items: [],
      total: 0,
      limit: 100,
      offset: 0,
    });

    const todayIso = new Date().toISOString();
    const earlierIso = "2025-01-10T12:00:00Z";
    const listConvsSpy = vi
      .spyOn(apiClient, "listConversations")
      .mockResolvedValueOnce({
        items: [
          makeConversation("c-today", "Launch Checklist", todayIso),
          makeConversation("c-old", "Archive Policy", earlierIso),
        ],
        total: 3,
        limit: 50,
        offset: 0,
      })
      .mockResolvedValueOnce({
        items: [makeConversation("c-more", "Security Audit", earlierIso)],
        total: 3,
        limit: 50,
        offset: 2,
      });

    const client = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });

    render(
      <QueryClientProvider client={client}>
        <MemoryRouter initialEntries={["/"]}>
          <App />
        </MemoryRouter>
      </QueryClientProvider>,
    );

    // Default `/` route shows Chat view and grouped conversations
    await screen.findByText("Launch Checklist");
    expect(screen.getByText("Today")).toBeInTheDocument();
    expect(screen.getByText("Earlier")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Chat" })).toHaveAttribute("aria-current", "page");

    // Conversation search filters threads
    const search = screen.getByLabelText("Search conversations");
    await user.type(search, "Launch");
    expect(screen.getByText("Launch Checklist")).toBeInTheDocument();
    expect(screen.queryByText("Archive Policy")).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Clear conversation search" }));
    expect(screen.getByText("Archive Policy")).toBeInTheDocument();

    // Load more appends paginated conversations
    await user.click(screen.getByRole("button", { name: "Load more" }));
    await waitFor(() => {
      expect(listConvsSpy).toHaveBeenCalledWith("ws-1", 50, 2);
    });
    expect(await screen.findByText("Security Audit")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Load more" })).not.toBeInTheDocument();

    // Primary navigation switches views cleanly
    await user.click(screen.getByRole("button", { name: "Dashboard" }));
    expect(screen.getByRole("heading", { name: "Dashboard" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Dashboard" })).toHaveAttribute(
      "aria-current",
      "page",
    );

    await user.click(screen.getByRole("button", { name: "Documents" }));
    expect(screen.getByText("Upload PDF or DOCX files")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Chat" }));
    expect(screen.getByLabelText("Chat question input")).toBeInTheDocument();

    // Sidebar collapse toggle
    await user.click(screen.getByRole("button", { name: "Collapse sidebar" }));
    expect(screen.getByRole("button", { name: "Expand sidebar" })).toHaveAttribute(
      "aria-expanded",
      "false",
    );
    await user.click(screen.getByRole("button", { name: "Expand sidebar" }));
    expect(screen.getByRole("button", { name: "Collapse sidebar" })).toHaveAttribute(
      "aria-expanded",
      "true",
    );
  });
});
