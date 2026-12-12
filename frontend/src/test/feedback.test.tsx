import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import * as apiClient from "../api/client";
import * as sseModule from "../api/sse";
import type { ConversationDetailResponse, FeedbackResponse } from "../api/types";
import { ChatWorkspace } from "../components/ChatWorkspace";
import { MessageFeedbackControls } from "../components/MessageFeedbackControls";
import * as authModule from "../state/useAuth";
import { queryKeys } from "../state/workspaceHooks";

function makeDetail(messages: ConversationDetailResponse["messages"]): ConversationDetailResponse {
  return {
    id: "conv-1",
    workspace_id: "ws-1",
    title: "Policy Chat",
    snapshot_max_seq: messages.length,
    created_at: "2026-12-10T00:00:00Z",
    updated_at: "2026-12-10T00:00:00Z",
    messages,
  };
}

function renderWorkspace(conversationId: string | null = "conv-1") {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  vi.spyOn(authModule, "useAuth").mockReturnValue({
    user: { id: "u1", email: "alice@example.com", status: "active", created_at: "" },
    isLoading: false,
    login: vi.fn(),
    register: vi.fn(),
    logout: vi.fn(),
    refreshSession: vi.fn(),
  });

  const view = render(
    <QueryClientProvider client={client}>
      <ChatWorkspace
        workspaceId="ws-1"
        conversationId={conversationId}
        selectedCitationIndex={null}
        onConversationCreated={vi.fn()}
        onInspectCitations={vi.fn()}
      />
    </QueryClientProvider>,
  );
  return { ...view, queryClient: client };
}

describe("MessageFeedbackControls & ChatWorkspace hydration", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("renders feedback only on persisted assistant messages, never user/streaming/empty-id turns", async () => {
    const user = userEvent.setup();
    vi.spyOn(apiClient, "getConversationDetail").mockResolvedValue(
      makeDetail([
        {
          id: "m-user",
          seq: 1,
          role: "user",
          content: "What is the SLA?",
          citations: [],
          prompt_tokens: null,
          completion_tokens: null,
          prompt_version: null,
          pipeline_version: null,
          created_at: "2026-12-10T00:00:00Z",
          feedback: null,
        },
        {
          id: "m-assistant",
          seq: 2,
          role: "assistant",
          content: "Response SLA is 15 minutes.",
          citations: [],
          prompt_tokens: 20,
          completion_tokens: 8,
          prompt_version: "v1",
          pipeline_version: "p1",
          created_at: "2026-12-10T00:00:01Z",
          feedback: null,
        },
      ]),
    );

    vi.spyOn(sseModule, "streamChat").mockImplementation(async (params) => {
      params.onStatus?.("generating");
      params.onToken?.("Streaming live draft");
      return await new Promise(() => {
        // Keep streaming pending to inspect transient UI state
      });
    });

    const { queryClient } = renderWorkspace("conv-1");
    await screen.findByText("Response SLA is 15 minutes.");

    // Exactly one feedback control pair (persisted assistant message only)
    expect(screen.getAllByRole("button", { name: "Helpful" })).toHaveLength(1);
    expect(screen.getAllByRole("button", { name: "Not helpful" })).toHaveLength(1);

    // Start streaming a new turn -> still only 1 feedback control bar (none on streaming draft)
    await user.type(screen.getByLabelText("Chat question input"), "Follow up?");
    await user.click(screen.getByRole("button", { name: "Send" }));
    await screen.findByText("Streaming live draft");
    expect(screen.getAllByRole("button", { name: "Helpful" })).toHaveLength(1);

    // Direct guard on missing persisted ID
    const emptyRender = render(
      <QueryClientProvider client={queryClient}>
        <MessageFeedbackControls
          workspaceId="ws-1"
          conversationId="conv-1"
          message={{
            id: "",
            seq: 3,
            role: "assistant",
            content: "Unsaved",
            citations: [],
            prompt_tokens: null,
            completion_tokens: null,
            prompt_version: null,
            pipeline_version: null,
            created_at: "",
          }}
        />
      </QueryClientProvider>,
    );
    expect(emptyRender.container).toBeEmptyDOMElement();
  });

  it("hydrates existing feedback and supports submit, change rating, note save, withdraw, and React Query cache sync", async () => {
    const user = userEvent.setup();
    vi.spyOn(apiClient, "getConversationDetail").mockResolvedValue(
      makeDetail([
        {
          id: "m-1",
          seq: 1,
          role: "user",
          content: "Q1",
          citations: [],
          prompt_tokens: null,
          completion_tokens: null,
          prompt_version: null,
          pipeline_version: null,
          created_at: "2026-12-10T00:00:00Z",
        },
        {
          id: "m-2",
          seq: 2,
          role: "assistant",
          content: "Hydrated answer",
          citations: [],
          prompt_tokens: 10,
          completion_tokens: 5,
          prompt_version: "v1",
          pipeline_version: "p1",
          created_at: "2026-12-10T00:00:01Z",
          feedback: {
            id: "fb-1",
            message_id: "m-2",
            rating: "up",
            reason: "Spot on",
            created_at: "2026-12-10T00:00:02Z",
          },
        },
        {
          id: "m-3",
          seq: 3,
          role: "assistant",
          content: "Second answer",
          citations: [],
          prompt_tokens: 10,
          completion_tokens: 5,
          prompt_version: "v1",
          pipeline_version: "p1",
          created_at: "2026-12-10T00:00:03Z",
          feedback: null,
        },
      ]),
    );

    const submitSpy = vi.spyOn(apiClient, "submitMessageFeedback").mockImplementation(
      async (_ws, msgId, payload): Promise<FeedbackResponse> => ({
        id: "fb-updated",
        message_id: msgId,
        rating: payload.rating,
        reason: payload.reason ?? null,
        created_at: "2026-12-10T00:01:00Z",
      }),
    );
    const deleteSpy = vi.spyOn(apiClient, "deleteMessageFeedback").mockResolvedValue();

    const { queryClient } = renderWorkspace("conv-1");
    await screen.findByText("Hydrated answer");

    const upButtons = screen.getAllByRole("button", { name: "Helpful" });
    const downButtons = screen.getAllByRole("button", { name: "Not helpful" });

    // m-2 hydrated as "up" + note visible; m-3 unrated
    expect(upButtons[0]).toHaveAttribute("aria-pressed", "true");
    expect(downButtons[0]).toHaveAttribute("aria-pressed", "false");
    expect(screen.getByText("Note: Spot on")).toBeInTheDocument();
    expect(upButtons[1]).toHaveAttribute("aria-pressed", "false");
    expect(downButtons[1]).toHaveAttribute("aria-pressed", "false");

    // 1. Submit negative feedback on unrated m-3 -> opens optional note editor & updates cache
    await user.click(downButtons[1]!);
    await waitFor(() => {
      expect(submitSpy).toHaveBeenCalledWith("ws-1", "m-3", { rating: "down", reason: null });
    });
    await screen.findByText("Feedback saved");
    expect(downButtons[1]).toHaveAttribute("aria-pressed", "true");

    // Save optional reason note on m-3
    const noteBox = screen.getByLabelText("Optional feedback reason");
    await user.type(noteBox, "Needs page citation");
    await user.click(screen.getByRole("button", { name: "Save note" }));
    await waitFor(() => {
      expect(submitSpy).toHaveBeenCalledWith("ws-1", "m-3", {
        rating: "down",
        reason: "Needs page citation",
      });
    });
    await screen.findByText("Note saved");
    expect(screen.getByText("Note: Needs page citation")).toBeInTheDocument();

    // 2. Change rating on m-3 from down -> up (keeps existing reason unless cleared)
    await user.click(upButtons[1]!);
    await waitFor(() => {
      expect(submitSpy).toHaveBeenCalledWith("ws-1", "m-3", {
        rating: "up",
        reason: "Needs page citation",
      });
    });
    expect(upButtons[1]).toHaveAttribute("aria-pressed", "true");

    // Verify React Query cache contains updated feedback without reload
    const cachedAfterSubmit = queryClient.getQueryData<ConversationDetailResponse>(
      queryKeys.conversationDetail("ws-1", "conv-1"),
    );
    expect(cachedAfterSubmit?.messages[2]?.feedback?.rating).toBe("up");
    expect(cachedAfterSubmit?.messages[2]?.feedback?.reason).toBe("Needs page citation");

    // 2b. Edit existing reason without changing rating on hydrated m-2 ("up")
    const editNoteButtons = screen.getAllByRole("button", { name: "Edit note" });
    await user.click(editNoteButtons[0]!);
    const editBox = screen.getByLabelText("Optional feedback reason");
    await user.clear(editBox);
    await user.type(editBox, "Spot on revised");
    await user.click(screen.getByRole("button", { name: "Save note" }));
    await waitFor(() => {
      expect(submitSpy).toHaveBeenCalledWith("ws-1", "m-2", {
        rating: "up",
        reason: "Spot on revised",
      });
    });
    await screen.findByText("Note: Spot on revised");
    expect(upButtons[0]).toHaveAttribute("aria-pressed", "true");

    // 3. Withdraw active rating on m-3 by clicking active Helpful button again
    await user.click(upButtons[1]!);
    await waitFor(() => {
      expect(deleteSpy).toHaveBeenCalledWith("ws-1", "m-3");
    });
    await screen.findByText("Feedback removed");
    expect(upButtons[1]).toHaveAttribute("aria-pressed", "false");

    const cachedAfterDelete = queryClient.getQueryData<ConversationDetailResponse>(
      queryKeys.conversationDetail("ws-1", "conv-1"),
    );
    expect(cachedAfterDelete?.messages[2]?.feedback).toBeNull();
  });

  it("shows loading state preventing duplicate clicks and recovers cleanly from API errors", async () => {
    const user = userEvent.setup();
    vi.spyOn(apiClient, "getConversationDetail").mockResolvedValue(
      makeDetail([
        {
          id: "m-2",
          seq: 2,
          role: "assistant",
          content: "Answer text",
          citations: [],
          prompt_tokens: 10,
          completion_tokens: 5,
          prompt_version: "v1",
          pipeline_version: "p1",
          created_at: "2026-12-10T00:00:01Z",
          feedback: null,
        },
      ]),
    );

    const pendingReject: { fn?: (err: unknown) => void } = {};
    const submitSpy = vi
      .spyOn(apiClient, "submitMessageFeedback")
      .mockImplementationOnce(
        () =>
          new Promise((_resolve, reject) => {
            pendingReject.fn = reject;
          }),
      )
      .mockResolvedValueOnce({
        id: "fb-retry",
        message_id: "m-2",
        rating: "up",
        reason: null,
        created_at: "2026-12-10T00:01:00Z",
      });

    renderWorkspace("conv-1");
    await screen.findByText("Answer text");

    const upBtn = screen.getByRole("button", { name: "Helpful" });
    await user.click(upBtn);

    // Loading state disables controls and blocks duplicate submissions
    await screen.findByText("Saving...");
    expect(upBtn).toBeDisabled();
    await user.click(upBtn);
    expect(submitSpy).toHaveBeenCalledTimes(1);

    // Simulate failure -> shows accessible alert with Retry
    pendingReject.fn?.(new apiClient.ApiError(500, "INTERNAL", "Server temporarily busy."));
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Server temporarily busy.");

    await user.click(screen.getByRole("button", { name: "Retry" }));
    await screen.findByText("Feedback saved");
    expect(upBtn).toHaveAttribute("aria-pressed", "true");
    expect(submitSpy).toHaveBeenCalledTimes(2);
  });

  it("sends minimal POST/DELETE feedback requests with credentials and zero private IDs", async () => {
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            id: "fb-1",
            message_id: "m-2",
            rating: "down",
            reason: "Too brief",
            created_at: "2026-12-10T00:00:00Z",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      )
      .mockResolvedValueOnce(new Response(null, { status: 204 }));

    const saved = await apiClient.submitMessageFeedback("ws-1", "m-2", {
      rating: "down",
      reason: "Too brief",
    });
    expect(saved.rating).toBe("down");

    const firstCall = fetchSpy.mock.calls[0];
    expect(firstCall).toBeDefined();
    const [postUrl, postInit] = firstCall!;
    expect(postUrl).toBe("/api/v1/workspaces/ws-1/messages/m-2/feedback");
    expect(postInit?.method).toBe("POST");
    expect(postInit?.credentials).toBe("include");
    const parsedBody = JSON.parse(String(postInit?.body)) as Record<string, unknown>;
    expect(parsedBody).toEqual({ rating: "down", reason: "Too brief" });
    expect("user_id" in parsedBody).toBe(false);
    expect("trace_id" in parsedBody).toBe(false);
    expect("conversation_id" in parsedBody).toBe(false);

    await apiClient.deleteMessageFeedback("ws-1", "m-2");
    const secondCall = fetchSpy.mock.calls[1];
    expect(secondCall).toBeDefined();
    const [delUrl, delInit] = secondCall!;
    expect(delUrl).toBe("/api/v1/workspaces/ws-1/messages/m-2/feedback");
    expect(delInit?.method).toBe("DELETE");
    expect(delInit?.credentials).toBe("include");
  });

  it("isolates pending feedback mutations safely when switching conversations", async () => {
    const user = userEvent.setup();
    vi.spyOn(apiClient, "getConversationDetail").mockImplementation(async (_wsId, convId) => ({
      ...makeDetail([
        {
          id: convId === "conv-1" ? "m-conv1" : "m-conv2",
          seq: 1,
          role: "assistant",
          content: convId === "conv-1" ? "Answer in conv 1" : "Answer in conv 2",
          citations: [],
          prompt_tokens: 10,
          completion_tokens: 5,
          prompt_version: "v1",
          pipeline_version: "p1",
          created_at: "2026-12-10T00:00:01Z",
          feedback: null,
        },
      ]),
      id: convId,
    }));

    const deferred: { resolve?: (val: FeedbackResponse) => void } = {};
    vi.spyOn(apiClient, "submitMessageFeedback").mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          deferred.resolve = resolve;
        }),
    );

    const { queryClient, rerender } = renderWorkspace("conv-1");
    await screen.findByText("Answer in conv 1");

    await user.click(screen.getByRole("button", { name: "Helpful" }));
    await screen.findByText("Saving...");

    // Switch conversation while conv-1 feedback submission is still in flight
    rerender(
      <QueryClientProvider client={queryClient}>
        <ChatWorkspace
          workspaceId="ws-1"
          conversationId="conv-2"
          selectedCitationIndex={null}
          onConversationCreated={vi.fn()}
          onInspectCitations={vi.fn()}
        />
      </QueryClientProvider>,
    );

    await screen.findByText("Answer in conv 2");
    expect(screen.queryByText("Saving...")).not.toBeInTheDocument();
    expect(screen.queryByText("Feedback saved")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Helpful" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "Helpful" })).toHaveAttribute(
      "aria-pressed",
      "false",
    );

    // Resolve conv-1's pending mutation and confirm it updates ONLY conv-1 cache
    deferred.resolve?.({
      id: "fb-conv1",
      message_id: "m-conv1",
      rating: "up",
      reason: null,
      created_at: "2026-12-10T00:02:00Z",
    });

    await waitFor(() => {
      const conv1Cached = queryClient.getQueryData<ConversationDetailResponse>(
        queryKeys.conversationDetail("ws-1", "conv-1"),
      );
      expect(conv1Cached?.messages[0]?.feedback?.rating).toBe("up");
    });

    const conv2Cached = queryClient.getQueryData<ConversationDetailResponse>(
      queryKeys.conversationDetail("ws-1", "conv-2"),
    );
    expect(conv2Cached?.messages[0]?.feedback).toBeNull();
    expect(screen.getByRole("button", { name: "Helpful" })).toHaveAttribute(
      "aria-pressed",
      "false",
    );
  });
});
