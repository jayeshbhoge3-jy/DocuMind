import { useState } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import * as apiClient from "../api/client";
import * as sseModule from "../api/sse";
import type { CitationResponse } from "../api/types";
import { ChatWorkspace } from "../components/ChatWorkspace";
import { CitationPanel } from "../components/CitationPanel";
import * as authModule from "../state/useAuth";

function renderChat(props: {
  conversationId?: string | null;
  onConversationCreated?: (id: string) => void;
  onInspectCitations?: (c: CitationResponse[], idx?: number) => void;
}) {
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

  return render(
    <QueryClientProvider client={client}>
      <ChatWorkspace
        workspaceId="ws-1"
        conversationId={props.conversationId ?? null}
        selectedCitationIndex={null}
        onConversationCreated={props.onConversationCreated ?? vi.fn()}
        onInspectCitations={props.onInspectCitations ?? vi.fn()}
      />
    </QueryClientProvider>,
  );
}

describe("ChatWorkspace and CitationPanel", () => {
  it("loads conversation history in order and downloads citation source via signed URL", async () => {
    const user = userEvent.setup();
    const citations: CitationResponse[] = [
      {
        citation_index: 1,
        chunk_id: "ch-1",
        document_id: "doc-1",
        filename: "handbook.pdf",
        source_url: null,
        page: 4,
        heading: "Leave Policy",
      },
    ];

    vi.spyOn(apiClient, "getConversationDetail").mockResolvedValue({
      id: "conv-1",
      workspace_id: "ws-1",
      title: "Leave Policy",
      snapshot_max_seq: 2,
      created_at: "2026-12-05T00:00:00Z",
      updated_at: "2026-12-05T00:00:00Z",
      messages: [
        {
          id: "m1",
          seq: 1,
          role: "user",
          content: "How many leave days?",
          citations: [],
          prompt_tokens: null,
          completion_tokens: null,
          prompt_version: null,
          pipeline_version: null,
          created_at: "2026-12-05T00:00:00Z",
        },
        {
          id: "m2",
          seq: 2,
          role: "assistant",
          content: "Staff accrue 2 days per month [1].",
          citations,
          prompt_tokens: 50,
          completion_tokens: 12,
          prompt_version: "v1",
          pipeline_version: "phase6-v1",
          created_at: "2026-12-05T00:00:01Z",
        },
      ],
    });

    const inspectSpy = vi.fn();
    renderChat({ conversationId: "conv-1", onInspectCitations: inspectSpy });

    await screen.findByText("Staff accrue 2 days per month [1].");
    expect(screen.getByText("#1")).toBeInTheDocument();
    expect(screen.getByText("#2")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /\[1\] handbook\.pdf/ }));
    expect(inspectSpy).toHaveBeenCalledWith(citations, 1);

    // Render CitationPanel & test signed download URL
    const dlSpy = vi.spyOn(apiClient, "getDocumentDownloadUrl").mockResolvedValue({
      url: "https://minio.local/presigned-doc",
      expires_in_seconds: 300,
      filename: "handbook.pdf",
    });
    const openSpy = vi.spyOn(window, "open").mockImplementation(() => null);

    render(<CitationPanel citations={citations} highlightedIndex={1} />);
    expect(screen.getByText("Page 4 · Section: Leave Policy")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Download original" }));
    expect(dlSpy).toHaveBeenCalledWith("doc-1");
    expect(openSpy).toHaveBeenCalledWith(
      "https://minio.local/presigned-doc",
      "_blank",
      "noopener,noreferrer",
    );
  });

  it("reuses identical idempotency key for identical transient failure retry and shows 429 countdown", async () => {
    const user = userEvent.setup();

    vi.spyOn(sseModule, "generateIdempotencyKey").mockReturnValue("fixed-key-1");
    const streamSpy = vi
      .spyOn(sseModule, "streamChat")
      .mockRejectedValueOnce(new apiClient.ApiError(429, "RATE_LIMITED", "Slow down", "", 5));

    renderChat({});

    await user.type(screen.getByLabelText("Chat question input"), "What is SLA?");
    await user.click(screen.getByRole("button", { name: "Send" }));

    await screen.findByText(/Retry available in/i);
    expect(screen.getByText(/RATE_LIMITED:/)).toBeInTheDocument();
    expect(streamSpy).toHaveBeenCalledTimes(1);
    expect(streamSpy.mock.calls[0]?.[0].idempotencyKey).toBe("fixed-key-1");
  });

  it("displays cancelled banner without saving partial response when stopped mid-stream", async () => {
    const user = userEvent.setup();

    vi.spyOn(sseModule, "streamChat").mockImplementation(async (params) => {
      params.onStatus?.("generating");
      params.onToken?.("Partial draft...");
      return {
        outcome: "cancelled",
        idempotencyKey: params.idempotencyKey,
        answer: "",
        citations: null,
        done: null,
        error: null,
      };
    });

    renderChat({});
    await user.type(screen.getByLabelText("Chat question input"), "Tell me everything");
    await user.click(screen.getByRole("button", { name: "Send" }));

    await waitFor(() => {
      expect(
        screen.getByText("Response cancelled — partial text was not saved"),
      ).toBeInTheDocument();
    });
  });

  it("clicks Stop button mid-stream to abort active request and preserves key on retry after network error", async () => {
    const user = userEvent.setup();
    vi.spyOn(sseModule, "generateIdempotencyKey").mockReturnValue("preserved-key-99");

    const streamSpy = vi
      .spyOn(sseModule, "streamChat")
      .mockImplementationOnce(async (params) => {
        params.onStatus?.("generating");
        params.onToken?.("Streaming token...");
        return await new Promise((resolve) => {
          params.signal.addEventListener("abort", () => {
            resolve({
              outcome: "cancelled",
              idempotencyKey: params.idempotencyKey,
              answer: "",
              citations: null,
              done: null,
              error: null,
            });
          });
        });
      })
      .mockRejectedValueOnce(new Error("Temporary socket failure"))
      .mockResolvedValueOnce({
        outcome: "completed",
        idempotencyKey: "preserved-key-99",
        answer: "Recovered answer [1].",
        citations: { citations: [], warnings: [], insufficient_evidence: false },
        done: {
          conversation_id: "c-rec",
          message_id: "m-rec",
          snapshot_max_seq: 0,
          prompt_version: "v1",
          pipeline_version: "phase6-v1",
          latency_ms: 10,
        },
        error: null,
      });

    vi.spyOn(apiClient, "getConversationDetail").mockResolvedValue({
      id: "c-rec",
      workspace_id: "ws-1",
      title: "SLA",
      snapshot_max_seq: 2,
      created_at: "",
      updated_at: "",
      messages: [],
    });
    vi.spyOn(apiClient, "listConversations").mockResolvedValue({ items: [] });

    renderChat({});

    // 1. Mid-stream Stop button aborts active AbortSignal cleanly
    await user.type(screen.getByLabelText("Chat question input"), "Check SLA");
    await user.click(screen.getByRole("button", { name: "Send" }));

    await screen.findByText("Streaming token...");
    await user.click(screen.getByRole("button", { name: "Stop" }));
    await screen.findByText("Response cancelled — partial text was not saved");
    await user.click(screen.getByRole("button", { name: "Dismiss" }));

    // 2. Transient network failure allows Retry preserving exact logical idempotency key
    await user.click(screen.getByRole("button", { name: "Send" }));
    await screen.findByText(/NETWORK_ERROR:/);
    await user.click(screen.getByRole("button", { name: "Retry" }));

    await waitFor(() => {
      expect(streamSpy).toHaveBeenCalledTimes(3);
    });
    expect(streamSpy.mock.calls[1]?.[0].idempotencyKey).toBe("preserved-key-99");
    expect(streamSpy.mock.calls[2]?.[0].idempotencyKey).toBe("preserved-key-99");
  });

  it("renders only safe external citation URLs and blocks unsafe schemes", async () => {
    const user = userEvent.setup();
    const citations: CitationResponse[] = [
      {
        citation_index: 1,
        chunk_id: "ch-safe",
        document_id: "doc-safe",
        filename: "public-guide.html",
        source_url: "https://docs.example.com/guide",
        page: null,
        heading: "Overview",
      },
      {
        citation_index: 2,
        chunk_id: "ch-unsafe",
        document_id: "doc-unsafe",
        filename: "bad.html",
        source_url: "javascript:alert(1)",
        page: null,
        heading: "Bad",
      },
    ];

    vi.spyOn(apiClient, "getDocumentDownloadUrl").mockResolvedValue({
      url: "javascript:alert(2)",
      expires_in_seconds: 300,
      filename: "bad.html",
    });
    const openSpy = vi.spyOn(window, "open").mockImplementation(() => null);

    render(<CitationPanel citations={citations} highlightedIndex={null} />);

    const safeLink = screen.getByRole("link", { name: "https://docs.example.com/guide" });
    expect(safeLink).toHaveAttribute("href", "https://docs.example.com/guide");
    expect(safeLink).toHaveAttribute("target", "_blank");
    expect(safeLink).toHaveAttribute("rel", "noopener noreferrer");

    expect(screen.getAllByRole("link")).toHaveLength(1);
    expect(screen.getByText("Blocked unsafe external source URL")).toBeInTheDocument();

    const downloadButtons = screen.getAllByRole("button", { name: "Download original" });
    await user.click(downloadButtons[1]!);
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Blocked unsafe download URL returned by backend.",
    );
    expect(openSpy).not.toHaveBeenCalled();
  });

  it("populates input from starter prompt and renders streaming stage and verified badge", async () => {
    const user = userEvent.setup();
    vi.spyOn(sseModule, "generateIdempotencyKey").mockReturnValue("ui3-key-1");

    let resolveStream!: (value: sseModule.StreamChatResult) => void;
    vi.spyOn(sseModule, "streamChat").mockImplementation(async (params) => {
      params.onStatus?.("generating");
      params.onToken?.("Policy requires 15 days notice [1].");
      return await new Promise<sseModule.StreamChatResult>((resolve) => {
        resolveStream = resolve;
      });
    });

    vi.spyOn(apiClient, "getConversationDetail").mockResolvedValue({
      id: "conv-ui3",
      workspace_id: "ws-1",
      title: "Policies",
      snapshot_max_seq: 2,
      created_at: "",
      updated_at: "",
      messages: [
        {
          id: "m-u1",
          seq: 1,
          role: "user",
          content: "Summarize the key policies and requirements across my uploaded documents.",
          citations: [],
          prompt_tokens: null,
          completion_tokens: null,
          prompt_version: null,
          pipeline_version: null,
          created_at: "2026-01-01T00:00:00Z",
        },
        {
          id: "m-a1",
          seq: 2,
          role: "assistant",
          content: "Policy requires 15 days notice [1].",
          citations: [
            {
              citation_index: 1,
              chunk_id: "ch-1",
              document_id: "doc-1",
              filename: "policies.pdf",
              source_url: null,
              page: 2,
              heading: "Notice",
            },
          ],
          prompt_tokens: 40,
          completion_tokens: 15,
          prompt_version: "v1",
          pipeline_version: "phase6-v1",
          created_at: "2026-01-01T00:00:01Z",
        },
      ],
    });
    vi.spyOn(apiClient, "listConversations").mockResolvedValue({ items: [] });

    function StatefulChat() {
      const [convId, setConvId] = useState<string | null>(null);
      return (
        <ChatWorkspace
          workspaceId="ws-1"
          conversationId={convId}
          selectedCitationIndex={null}
          onConversationCreated={setConvId}
          onInspectCitations={vi.fn()}
        />
      );
    }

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
    render(
      <QueryClientProvider client={client}>
        <StatefulChat />
      </QueryClientProvider>,
    );

    expect(
      screen.getByText("Ask grounded questions over your workspace documents"),
    ).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Summarize key policies/i }));
    const input = screen.getByLabelText("Chat question input") as HTMLTextAreaElement;
    expect(input.value).toBe(
      "Summarize the key policies and requirements across my uploaded documents.",
    );

    await user.click(screen.getByRole("button", { name: "Send" }));

    expect(await screen.findByText("Generating answer")).toBeInTheDocument();
    expect(screen.getByText("Policy requires 15 days notice [1].")).toBeInTheDocument();

    resolveStream({
      outcome: "completed",
      idempotencyKey: "ui3-key-1",
      answer: "Policy requires 15 days notice [1].",
      citations: {
        citations: [
          {
            citation_index: 1,
            chunk_id: "ch-1",
            document_id: "doc-1",
            filename: "policies.pdf",
            source_url: null,
            page: 2,
            heading: "Notice",
          },
        ],
        warnings: [],
        insufficient_evidence: false,
      },
      done: {
        conversation_id: "conv-ui3",
        message_id: "m-a1",
        snapshot_max_seq: 2,
        prompt_version: "v1",
        pipeline_version: "phase6-v1",
        latency_ms: 42,
      },
      error: null,
    });

    expect(await screen.findByText("Verified · 1 source")).toBeInTheDocument();
  });

  it("renders Source Inspector header and Focused badge on highlighted citation", () => {
    const citations: CitationResponse[] = [
      {
        citation_index: 1,
        chunk_id: "ch-1",
        document_id: "doc-1",
        filename: "handbook.pdf",
        source_url: null,
        page: 3,
        heading: "Security",
      },
      {
        citation_index: 2,
        chunk_id: "ch-2",
        document_id: "doc-2",
        filename: "sla.pdf",
        source_url: null,
        page: 1,
        heading: "Response Time",
      },
    ];

    render(<CitationPanel citations={citations} highlightedIndex={2} />);

    expect(screen.getByText("Source Inspector")).toBeInTheDocument();
    expect(screen.getByText("2 sources")).toBeInTheDocument();
    expect(screen.getByText("Focused")).toBeInTheDocument();
    expect(screen.getByText("sla.pdf").closest(".citation-card")).toHaveClass("highlighted");
  });
});
