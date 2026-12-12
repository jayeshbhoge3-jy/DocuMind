import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { ApiError } from "../api/client";
import { generateIdempotencyKey, streamChat } from "../api/sse";
import type { ChatStreamStage, CitationResponse, MessageResponse } from "../api/types";
import { useAuth } from "../state/useAuth";
import { queryKeys, useConversationDetailQuery } from "../state/workspaceHooks";
import { MessageFeedbackControls } from "./MessageFeedbackControls";
import { SafeMarkdown } from "./SafeMarkdown";

interface ChatWorkspaceProps {
  workspaceId: string | null;
  conversationId: string | null;
  selectedCitationIndex: number | null;
  onConversationCreated: (conversationId: string) => void;
  onInspectCitations: (citations: CitationResponse[], focusIndex?: number) => void;
}

interface PendingTurnState {
  question: string;
  draftAnswer: string;
  stage: ChatStreamStage | null;
  isStreaming: boolean;
  cancelled: boolean;
  citations: CitationResponse[];
  warnings: string[];
  insufficientEvidence: boolean;
}

const STAGE_ORDER: readonly ChatStreamStage[] = [
  "rewriting",
  "retrieving",
  "reranking",
  "generating",
];

const STAGE_LABELS: Record<ChatStreamStage, string> = {
  rewriting: "Rewriting query",
  retrieving: "Retrieving documents",
  reranking: "Reranking passages",
  generating: "Generating answer",
};

const STARTER_PROMPTS: ReadonlyArray<{ label: string; prompt: string }> = [
  {
    label: "Summarize key policies",
    prompt: "Summarize the key policies and requirements across my uploaded documents.",
  },
  {
    label: "Extract SLAs & deadlines",
    prompt: "List any SLA timelines, limits, or compliance deadlines mentioned in the workspace.",
  },
  {
    label: "Identify risks & exceptions",
    prompt: "What are the main risks, exceptions, or escalation steps documented?",
  },
];

function formatWarningLabel(code: string): string {
  switch (code) {
    case "answer_lacks_valid_citations":
      return "Strict citation fallback applied: no verifiable source citations matched the generated draft.";
    case "fabricated_citation_removed":
      return "Unverified citation markers were stripped from the final answer.";
    default:
      return code;
  }
}

function OrbitalSparkIcon() {
  return (
    <svg
      aria-hidden="true"
      width="24"
      height="24"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <circle cx="12" cy="12" r="4" />
      <ellipse cx="12" cy="12" rx="10" ry="4.4" transform="rotate(-24 12 12)" />
    </svg>
  );
}

export function ChatWorkspace({
  workspaceId,
  conversationId,
  selectedCitationIndex,
  onConversationCreated,
  onInspectCitations,
}: ChatWorkspaceProps) {
  const { refreshSession } = useAuth();
  const queryClient = useQueryClient();
  const detailQuery = useConversationDetailQuery(workspaceId, conversationId);

  const [input, setInput] = useState("");
  const [pendingTurn, setPendingTurn] = useState<PendingTurnState | null>(null);
  const [errorBanner, setErrorBanner] = useState<{
    code: string;
    message: string;
    retryableSamePayload?: boolean;
  } | null>(null);
  const [rateLimitSeconds, setRateLimitSeconds] = useState<number>(0);

  const abortControllerRef = useRef<AbortController | null>(null);
  const logicalRequestRef = useRef<{ signature: string; key: string } | null>(null);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  useEffect(() => {
    setPendingTurn(null);
    setErrorBanner(null);
    logicalRequestRef.current = null;
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }
  }, [workspaceId, conversationId]);

  useEffect(() => {
    if (rateLimitSeconds <= 0) {
      return;
    }
    const timer = window.setInterval(() => {
      setRateLimitSeconds((prev) => (prev <= 1 ? 0 : prev - 1));
    }, 1000);
    return () => window.clearInterval(timer);
  }, [rateLimitSeconds]);

  const messages: MessageResponse[] = detailQuery.data?.messages ?? [];

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "auto" });
  }, [messages.length, pendingTurn?.draftAnswer, pendingTurn?.stage]);

  function resolveKeyForRequest(questionText: string, forceNewKey = false): string {
    const sig = JSON.stringify({
      workspaceId,
      conversationId: conversationId ?? null,
      question: questionText,
    });
    if (!forceNewKey && logicalRequestRef.current && logicalRequestRef.current.signature === sig) {
      return logicalRequestRef.current.key;
    }
    const key = generateIdempotencyKey();
    logicalRequestRef.current = { signature: sig, key };
    return key;
  }

  async function executeStream(questionText: string, forceNewKey = false) {
    if (!workspaceId) {
      return;
    }
    const trimmed = questionText.trim();
    if (!trimmed) {
      return;
    }

    const idempotencyKey = resolveKeyForRequest(trimmed, forceNewKey);
    const controller = new AbortController();
    abortControllerRef.current = controller;

    setErrorBanner(null);
    setPendingTurn({
      question: trimmed,
      draftAnswer: "",
      stage: "retrieving",
      isStreaming: true,
      cancelled: false,
      citations: [],
      warnings: [],
      insufficientEvidence: false,
    });

    try {
      const result = await streamChat({
        workspaceId,
        question: trimmed,
        conversationId,
        idempotencyKey,
        signal: controller.signal,
        onStatus: (stage) => {
          setPendingTurn((prev) => (prev ? { ...prev, stage } : prev));
        },
        onToken: (delta) => {
          setPendingTurn((prev) =>
            prev ? { ...prev, draftAnswer: prev.draftAnswer + delta } : prev,
          );
        },
        onCitations: (citEvent) => {
          onInspectCitations(citEvent.citations);
          setPendingTurn((prev) => {
            if (!prev) {
              return prev;
            }
            return {
              ...prev,
              draftAnswer:
                typeof citEvent.final_answer === "string"
                  ? citEvent.final_answer
                  : prev.draftAnswer,
              citations: citEvent.citations,
              warnings: citEvent.warnings,
              insufficientEvidence: citEvent.insufficient_evidence,
            };
          });
        },
        onUnauthorized: () => {
          void refreshSession();
        },
      });

      if (result.outcome === "cancelled") {
        // Claim is failed/abandoned on server after disconnect -> future retry needs fresh key.
        logicalRequestRef.current = null;
        setPendingTurn((prev) =>
          prev
            ? {
                ...prev,
                isStreaming: false,
                stage: null,
                cancelled: true,
              }
            : null,
        );
        return;
      }

      if (result.outcome === "error" && result.error) {
        logicalRequestRef.current = null;
        if (result.error.retry_after && result.error.retry_after > 0) {
          setRateLimitSeconds(result.error.retry_after);
        }
        setErrorBanner({
          code: result.error.code,
          message: result.error.message,
          retryableSamePayload: false,
        });
        setPendingTurn(null);
        return;
      }

      if (result.outcome === "completed" && result.done) {
        logicalRequestRef.current = null;
        setInput("");
        const finalConvId = result.done.conversation_id;
        onConversationCreated(finalConvId);
        await queryClient.invalidateQueries({
          queryKey: queryKeys.conversations(workspaceId),
        });
        await queryClient.invalidateQueries({
          queryKey: queryKeys.conversationDetail(workspaceId, finalConvId),
        });
        setPendingTurn(null);
      }
    } catch (err) {
      if (err instanceof ApiError) {
        if (err.retryAfter !== null) {
          setRateLimitSeconds(err.retryAfter);
        }
        if (err.code === "IDEMPOTENCY_CLAIM_ABANDONED") {
          logicalRequestRef.current = null;
        }
        setErrorBanner({
          code: err.code,
          message: err.message,
          retryableSamePayload:
            err.code !== "IDEMPOTENCY_CLAIM_ABANDONED" && err.status !== 409,
        });
      } else {
        setErrorBanner({
          code: "NETWORK_ERROR",
          message: "Network failure while connecting to streaming chat endpoint.",
          retryableSamePayload: true,
        });
      }
      setPendingTurn(null);
    } finally {
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
      }
    }
  }

  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    if (pendingTurn?.isStreaming || rateLimitSeconds > 0) {
      return;
    }
    void executeStream(input);
  }

  function handleStop() {
    abortControllerRef.current?.abort();
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      if (!pendingTurn?.isStreaming && rateLimitSeconds <= 0 && input.trim()) {
        void executeStream(input);
      }
    }
  }

  function handleSelectStarter(prompt: string) {
    setInput(prompt);
    textareaRef.current?.focus();
  }

  if (!workspaceId) {
    return (
      <div className="chat-empty-wrap">
        <div className="glass-panel chat-empty-card">
          <div className="chat-empty-emblem" aria-hidden="true">
            <OrbitalSparkIcon />
          </div>
          <h2 className="chat-empty-title">No workspace selected</h2>
          <p className="chat-empty-desc">
            Create or select a workspace from the left rail to begin asking grounded questions.
          </p>
        </div>
      </div>
    );
  }

  const activeStageIndex = pendingTurn?.stage ? STAGE_ORDER.indexOf(pendingTurn.stage) : -1;

  return (
    <div className="chat-shell">
      <div className="chat-messages">
        {detailQuery.isLoading ? (
          <div className="message-row">
            <div className="glass-panel chat-loading-card" role="status">
              <span className="stage-pulse-dot" aria-hidden="true" />
              <span>Loading conversation history...</span>
            </div>
          </div>
        ) : detailQuery.isError ? (
          <div className="message-row">
            <div className="banner banner-error" role="alert">
              Failed to load conversation history.
            </div>
          </div>
        ) : messages.length === 0 && !pendingTurn ? (
          <div className="chat-empty-wrap">
            <section className="glass-panel chat-empty-card" aria-label="Workspace chat welcome">
              <div className="chat-empty-emblem" aria-hidden="true">
                <OrbitalSparkIcon />
              </div>
              <h2 className="chat-empty-title">
                Ask grounded questions over your workspace documents
              </h2>
              <p className="chat-empty-desc">
                Upload PDF or DOCX files in the Documents panel, then ask anything. Answers cite
                verified passages with page numbers and section headings.
              </p>
              <div className="starter-prompts" aria-label="Starter prompts">
                {STARTER_PROMPTS.map((item) => (
                  <button
                    key={item.label}
                    type="button"
                    className="starter-prompt-btn"
                    onClick={() => handleSelectStarter(item.prompt)}
                  >
                    <span className="starter-prompt-label">{item.label}</span>
                    <span className="starter-prompt-text">{item.prompt}</span>
                  </button>
                ))}
              </div>
            </section>
          </div>
        ) : (
          <>
            {messages.map((msg) => {
              const isUser = msg.role === "user";
              return (
                <div key={msg.id} className="message-row">
                  <article className={`message-card ${isUser ? "user" : "assistant"}`}>
                    <div className="message-header">
                      <div className="message-author-group">
                        <span className="message-author">
                          {isUser ? "You" : "DocuMind"}
                        </span>
                        {!isUser && msg.citations.length > 0 && (
                          <span className="badge badge-success">
                            Verified · {msg.citations.length}{" "}
                            {msg.citations.length === 1 ? "source" : "sources"}
                          </span>
                        )}
                      </div>
                      <span className="message-seq">#{msg.seq}</span>
                    </div>

                    {isUser ? (
                      <div style={{ whiteSpace: "pre-wrap" }}>{msg.content}</div>
                    ) : (
                      <SafeMarkdown content={msg.content} />
                    )}

                    {!isUser && msg.citations.length > 0 && (
                      <div className="citation-pills" aria-label="Message citations">
                        {msg.citations.map((cit) => (
                          <button
                            key={`${cit.chunk_id}-${cit.citation_index}`}
                            type="button"
                            className={`citation-pill ${
                              selectedCitationIndex === cit.citation_index ? "selected" : ""
                            }`}
                            onClick={() => onInspectCitations(msg.citations, cit.citation_index)}
                            title={cit.filename ?? "Inspect source"}
                          >
                            <span className="citation-pill-num">[{cit.citation_index}]</span>
                            <span className="citation-pill-name">{cit.filename || "Source"}</span>
                          </button>
                        ))}
                      </div>
                    )}

                    {!isUser && msg.id && (
                      <MessageFeedbackControls
                        key={msg.id}
                        workspaceId={workspaceId}
                        conversationId={conversationId}
                        message={msg}
                      />
                    )}
                  </article>
                </div>
              );
            })}

            {pendingTurn && (
              <>
                <div className="message-row">
                  <article className="message-card user">
                    <div className="message-header">
                      <span className="message-author">You</span>
                    </div>
                    <div style={{ whiteSpace: "pre-wrap" }}>{pendingTurn.question}</div>
                  </article>
                </div>

                <div className="message-row">
                  {pendingTurn.cancelled ? (
                    <article
                      className="message-card cancelled"
                      aria-label="Cancelled generation notice"
                    >
                      <div className="message-header">
                        <strong>Response cancelled — partial text was not saved</strong>
                      </div>
                      <div
                        style={{
                          fontSize: "13px",
                          color: "var(--status-warning-text)",
                          marginBottom: "10px",
                        }}
                      >
                        You stopped streaming before completion. No incomplete answer was stored in
                        conversation history.
                      </div>
                      <div style={{ display: "flex", gap: "8px" }}>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={() => void executeStream(pendingTurn.question, true)}
                        >
                          Retry as new request
                        </button>
                        <button
                          type="button"
                          className="btn btn-ghost btn-sm"
                          onClick={() => setPendingTurn(null)}
                        >
                          Dismiss
                        </button>
                      </div>
                    </article>
                  ) : (
                    <article className="message-card assistant streaming" aria-live="polite">
                      <div className="message-header">
                        <div className="message-author-group">
                          <span className="message-author">DocuMind</span>
                          {pendingTurn.stage && (
                            <span className="badge badge-info streaming-stage-pill">
                              <span className="stage-pulse-dot" aria-hidden="true" />
                              {STAGE_LABELS[pendingTurn.stage]}
                            </span>
                          )}
                        </div>
                        <div className="stage-stepper" aria-hidden="true">
                          {STAGE_ORDER.map((st, idx) => (
                            <span
                              key={st}
                              className={`stage-step ${
                                idx === activeStageIndex
                                  ? "current"
                                  : idx < activeStageIndex
                                    ? "done"
                                    : ""
                              }`}
                            />
                          ))}
                        </div>
                      </div>

                      {pendingTurn.draftAnswer ? (
                        <SafeMarkdown content={pendingTurn.draftAnswer} />
                      ) : (
                        <div className="streaming-placeholder">
                          {pendingTurn.stage
                            ? `${STAGE_LABELS[pendingTurn.stage]}...`
                            : "Connecting..."}
                        </div>
                      )}

                      {pendingTurn.warnings.length > 0 && (
                        <div
                          className="banner banner-warning"
                          style={{ marginTop: "10px" }}
                          role="status"
                        >
                          <div style={{ display: "flex", flexDirection: "column", gap: "4px" }}>
                            {pendingTurn.warnings.map((w, i) => (
                              <span key={`${w}-${i}`}>{formatWarningLabel(w)}</span>
                            ))}
                          </div>
                        </div>
                      )}

                      {pendingTurn.citations.length > 0 && (
                        <div className="citation-pills" aria-label="Streaming citations">
                          {pendingTurn.citations.map((cit) => (
                            <button
                              key={`${cit.chunk_id}-${cit.citation_index}`}
                              type="button"
                              className={`citation-pill ${
                                selectedCitationIndex === cit.citation_index ? "selected" : ""
                              }`}
                              onClick={() =>
                                onInspectCitations(pendingTurn.citations, cit.citation_index)
                              }
                            >
                              <span className="citation-pill-num">[{cit.citation_index}]</span>
                              <span className="citation-pill-name">{cit.filename || "Source"}</span>
                            </button>
                          ))}
                        </div>
                      )}
                    </article>
                  )}
                </div>
              </>
            )}
          </>
        )}
        <div ref={messagesEndRef} />
      </div>

      <div className="composer-shell">
        <div className="composer-inner">
          {rateLimitSeconds > 0 && (
            <div className="banner banner-warning" role="alert">
              <span>
                Rate limit or daily quota reached. Retry available in{" "}
                <strong>{rateLimitSeconds}s</strong>.
              </span>
            </div>
          )}

          {errorBanner && (
            <div className="banner banner-error" role="alert">
              <div>
                <strong>{errorBanner.code}:</strong> {errorBanner.message}
              </div>
              <div style={{ display: "flex", gap: "6px", flexShrink: 0 }}>
                {input.trim() && (
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    disabled={rateLimitSeconds > 0}
                    onClick={() =>
                      void executeStream(input, !errorBanner.retryableSamePayload)
                    }
                  >
                    {errorBanner.retryableSamePayload ? "Retry" : "Retry as new request"}
                  </button>
                )}
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={() => setErrorBanner(null)}
                >
                  Dismiss
                </button>
              </div>
            </div>
          )}

          <form className="glass-panel composer-glass" onSubmit={handleSubmit}>
            <textarea
              ref={textareaRef}
              className="composer-textarea"
              placeholder="Ask a question about your uploaded documents..."
              aria-label="Chat question input"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              maxLength={2000}
              disabled={Boolean(pendingTurn?.isStreaming)}
            />
            <div className="composer-toolbar">
              <div className="composer-hints">
                <span>Enter to send · Shift+Enter for new line</span>
                {input.length > 1400 && (
                  <span className="composer-counter">{input.length} / 2000</span>
                )}
              </div>
              {pendingTurn?.isStreaming ? (
                <button type="button" className="btn btn-danger btn-sm" onClick={handleStop}>
                  Stop
                </button>
              ) : (
                <button
                  type="submit"
                  className="btn btn-primary btn-sm"
                  disabled={!input.trim() || rateLimitSeconds > 0}
                >
                  Send
                </button>
              )}
            </div>
          </form>
        </div>
      </div>
    </div>
  );
}
