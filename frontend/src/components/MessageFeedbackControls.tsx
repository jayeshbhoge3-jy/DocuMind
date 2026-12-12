import { useState, type FormEvent } from "react";
import { ApiError } from "../api/client";
import type { FeedbackRating, MessageResponse } from "../api/types";
import {
  useDeleteMessageFeedbackMutation,
  useSubmitMessageFeedbackMutation,
} from "../state/workspaceHooks";

const MAX_REASON_CHARS = 1000;
const MAX_REASON_BYTES = 4096;

interface MessageFeedbackControlsProps {
  workspaceId: string;
  conversationId: string | null;
  message: MessageResponse;
}

function formatFeedbackError(err: unknown): string {
  if (err instanceof ApiError) {
    return err.message;
  }
  if (err instanceof Error && err.message.trim()) {
    return err.message;
  }
  return "Could not update feedback. Please try again.";
}

function ThumbUpIcon() {
  return (
    <svg
      aria-hidden="true"
      width="14"
      height="14"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <path d="M7 10v12" />
      <path d="M15 5.88 14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2a3.13 3.13 0 0 1 3 3.88Z" />
    </svg>
  );
}

function ThumbDownIcon() {
  return (
    <svg
      aria-hidden="true"
      width="14"
      height="14"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <path d="M17 14V2" />
      <path d="M9 18.12 10 14H4.17a2 2 0 0 1-1.92-2.56l2.33-8A2 2 0 0 1 6.5 2H20a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-2.76a2 2 0 0 0-1.79 1.11L12 22a3.13 3.13 0 0 1-3-3.88Z" />
    </svg>
  );
}

export function MessageFeedbackControls({
  workspaceId,
  conversationId,
  message,
}: MessageFeedbackControlsProps) {
  const submitMutation = useSubmitMessageFeedbackMutation(workspaceId, conversationId);
  const deleteMutation = useDeleteMessageFeedbackMutation(workspaceId, conversationId);

  const [isNoteOpen, setIsNoteOpen] = useState(false);
  const [noteDraft, setNoteDraft] = useState(() => message.feedback?.reason ?? "");
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [pendingAction, setPendingAction] = useState<"submit" | "delete" | null>(null);
  const [retryOperation, setRetryOperation] = useState<(() => void) | null>(null);

  if (message.role !== "assistant" || !message.id) {
    return null;
  }

  const currentFeedback = message.feedback ?? null;
  const currentRating = currentFeedback?.rating ?? null;
  const currentReason = currentFeedback?.reason ?? null;
  const isBusy = submitMutation.isPending || deleteMutation.isPending;

  async function runSubmit(rating: FeedbackRating, reason: string | null, closeNoteAfter = false) {
    setErrorMessage(null);
    setStatusMessage(null);
    setPendingAction("submit");
    setRetryOperation(() => () => {
      void runSubmit(rating, reason, closeNoteAfter);
    });
    try {
      await submitMutation.mutateAsync({
        messageId: message.id,
        rating,
        reason,
        targetWorkspaceId: workspaceId,
        targetConversationId: conversationId,
      });
      if (closeNoteAfter) {
        setIsNoteOpen(false);
        setStatusMessage("Note saved");
      } else {
        setStatusMessage("Feedback saved");
      }
      setRetryOperation(null);
    } catch (err) {
      setErrorMessage(formatFeedbackError(err));
    } finally {
      setPendingAction(null);
    }
  }

  async function runWithdraw() {
    setErrorMessage(null);
    setStatusMessage(null);
    setPendingAction("delete");
    setRetryOperation(() => () => {
      void runWithdraw();
    });
    try {
      await deleteMutation.mutateAsync({
        messageId: message.id,
        targetWorkspaceId: workspaceId,
        targetConversationId: conversationId,
      });
      setIsNoteOpen(false);
      setNoteDraft("");
      setStatusMessage("Feedback removed");
      setRetryOperation(null);
    } catch (err) {
      setErrorMessage(formatFeedbackError(err));
    } finally {
      setPendingAction(null);
    }
  }

  function handleToggleRating(target: FeedbackRating) {
    if (isBusy) {
      return;
    }
    if (currentRating === target) {
      void runWithdraw();
      return;
    }
    if (target === "down") {
      setNoteDraft(currentReason ?? "");
      setIsNoteOpen(true);
    }
    void runSubmit(target, currentReason ?? null, false);
  }

  function handleOpenNote() {
    setErrorMessage(null);
    setNoteDraft(currentReason ?? "");
    setIsNoteOpen(true);
  }

  function handleSaveNote(event: FormEvent) {
    event.preventDefault();
    if (isBusy) {
      return;
    }
    const trimmed = noteDraft.trim();
    if (trimmed.length > MAX_REASON_CHARS) {
      setErrorMessage(`Feedback note must be at most ${MAX_REASON_CHARS} characters.`);
      return;
    }
    const byteLength = new TextEncoder().encode(trimmed).length;
    if (byteLength > MAX_REASON_BYTES) {
      setErrorMessage(`Feedback note must be at most ${MAX_REASON_BYTES} UTF-8 bytes.`);
      return;
    }
    const ratingToSend: FeedbackRating = currentRating ?? "down";
    void runSubmit(ratingToSend, trimmed ? trimmed : null, true);
  }

  return (
    <div className="feedback-root" aria-label="Answer feedback controls">
      <div className="feedback-bar">
        <div className="feedback-actions">
          <button
            type="button"
            className={`feedback-btn ${currentRating === "up" ? "active-up" : ""}`}
            aria-label="Helpful"
            aria-pressed={currentRating === "up"}
            disabled={isBusy}
            onClick={() => handleToggleRating("up")}
            title={currentRating === "up" ? "Remove helpful rating" : "Mark answer helpful"}
          >
            <ThumbUpIcon />
            <span>Helpful</span>
          </button>

          <button
            type="button"
            className={`feedback-btn ${currentRating === "down" ? "active-down" : ""}`}
            aria-label="Not helpful"
            aria-pressed={currentRating === "down"}
            disabled={isBusy}
            onClick={() => handleToggleRating("down")}
            title={currentRating === "down" ? "Remove not helpful rating" : "Mark answer not helpful"}
          >
            <ThumbDownIcon />
            <span>Not helpful</span>
          </button>

          {currentRating !== null && !isNoteOpen && (
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              disabled={isBusy}
              onClick={handleOpenNote}
            >
              {currentReason ? "Edit note" : "Add note"}
            </button>
          )}
        </div>

        <div className="feedback-status-slot">
          {isBusy ? (
            <span className="feedback-status" aria-live="polite">
              {pendingAction === "delete" ? "Removing..." : "Saving..."}
            </span>
          ) : statusMessage ? (
            <span className="feedback-status success" role="status">
              {statusMessage}
            </span>
          ) : null}
        </div>
      </div>

      {currentReason && !isNoteOpen && (
        <p className="feedback-note-preview">Note: {currentReason}</p>
      )}

      {isNoteOpen && (
        <form className="feedback-editor" onSubmit={handleSaveNote}>
          <textarea
            className="feedback-textarea"
            aria-label="Optional feedback reason"
            placeholder="Optional: share what was helpful or what was missing..."
            maxLength={MAX_REASON_CHARS}
            value={noteDraft}
            onChange={(e) => setNoteDraft(e.target.value)}
            disabled={isBusy}
          />
          <div className="feedback-editor-footer">
            <span className="feedback-char-count">
              {noteDraft.trim().length} / {MAX_REASON_CHARS}
            </span>
            <div style={{ display: "flex", gap: "6px" }}>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                disabled={isBusy}
                onClick={() => {
                  setIsNoteOpen(false);
                  setNoteDraft(currentReason ?? "");
                  setErrorMessage(null);
                }}
              >
                Cancel
              </button>
              <button type="submit" className="btn btn-primary btn-sm" disabled={isBusy}>
                Save note
              </button>
            </div>
          </div>
        </form>
      )}

      {errorMessage && (
        <div className="banner banner-error feedback-error" role="alert">
          <span>{errorMessage}</span>
          <div style={{ display: "flex", gap: "6px", flexShrink: 0 }}>
            {retryOperation && (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={isBusy}
                onClick={retryOperation}
              >
                Retry
              </button>
            )}
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={() => {
                setErrorMessage(null);
                setRetryOperation(null);
              }}
            >
              Dismiss
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
