import { ApiError, apiUrl, parseApiErrorResponse } from "./client";
import type {
  ChatStreamStage,
  ParsedSseEvent,
  StreamCitationsEvent,
  StreamDoneEvent,
  StreamErrorEvent,
  StreamMetaEvent,
  StreamStatusEvent,
  StreamTokenEvent,
} from "./types";

export function generateIdempotencyKey(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `req-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

/**
 * Stateful incremental SSE parser handling arbitrary chunk boundaries,
 * multi-byte UTF-8 spans (via streaming TextDecoder), CRLF/LF framing,
 * comment lines (': keep-alive'), and typed DocuMind JSON events.
 */
export class SseStreamParser {
  private readonly decoder = new TextDecoder("utf-8");
  private buffer = "";

  feed(chunk: Uint8Array): ParsedSseEvent[] {
    this.buffer += this.decoder.decode(chunk, { stream: true });
    return this.drainFrames();
  }

  flush(): ParsedSseEvent[] {
    this.buffer += this.decoder.decode();
    if (this.buffer.trim()) {
      // Treat trailing buffered frame without terminating blank line at EOF cleanly.
      this.buffer += "\n\n";
    }
    return this.drainFrames();
  }

  private drainFrames(): ParsedSseEvent[] {
    // Normalize CRLF -> LF cleanly across frames without breaking split chunks.
    // Note: if buffer ends with lone '\r', keep it for next chunk's possible '\n'.
    const hasTrailingCr = this.buffer.endsWith("\r");
    const working = hasTrailingCr ? this.buffer.slice(0, -1) : this.buffer;
    const normalized = working.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
    this.buffer = hasTrailingCr ? `${normalized}\r` : normalized;

    const events: ParsedSseEvent[] = [];
    let separatorIndex = this.buffer.indexOf("\n\n");
    while (separatorIndex !== -1) {
      const rawFrame = this.buffer.slice(0, separatorIndex);
      this.buffer = this.buffer.slice(separatorIndex + 2);
      const parsed = this.parseFrame(rawFrame);
      if (parsed) {
        events.push(parsed);
      }
      separatorIndex = this.buffer.indexOf("\n\n");
    }
    return events;
  }

  private parseFrame(rawFrame: string): ParsedSseEvent | null {
    const lines = rawFrame.split("\n");
    let eventName = "";
    const dataLines: string[] = [];

    for (const line of lines) {
      if (!line || line.startsWith(":")) {
        continue;
      }
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).replace(/^ /, ""));
      }
    }

    if (!eventName || dataLines.length === 0) {
      return null;
    }

    const payload = JSON.parse(dataLines.join("\n")) as unknown;
    switch (eventName) {
      case "meta":
        return { event: "meta", data: payload as StreamMetaEvent };
      case "status":
        return { event: "status", data: payload as StreamStatusEvent };
      case "token":
        return { event: "token", data: payload as StreamTokenEvent };
      case "citations":
        return { event: "citations", data: payload as StreamCitationsEvent };
      case "error":
        return { event: "error", data: payload as StreamErrorEvent };
      case "done":
        return { event: "done", data: payload as StreamDoneEvent };
      default:
        return null;
    }
  }
}

export interface StreamChatParams {
  workspaceId: string;
  question: string;
  conversationId?: string | null;
  idempotencyKey: string;
  signal: AbortSignal;
  onMeta?: (meta: StreamMetaEvent) => void;
  onStatus?: (stage: ChatStreamStage) => void;
  onToken?: (delta: string) => void;
  onCitations?: (citations: StreamCitationsEvent) => void;
  onErrorEvent?: (err: StreamErrorEvent) => void;
  onDone?: (done: StreamDoneEvent) => void;
  onUnauthorized?: () => void;
}

export interface StreamChatResult {
  outcome: "completed" | "cancelled" | "error";
  idempotencyKey: string;
  answer: string;
  citations: StreamCitationsEvent | null;
  done: StreamDoneEvent | null;
  error: StreamErrorEvent | null;
}

export async function streamChat(params: StreamChatParams): Promise<StreamChatResult> {
  let response: Response;
  try {
    response = await fetch(apiUrl(`/workspaces/${params.workspaceId}/chat/stream`), {
      method: "POST",
      credentials: "include",
      signal: params.signal,
      headers: {
        "Content-Type": "application/json",
        "Idempotency-Key": params.idempotencyKey,
      },
      body: JSON.stringify({
        question: params.question,
        conversation_id: params.conversationId ?? null,
      }),
    });
  } catch (err) {
    if (isAbortError(err) || params.signal.aborted) {
      return {
        outcome: "cancelled",
        idempotencyKey: params.idempotencyKey,
        answer: "",
        citations: null,
        done: null,
        error: null,
      };
    }
    throw err;
  }

  if (!response.ok) {
    const apiErr = await parseApiErrorResponse(response);
    if (response.status === 401 && params.onUnauthorized) {
      params.onUnauthorized();
    }
    throw apiErr;
  }

  if (!response.body) {
    throw new ApiError(500, "STREAM_UNSUPPORTED", "ReadableStream is not available.");
  }

  const reader = response.body.getReader();
  const parser = new SseStreamParser();
  const onAbort = () => {
    void reader.cancel().catch(() => {});
  };
  if (params.signal.aborted) {
    onAbort();
  } else {
    params.signal.addEventListener("abort", onAbort, { once: true });
  }

  let answer = "";
  let citationsEvent: StreamCitationsEvent | null = null;
  let doneEvent: StreamDoneEvent | null = null;
  let streamErrorEvent: StreamErrorEvent | null = null;

  const dispatch = (evt: ParsedSseEvent): void => {
    switch (evt.event) {
      case "meta":
        params.onMeta?.(evt.data);
        break;
      case "status":
        params.onStatus?.(evt.data.stage);
        break;
      case "token":
        answer += evt.data.text;
        params.onToken?.(evt.data.text);
        break;
      case "citations":
        citationsEvent = evt.data;
        if (typeof evt.data.final_answer === "string") {
          answer = evt.data.final_answer;
        }
        params.onCitations?.(evt.data);
        break;
      case "error":
        streamErrorEvent = evt.data;
        params.onErrorEvent?.(evt.data);
        break;
      case "done":
        doneEvent = evt.data;
        params.onDone?.(evt.data);
        break;
    }
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        for (const evt of parser.flush()) {
          dispatch(evt);
        }
        break;
      }
      if (value) {
        for (const evt of parser.feed(value)) {
          dispatch(evt);
        }
      }
    }
  } catch (err) {
    if (isAbortError(err) || params.signal.aborted) {
      try {
        await reader.cancel();
      } catch {
        // Ignore stream cancel cleanup noise.
      }
      return {
        outcome: "cancelled",
        idempotencyKey: params.idempotencyKey,
        answer: "",
        citations: null,
        done: null,
        error: null,
      };
    }
    throw err;
  } finally {
    params.signal.removeEventListener("abort", onAbort);
    reader.releaseLock();
  }

  if (streamErrorEvent !== null) {
    return {
      outcome: "error",
      idempotencyKey: params.idempotencyKey,
      answer,
      citations: citationsEvent,
      done: null,
      error: streamErrorEvent,
    };
  }

  if (params.signal.aborted) {
    return {
      outcome: "cancelled",
      idempotencyKey: params.idempotencyKey,
      answer: "",
      citations: null,
      done: null,
      error: null,
    };
  }

  if (doneEvent === null) {
    const unexpectedEnd: StreamErrorEvent = {
      code: "STREAM_INTERRUPTED",
      message: "Stream connection ended unexpectedly before completion.",
      retry_after: null,
    };
    params.onErrorEvent?.(unexpectedEnd);
    return {
      outcome: "error",
      idempotencyKey: params.idempotencyKey,
      answer,
      citations: citationsEvent,
      done: null,
      error: unexpectedEnd,
    };
  }

  return {
    outcome: "completed",
    idempotencyKey: params.idempotencyKey,
    answer,
    citations: citationsEvent,
    done: doneEvent,
    error: null,
  };
}

function isAbortError(err: unknown): boolean {
  return (
    err instanceof DOMException && err.name === "AbortError"
  ) || (err instanceof Error && err.name === "AbortError");
}
