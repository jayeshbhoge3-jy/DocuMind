import { describe, expect, it, vi } from "vitest";
import { ApiError } from "../api/client";
import { SseStreamParser, streamChat } from "../api/sse";

function makeChunkedStream(chunks: Uint8Array[]): ReadableStream<Uint8Array> {
  return new ReadableStream({
    start(controller) {
      for (const c of chunks) {
        controller.enqueue(c);
      }
      controller.close();
    },
  });
}

describe("SseStreamParser", () => {
  it("handles CRLF and LF framing, keep-alive comments, and split incomplete frames", () => {
    const parser = new SseStreamParser();
    const enc = new TextEncoder();

    const p1 = parser.feed(enc.encode(": keep-alive\r\n\r\nevent: meta\r\ndata: {\"request_id\":\"r1\""));
    expect(p1).toEqual([]);

    const p2 = parser.feed(
      enc.encode(",\"mode\":\"stream\"}\r\n\r\n: keep-alive\n\nevent: status\ndata: {\"stage\":\"retrieving\"}\n\n"),
    );
    expect(p2).toEqual([
      { event: "meta", data: { request_id: "r1", mode: "stream" } },
      { event: "status", data: { stage: "retrieving" } },
    ]);
  });

  it("reassembles multi-byte UTF-8 sequences split cleanly across network chunks", () => {
    const parser = new SseStreamParser();
    const fullBytes = new TextEncoder().encode(
      "event: token\ndata: {\"text\":\"Café 🚀 résumé €\"}\n\n",
    );
    // Split directly inside the 4-byte emoji UTF-8 sequence
    const rocketIdx = fullBytes.indexOf(0xf0);
    expect(rocketIdx).toBeGreaterThan(0);

    const chunkA = fullBytes.slice(0, rocketIdx + 2);
    const chunkB = fullBytes.slice(rocketIdx + 2);

    expect(parser.feed(chunkA)).toEqual([]);
    const events = parser.feed(chunkB);
    expect(events).toEqual([{ event: "token", data: { text: "Café 🚀 résumé €" } }]);
  });
});

describe("streamChat", () => {
  it("streams incremental tokens, handles citations final_answer replacement, and preserves order", async () => {
    const enc = new TextEncoder();
    const stream = makeChunkedStream([
      enc.encode("event: meta\ndata: {\"request_id\":\"req-1\",\"mode\":\"stream\"}\n\n"),
      enc.encode("event: status\ndata: {\"stage\":\"rewriting\"}\n\n"),
      enc.encode("event: status\ndata: {\"stage\":\"retrieving\"}\n\n"),
      enc.encode("event: status\ndata: {\"stage\":\"generating\"}\n\n"),
      enc.encode("event: token\ndata: {\"text\":\"Draft \"}\n\n"),
      enc.encode("event: token\ndata: {\"text\":\"without citation\"}\n\n"),
      enc.encode(
        "event: citations\ndata: {\"citations\":[],\"warnings\":[\"answer_lacks_valid_citations\"],\"insufficient_evidence\":true,\"final_answer\":\"I could not find enough evidence.\"}\n\n",
      ),
      enc.encode(
        "event: done\ndata: {\"conversation_id\":\"c1\",\"message_id\":\"m1\",\"snapshot_max_seq\":0,\"prompt_version\":\"v1\",\"pipeline_version\":\"phase6-v1\",\"latency_ms\":15.2}\n\n",
      ),
    ]);

    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(stream, {
        status: 200,
        headers: { "Content-Type": "text/event-stream; charset=utf-8" },
      }),
    );

    const observedStages: string[] = [];
    const observedTokens: string[] = [];
    const controller = new AbortController();

    const result = await streamChat({
      workspaceId: "ws-1",
      question: "What is it?",
      idempotencyKey: "key-abc",
      signal: controller.signal,
      onStatus: (s) => observedStages.push(s),
      onToken: (t) => observedTokens.push(t),
    });

    expect(fetchMock).toHaveBeenCalledWith(
      "/api/v1/workspaces/ws-1/chat/stream",
      expect.objectContaining({
        method: "POST",
        credentials: "include",
        headers: expect.objectContaining({
          "Idempotency-Key": "key-abc",
        }),
      }),
    );
    expect(observedStages).toEqual(["rewriting", "retrieving", "generating"]);
    expect(observedTokens).toEqual(["Draft ", "without citation"]);
    expect(result.outcome).toBe("completed");
    expect(result.answer).toBe("I could not find enough evidence.");
    expect(result.citations?.insufficient_evidence).toBe(true);
    expect(result.done?.message_id).toBe("m1");
  });

  it("parses non-2xx JSON error envelopes and preserves numeric Retry-After header", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          error: {
            code: "RATE_LIMITED",
            message: "Rate limit exceeded.",
            request_id: "req-429",
          },
        }),
        {
          status: 429,
          headers: {
            "Content-Type": "application/json",
            "Retry-After": "42",
          },
        },
      ),
    );

    await expect(
      streamChat({
        workspaceId: "ws-1",
        question: "hello?",
        idempotencyKey: "key-429",
        signal: new AbortController().signal,
      }),
    ).rejects.toMatchObject({
      name: "ApiError",
      status: 429,
      code: "RATE_LIMITED",
      requestId: "req-429",
      retryAfter: 42,
    });
  });

  it("handles AbortController cancellation cleanly without marking completion", async () => {
    const controller = new AbortController();
    const enc = new TextEncoder();

    const pendingStream = new ReadableStream<Uint8Array>({
      start(ctrl) {
        ctrl.enqueue(enc.encode("event: token\ndata: {\"text\":\"Partial\"}\n\n"));
      },
      cancel() {
        // Stream cleanly cancelled by AbortController
      },
    });

    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(pendingStream, {
        status: 200,
        headers: { "Content-Type": "text/event-stream" },
      }),
    );

    const resultPromise = streamChat({
      workspaceId: "ws-1",
      question: "Abort me?",
      idempotencyKey: "key-abort",
      signal: controller.signal,
      onToken: () => {
        controller.abort();
      },
    });

    const result = await resultPromise;
    expect(result.outcome).toBe("cancelled");
    expect(result.done).toBeNull();
    expect(result.idempotencyKey).toBe("key-abort");
    expect(ApiError).toBeDefined();
  });
});
