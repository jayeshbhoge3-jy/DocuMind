# DocuMind — AI & Backend Engineer Interview Preparation Guide

**Purpose:** High-signal technical walkthroughs, concrete system parameters verified from code, likely interviewer deep-dives, and honest gaps/limitations across all 16 DocuMind architecture pillars.

---

## 30-Second Elevator Pitch (Verified)

> "DocuMind is a multi-tenant RAG workspace platform built as a two-process Modular Monolith in FastAPI, LangGraph, PostgreSQL 16, ChromaDB, ONNX FastEmbed, and React 19 + TypeScript. Beyond basic RAG, I engineered transactional PostgreSQL ingestion queues (`FOR UPDATE SKIP LOCKED` + advisory locks preventing zombie vectors on concurrent deletion), parallel Hybrid Retrieval (Chroma cosine + version-synchronized in-memory Okapi BM25 + RRF `k=60` + bounded local ONNX cross-encoder reranking), conservative query rewriting, `fetch`/`ReadableStream` SSE streaming with post-stream strict `[n]` citation validation, and Redis-free leased HTTP idempotency paired with a database-trigger-enforced four-state token quota ledger."

---

## Quick Reference Numbers (Direct from Code)

| Parameter | Value / Implementation | Source |
|---|---|---|
| Chunking | `chunk_size=512`, `chunk_overlap=64`, `cl100k_base`, deterministic `uuid5` | [chunker.py](file:///d:/Mine%20Projects/docuMind/src/documind/ingestion/chunker.py) |
| Upload Guardrails | `25 MB/file`, `50 MB/request`, `10` files, `2 MB` RAM spool, `defusedxml` XXE + `100 MB` / `100:1` zip-bomb check, `max_pdf_pages=500`, `<50` avg chars/page `NO_TEXT_LAYER` | [validators.py](file:///d:/Mine%20Projects/docuMind/src/documind/ingestion/validators.py), [extractors.py](file:///d:/Mine%20Projects/docuMind/src/documind/ingestion/extractors.py) |
| Retrieval Funnel | `dense_k=30` + `bm25_k=30` -> RRF (`k=60`, `fused_k=40`) -> PG active filter -> `rerank_in=30` -> ONNX `Xenova/ms-marco-MiniLM-L-6-v2` -> `context_k=8` (`16,000` chars) | [settings.py](file:///d:/Mine%20Projects/docuMind/src/documind/core/settings.py), [retrieval_service.py](file:///d:/Mine%20Projects/docuMind/src/documind/services/retrieval_service.py) |
| BM25 Params | Okapi `k1=1.5`, `b=0.75`, LRU `max_workspaces=128`, composite + split token preservation | [lexical.py](file:///d:/Mine%20Projects/docuMind/src/documind/retrieval/lexical.py) |
| Reranker Bounds | `threads=2`, `max_concurrency=2`, `max_queued=2` (`max_pending=4`), `timeout_seconds=3.0` -> degrades to RRF | [reranker.py](file:///d:/Mine%20Projects/docuMind/src/documind/retrieval/reranker.py) |
| Prompt & History Caps | `max_history_turns=6` (`12` msgs / `4096 B`), `question <=2000` chars (`4096 B`), `context <=16384 B`, `PROMPT_VERSION="rag-v1"` | [prompts.py](file:///d:/Mine%20Projects/docuMind/src/documind/rag/prompts.py) |
| Query Rewrite | Heuristic (`<=5` words / elliptical / coreference), `3.0s` timeout, `128` max tokens, sub-key `rw:<sha256>` | [rewrite.py](file:///d:/Mine%20Projects/docuMind/src/documind/rag/rewrite.py) |
| Streaming & Leases | `stream_timeout=45s`, `idle_timeout=15s`, `keepalive=15s`, `heartbeat=10s`, rolling `30s`, `120s` hard cap, `15s` completion safety budget | [settings.py](file:///d:/Mine%20Projects/docuMind/src/documind/core/settings.py), [chat_service.py](file:///d:/Mine%20Projects/docuMind/src/documind/services/chat_service.py) |
| Rate Limit & Quota | `20 req/min` UTC minute bucket; `100,000` daily tokens; trigger-enforced 4-state FSM; retry SQLSTATEs `40P01`/`40001` only | [quota_repository.py](file:///d:/Mine%20Projects/docuMind/src/documind/storage/quota_repository.py), [0005](file:///d:/Mine%20Projects/docuMind/migrations/versions/0005_chat_rate_limits_and_quotas.py) |

---

## Core Technical Q&A Across All 16 Topics

### 1. Modular Monolith & Domain Ports
**Q: Why separate API and worker into two processes in one repo instead of FastAPI `BackgroundTasks` or microservices?**  
**A:** `BackgroundTasks` runs in the API event loop and drops jobs on deploy/crash; microservices + Celery/Redis add operational complexity and Postgres-queue dual-write race bugs. Two OS processes sharing [src/documind](file:///d:/Mine%20Projects/docuMind/src/documind) and one Docker image isolate CPU/memory spikes (PDF parsing, batch embeddings) from low-TTFT chat while keeping PostgreSQL transactional (`ADR-001`).

### 2. FastAPI Backend & Request Correlation
**Q: How do you guarantee `X-Request-ID` appears in async logs inside Deep Retrieval and Chat steps without threading it through every function?**  
**A:** `add_request_id` middleware in [app.py:151](file:///d:/Mine%20Projects/docuMind/src/documind/api/app.py#L151) binds `request_id` using `structlog.contextvars.bind_contextvars(request_id=...)` (Python `contextvars` travel automatically across `await` and `asyncio.create_task`!) and calls `clear_contextvars()` in `finally:` so pooled workers never leak request IDs.

### 3. PostgreSQL & Schema Integrity
**Q: How do you prevent cross-tenant chunk bugs or race conditions at the database level?**  
**A:** `documents` has `UniqueConstraint("id", "workspace_id")` and `chunks` uses a composite `ForeignKeyConstraint(["document_id", "workspace_id"], ["documents.id", "documents.workspace_id"])` ([models.py:115,154](file:///d:/Mine%20Projects/docuMind/src/documind/storage/models.py#L115)). Even a bug in application SQL cannot attach a chunk to the wrong workspace. Additionally, `uq_jobs_active_doc_kind` is a **partial unique index** (`WHERE state IN ('queued', 'running')`), blocking duplicate active jobs while preserving historical `succeeded`/`dead` rows.

### 4. Ingestion Security & Concurrent Deletion Race
**Q: What happens if a user deletes a document at the exact moment a background worker finished embedding it and is about to upsert to ChromaDB?**  
**A:** [pipeline.py:226-265](file:///d:/Mine%20Projects/docuMind/src/documind/ingestion/pipeline.py#L226) sequences `Tx A -> embed -> pg_advisory_lock(doc_id)`: inside the lock it asserts the document is still non-deleted and lease is valid, deletes stale vectors, re-asserts active status right before `upsert`, and then `Tx B` commits `status='indexed'` only if `deleted_at IS NULL` and worker lease still matches. A deleted doc or stale worker cannot resurrect vectors.

### 5. Embeddings & ChromaDB Isolation
**Q: Why store zero chunk text in ChromaDB metadata and encode the embedding model into the collection name?**  
**A:** Storing only scalar IDs/page/heading in Chroma (`sanitize_vector_metadata`) avoids duplicated storage, keeps raw/deleted text strictly in PostgreSQL, and prevents stale text answers. Naming collections `ws_<hex>_emb_<hash>` lets re-indexing populate a new embedding dimension/model in parallel without downtime until `workspaces.active_embedding_model` flips (`ADR-004`).

### 6. BM25 & Process Synchronization
**Q: Why keep Okapi BM25 in process memory, how does it handle exact error codes, and how does it stay consistent with the worker?**  
**A:** `tokenize_lexical` ([lexical.py:52](file:///d:/Mine%20Projects/docuMind/src/documind/retrieval/lexical.py#L52)) preserves composite identifiers (`NO_TEXT_LAYER`, `FR-17`) alongside split sub-parts, and builds postings without storing raw strings in RAM. Consistency requires zero Redis pub/sub: on each search, `BM25LexicalIndex` checks `workspaces.index_version` in PG; when worker `Tx B` bumps `index_version`, the API rebuilds under a single-flight per-workspace lock using a `REPEATABLE READ` snapshot. **Trade-off to know:** Multi-pod scaling duplicates this LRU cache per API container; at large scale, swap to PostgreSQL FTS / ParadeDB behind `LexicalIndex`.

### 7. Reciprocal Rank Fusion (RRF)
**Q: Why fuse dense + BM25 via RRF (`k=60`) instead of normalizing and averaging scores?**  
**A:** Cosine similarity `[0, 1]` and unbounded BM25 scores shift scales per query and break when one branch fails (`degraded_branches`). `reciprocal_rank_fusion` ([rrf.py:34](file:///d:/Mine%20Projects/docuMind/src/documind/retrieval/rrf.py#L34)) depends solely on deduplicated branch ranks `sum(1 / (60 + r))`, is calibration-free, rewards dual-branch agreement, and breaks ties deterministically by best branch rank then UUID.

### 8. Cross-Encoder Reranking
**Q: How do you protect FastAPI's event loop when running CPU-heavy ONNX cross-encoder inference locally?**  
**A:** `FastEmbedReranker` ([reranker.py:60](file:///d:/Mine%20Projects/docuMind/src/documind/retrieval/reranker.py#L60)) runs `TextCrossEncoder` inside a bounded `ThreadPoolExecutor` (`max_workers=2`), enforces a backpressure queue limit (`max_pending = 2 + 2 = 4`, raising `RerankerOverloadedError` immediately on overflow), caps caller waits at `3.0s`, and drops gracefully back to RRF order in `RetrievalService` (`degraded_branches.append("reranker")`). Scores are compared on raw logits—`logistic_display_score` is strictly UI display-only (`ADR-006`).

### 9. LangGraph & Domain Isolation
**Q: Why use two LangGraph graphs (`build_rag_graph` vs. `build_rag_pre_gen_graph`)?**  
**A:** Streaming SSE directly from an async generator gives micro-control over token TTFT, `0.15s` disconnect polling, `: keep-alive` frames, semaphore release, and completion safety timeouts without buffering inside a LangGraph node. Pre-generation (`START -> [rewrite_query] -> retrieve -> END`) shares the exact same `RagState` and routing rules cleanly ([graph.py:132](file:///d:/Mine%20Projects/docuMind/src/documind/rag/graph.py#L132)).

### 10. RAG Grounding, Injection Defense & Citation Limits
**Q: How do you defend against prompt injection inside PDFs, and what is the limit of your citation validator?**  
**A:** `prompts.py` strips special delimiters (`<|...|>`, `[INST]`, `<<SYS>>`), XML-escapes untrusted chunks & filenames inside `<passage>` blocks using binary-searched UTF-8 boundary truncation (`truncate_escaped_utf8`), and instructs the model to treat `<evidence_context>` as untrusted data (`tools=[]`). Afterward, `validate_citations` checks **referential integrity** (stripping out-of-range `[99]` and malformed markers, enforcing `NO_EVIDENCE_TEXT` if uncited under strict mode)—and we explicitly state in code and interviews that semantic faithfulness requires an LLM/RAGAS judge (Phase 8), not regex checking ([citations.py:3-6](file:///d:/Mine%20Projects/docuMind/src/documind/rag/citations.py#L3)).

### 11. SSE Streaming & Pre-Flight Errors
**Q: How can an SSE endpoint still return standard HTTP `401`, `409`, `422`, and `429 + Retry-After`?**  
**A:** `stream_chat_in_workspace` ([chat.py:183](file:///d:/Mine%20Projects/docuMind/src/documind/api/chat.py#L183)) executes `prepare_chat_stream()` *before* returning `StreamingResponse`. All auth, CSRF, workspace lookup, payload validation, HTTP idempotency claims, conversation snapshot, rate limit, and initial quota reservation resolve while HTTP status headers are still writable. Once streaming starts, runtime errors emit `event: error`, and mid-stream fallback replacements emit `citations.final_answer`.

### 12. Query Rewriting
**Q: How do you prevent query rewriting from harming standalone technical queries or breaking quota invariants?**  
**A:** `needs_rewrite` ([rewrite.py:100](file:///d:/Mine%20Projects/docuMind/src/documind/rag/rewrite.py#L100)) applies a conservative check: only fires if history exists AND query is short (`<=5` words), elliptical (`what about...`), or anaphoric (`it`, `they`, `this`, `former`). It runs under `3.0s` timeout and falls back to the raw query on timeout/error/refusal. Spend is tracked under a separate deterministic `rw:<sha256>` reservation key because PG's `ck_token_reservations_no_release_after_dispatch` forbids charging `>0` tokens on the main reservation if retrieval subsequently exits via `no_evidence` (`released`).

### 13. Leased Idempotency & Quota Ledger
**Q: What stops two concurrent duplicate requests or a slow hung request from double-billing or corrupting `daily_token_usage`?**  
**A:** `http_idempotency_keys` uses `ON CONFLICT DO NOTHING` + `FOR UPDATE` claim states (`in_progress`, `completed`, `failed`, `abandoned`), a `10s` pre-dispatch heartbeat extending a `30s` lease up to `120s`, and a dispatch fence (`begin_dispatch`) requiring `remaining_lease >= timeout + 15s safety budget`. Step 7 commits user+assistant messages and flips the HTTP claim to `completed` atomically only if `lease_expires_at > now()`. Quota mutations always lock parent `daily_token_usage` before `token_reservations` (preventing ABBA deadlocks), and PG trigger `trg_token_reservations_enforce_transition` guarantees state immutability (`ADR-007`). **Crucial nuance for interviewers:** `daily_token_cap` is application admission control (concurrent streams can slightly overshoot on settlement); true hard spend caps still belong in the OpenAI billing dashboard.

### 14. React + TypeScript Frontend
**Q: Why use `XMLHttpRequest` for uploads and raw `fetch` + `ReadableStream` for chat instead of Axios / `EventSource`?**  
**A:** Native `fetch` lacks upload progress telemetry (`upload.onprogress`), so `uploadDocumentsWithProgress` uses `XHR` (`client.ts:190`). Conversely, `EventSource` only supports `GET` and cannot send `POST` JSON bodies, custom `Idempotency-Key` headers, or read `409`/`429 Retry-After` error envelopes—so `streamChat` (`sse.ts:129`) uses `fetch` + `AbortController` + a stateful `SseStreamParser` with streaming `TextDecoder` handling split multi-byte UTF-8 and `\r\n` frames. `SafeMarkdown` sets `skipHtml` and whitelists `http(s)` URLs against XSS.

### 15. Auth, CSRF & Tenant Isolation
**Q: Why use `httpOnly` cookies + Origin checks instead of `Authorization: Bearer` in `localStorage`, and why return `404` on forbidden resources?**  
**A:** `localStorage` tokens are trivially exfiltrated by any XSS script. `httpOnly` + `SameSite=Lax` cookies resist JS theft, and `verify_csrf_origin` blocks cross-site form/fetch mutations (`deps.py:29`). Returning `404 NOT_FOUND` instead of `403` for unauthorized workspace/document/conversation UUIDs prevents tenant enumeration attacks.

### 16. Docker, Workers & CI/CD
**Q: Walk through production gaps you discovered in your own Docker and CI setup.**  
**A:** Being candid demonstrates senior engineering judgment:
1. `/health/ready` currently hits MinIO's `/minio/health/live` instead of `S3 HeadBucket`, breaking non-MinIO S3 clouds.
2. `.github/workflows/ci.yml` runs `integration-tests` with Postgres only (no ChromaDB or MinIO containers), causing `test_chroma_vector_store.py` to fail in GitHub Actions and falling back to fakes elsewhere.
3. Live OpenAI API calls (`ChatOpenAI` + `OpenAIEmbeddings`) haven't been smoke-tested end-to-end against real OpenAI endpoints yet (tested via `FakeLLM` + mocked adapters).
4. `reconcile_workspace` and `cleanup_expired_terminal_rows` are tested in isolation but not yet scheduled in the worker loop.

---

## Topics Requiring Deeper Study & Live Verification Before Senior Interviews

1. **Live OpenAI Streaming Telemetry Check:** Run one budgeted test against real `gpt-4o-mini` and `text-embedding-3-small` to inspect actual TTFT, `usage_metadata` timing, and rewrite accuracy on real multi-turn prompts.
2. **Chroma HNSW & Multi-Worker Memory Profiling:** Know ChromaDB HNSW `ef_construction`/`M` memory trade-offs vs. `pgvector` (IVFFlat / HNSW) and PostgreSQL FTS (`tsvector` + GIN / BM25 extensions) for horizontal scale.
3. **RAG Faithfulness vs. Referential Grounding (Phase 8 concepts):** Study RAGAS metrics (Context Precision, Context Recall, Faithfulness, Answer Relevancy) and OpenTelemetry / Langfuse trace hierarchies so you can articulate cleanly what Phase 7 proves vs. what Phase 8 measures.
4. **Reverse Proxy SSE & TLS Terminating Cookies:** Know Nginx `proxy_buffering off`, `X-Accel-Buffering: no`, `proxy_read_timeout`, and `SameSite=Lax` vs. `None` mechanics under HTTPS reverse proxies.
