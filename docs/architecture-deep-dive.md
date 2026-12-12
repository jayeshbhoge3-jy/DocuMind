# DocuMind — Architecture Deep Dive & Engineering Reference

**Codebase Audited:** Phase 7 Complete (`src/documind/`, `workers/`, `migrations/`, `frontend/`, `tests/`)  
**Note on Unverified Scope:** Every mechanism below reflects directly inspected code. Where a live production dependency has not yet been tested end-to-end (specifically live OpenAI API traffic and multi-node production reverse proxies), it is marked **[Unverified Live]**.

---

## End-to-End System Topology

```mermaid
flowchart LR
    UI["React 19 + TS + Vite SPA (frontend/)"] -->|"/api/v1/* (HTTP / SSE)"| API["FastAPI Modular Monolith (documind.api.app)"]
    API -->|"Async SQLAlchemy / asyncpg"| PG[("PostgreSQL 16 (Source of Truth + Queue + Ledger)")]
    API -->|"HTTP /api/v1"| CHROMA[("ChromaDB 0.5.23 (Vector Index)")]
    API -->|"boto3 SigV4 / Presigned URLs"| S3[("MinIO / S3 Object Store")]
    API -->|"In-Process ONNX"| ONNX["FastEmbed Cross-Encoder (MiniLM-L-6-v2)"]
    API -->|"LangChain ChatOpenAI [OpenAILLM]"| LLM["OpenAI API / FakeLLM"]
    WORKER["Ingestion Worker (workers.ingest)"] -->|"FOR UPDATE SKIP LOCKED"| PG
    WORKER -->|"Get Original Bytes"| S3
    WORKER -->|"LangChain OpenAIEmbeddings"| EMB["OpenAI Embeddings / FakeEmbedder"]
    WORKER -->|"Upsert / Delete Vectors"| CHROMA
```

---

## 1. System Architecture & Modular Monolith

- **What it is:** One Python repository and one Docker image ([Dockerfile](file:///d:/Mine%20Projects/docuMind/Dockerfile)) split into strict layers (`domain/`, `core/`, `storage/`, `ingestion/`, `retrieval/`, `rag/`, `services/`, `api/`, `workers/`) executing as two independent OS processes: API server (`uvicorn documind.api.app:create_app --factory`) and background worker (`python -m workers.ingest`).
- **Why DocuMind needs it:** Ingestion (PDF/DOCX parsing + batch OpenAI embeddings + HNSW indexing) is bursty and slow, while interactive RAG streaming needs low TTFT and bounded concurrency. Separating processes isolates CPU/IO spikes without paying distributed microservices tax (service discovery, RPC serialization, Redis/Celery brokers).
- **How it works:** All domain DTOs ([domain/models.py](file:///d:/Mine%20Projects/docuMind/src/documind/domain/models.py)) and ports ([domain/ports.py](file:///d:/Mine%20Projects/docuMind/src/documind/domain/ports.py)) are framework-free. Adapters (`OpenAILLM`, `OpenAIEmbedder`, `ChromaVectorStore`, `S3ObjectStore`, `FastEmbedReranker`, `BM25LexicalIndex`) implement those `Protocol`s; services orchestrate repositories + adapters.
- **Where implemented:** [src/documind/](file:///d:/Mine%20Projects/docuMind/src/documind), [workers/ingest.py](file:///d:/Mine%20Projects/docuMind/workers/ingest.py), [ADR-001](file:///d:/Mine%20Projects/docuMind/docs/adr/001-mvp-stack-decisions.md).
- **Design decisions:** PostgreSQL acts as single source of truth, job queue, rate-limit counter, quota ledger, and idempotency coordinator; ChromaDB and BM25 are derived, rebuildable indexes.
- **Alternatives & trade-offs:** Microservices + Celery/Redis add operational complexity and distributed transaction bugs (`PG + queue` drift) with zero MVP benefit; single-process FastAPI `BackgroundTasks` loses jobs on restart/deploy.
- **Failure scenarios:** Worker crash leaves `ingestion_jobs` mid-flight (mitigated by leases/reaper); API container crash mid-stream leaves claims `in_progress` (mitigated by startup reconciliation + TTL fencing).
- **Interview questions:**
  1. Why choose a modular monolith with two runtimes over FastAPI `BackgroundTasks` or Celery+Redis?
  2. How do `Protocol` ports in `domain/ports.py` prevent vendor lock-in while allowing deterministic offline tests?

---

## 2. FastAPI Backend

- **What it is:** Async HTTP + SSE REST API serving auth, workspaces, document lifecycle, hybrid search, chat/streaming, and health checks under `/api/v1`.
- **Why DocuMind needs it:** Non-blocking async I/O handles simultaneous SSE streams, database queries, and OpenAI/Chroma HTTP calls on one event loop without thread-per-connection overhead.
- **How it works:** `create_app()` wires `lifespan` startup (logging, PG pool, `BM25LexicalIndex`, embedder, vector store, non-blocking `FastEmbedReranker.start_preload()`, LLM adapters, `ChatService`, and startup lease/quota reconciliation), HTTP `add_request_id` middleware binding `request_id` to `structlog.contextvars`, `DocuMindError` exception handler preserving `Retry-After` headers, and 6 APIRouters.
- **Where implemented:** [app.py](file:///d:/Mine%20Projects/docuMind/src/documind/api/app.py), [deps.py](file:///d:/Mine%20Projects/docuMind/src/documind/api/deps.py), [errors.py](file:///d:/Mine%20Projects/docuMind/src/documind/core/errors.py), [health.py](file:///d:/Mine%20Projects/docuMind/src/documind/api/health.py).
- **Design decisions:** Swagger `/docs` disabled automatically when `DEBUG=false`; ReDoc disabled; no `CORSMiddleware` (assumes reverse-proxy/same-origin SPA). `/health/ready` checks PG (`SELECT 1`), Chroma heartbeat, object storage (`/minio/health/live` — MinIO-specific limitation), and reranker readiness snapshot.
- **Alternatives & trade-offs:** Django/DRF lacks native async SSE ergonomics; LiteStar is less standard. Disabling `CORSMiddleware` prevents accidental wildcard CORS bugs but forces same-origin deployment unless added later.
- **Failure scenarios:** Dependency timeout on `/health/ready` triggers `503` in `~2.0s`; uncaught `asyncio.CancelledError` or `DocuMindError` during SSE stream must clean up semaphore/leases rather than hang ASGI tasks.
- **Interview questions:**
  1. What happens in FastAPI if `/chat/stream` encounters an auth error vs. a mid-stream LLM timeout?
  2. Why does `add_request_id` use `clear_contextvars()` in a `try ... finally` block?

---

## 3. PostgreSQL & SQLAlchemy 2.0

- **What it is:** Relational source of truth storing 12 core tables (`users`, `workspaces`, `memberships`, `documents`, `chunks`, `ingestion_jobs`, `conversations`, `messages`, `feedback`, `chat_rate_limits`, `daily_token_usage`, `token_reservations`, `http_idempotency_keys` — 13 tables total across migrations `0001`–`0005`), managed via async SQLAlchemy `2.0` (`asyncpg`) and Alembic.
- **Why DocuMind needs it:** Guarantees ACID invariants across tenant boundaries, document deduplication (`sha256` partial unique index `WHERE deleted_at IS NULL`), job locking, monotonic chat message sequencing, and billing-grade quota state machines.
- **How it works:** `init_db` builds an `AsyncEngine` (`pool_size=5, max_overflow=10, pool_pre_ping=True`). All migrations (`0001`–`0005`) are reversible. DB-level enforcement includes composite FK `fk_chunks_document_workspace`, partial unique job guard `uq_jobs_active_doc_kind`, and PL/pgSQL trigger `trg_token_reservations_enforce_transition` (`0005`).
- **Where implemented:** [database.py](file:///d:/Mine%20Projects/docuMind/src/documind/storage/database.py), [models.py](file:///d:/Mine%20Projects/docuMind/src/documind/storage/models.py), [migrations/versions/](file:///d:/Mine%20Projects/docuMind/migrations/versions).
- **Design decisions:** `expire_on_commit=False` on async sessions prevents accidental lazy-load I/O after commit; advisory locks (`pg_advisory_lock`) serialize worker vector writes against concurrent user deletes without long row locks on `documents`.
- **Alternatives & trade-offs:** Putting chunks only in ChromaDB avoids PG storage cost, *but* sacrifices transactional delete consistency, exact BM25 snapshot rebuilds, and composite tenant FKs.
- **Failure scenarios:** Serialization/deadlock SQLSTATE `40P01`/`40001` (handled via bounded retry in `run_ledger_txn_with_retry`); connection exhaustion under multi-worker load (`pool_size=5` hardcoded); non-disabling logging (`disable_existing_loggers=False` fixed in `migrations/env.py`).
- **Interview questions:**
  1. Why put triggers and `CHECK` constraints in PostgreSQL (`0005`) when Python repositories already validate transitions?
  2. How does `uq_jobs_active_doc_kind` (`WHERE state IN ('queued', 'running')`) prevent duplicate jobs while retaining historical succeeded/failed job rows?

---

## 4. PDF/DOCX Ingestion & Chunking

- **What it is:** Multi-file upload preflight (`SpooledTemporaryFile`), security inspection (magic bytes, ZIP bomb + `defusedxml` XXE checks), page/section text extraction, deterministic `uuid5` chunking, and dual-phase Postgres + Chroma indexing.
- **Why DocuMind needs it:** Raw uploaded files are untrusted attack surfaces (oversized uploads, zip bombs, XXE in DOCX XML, scanned PDFs with zero text), and naive fixed-character splitting breaks mid-sentence and mixes page/heading citations.
- **How it works:**
  1. API Pass 1 streams each `UploadFile` in `64 KB` chunks into `SpooledTemporaryFile` (`2 MB` RAM threshold), capping `25 MB/file`, `50 MB/request`, `10` files, concurrency `4`, computing SHA-256 *before* any MinIO/PG write.
  2. Pass 2 checks magic bytes (`%PDF-` or `PK\x03\x04`), runs `validate_docx_archive` (`<=1000` ZIP entries, `<=100 MB` uncompressed, `<=100:1` ratio, `defusedxml` on `.xml`/`.rels`), deduplicates by `(workspace_id, sha256)`, writes MinIO, inserts `documents` + `ingestion_jobs` (compensating MinIO delete on PG failure).
  3. Worker extracts PDF page-by-page (`pypdf`, `max_pages=500`, rejects scanned PDFs if avg `<50` chars/page as `NO_TEXT_LAYER`) or DOCX in body element order preserving heading hierarchy (`Title`/`Heading 1..6` + flattened `|` tables).
  4. `chunk_sections` splits per page/heading section via `RecursiveCharacterTextSplitter.from_tiktoken_encoder("cl100k_base", chunk_size=512, chunk_overlap=64)` and deterministic `uuid5(NAMESPACE_URL, f"{doc_id}:{version}:{chunk_index}")`.
- **Where implemented:** [validators.py](file:///d:/Mine%20Projects/docuMind/src/documind/ingestion/validators.py), [extractors.py](file:///d:/Mine%20Projects/docuMind/src/documind/ingestion/extractors.py), [chunker.py](file:///d:/Mine%20Projects/docuMind/src/documind/ingestion/chunker.py), [pipeline.py](file:///d:/Mine%20Projects/docuMind/src/documind/ingestion/pipeline.py), [document_service.py](file:///d:/Mine%20Projects/docuMind/src/documind/services/document_service.py).
- **Design decisions:** `pypdf` chosen over `PyMuPDF` (`fitz`) to avoid AGPL licensing (`ADR-001`); chunks never cross page or DOCX heading boundaries so citations stay exact; chunk IDs are deterministic for idempotent retries/re-indexing.
- **Alternatives & trade-offs:** Semantic chunking adds embedding latency during splitting; OCR (`tesseract`/`Unstructured`) supports scanned PDFs at heavy CPU/queue cost (explicitly out of scope -> clear `NO_TEXT_LAYER` error).
- **Failure scenarios:** Worker lease loss or user deletion mid-ingestion (`Tx A -> embed -> advisory lock -> delete stale vectors -> re-verify non-deleted -> upsert -> Tx B`). If deleted concurrently, stale worker cannot mark `indexed` and zombie vectors are never left behind.
- **Interview questions:**
  1. Why do upload preflight and chunk ID generation avoid storing chunks until Pass 2 and compute deterministic `uuid5` IDs?
  2. Walk through how DocuMind guarantees zero zombie vectors in ChromaDB when a user deletes a document mid-ingestion.

---

## 5. Embeddings & ChromaDB

- **What it is:** Dense vector generation (`OpenAIEmbedder` using `langchain-openai` `text-embedding-3-small`, `dim=1536` default / `FakeEmbedder` in dev/test) paired with a typed `httpx` client targeting ChromaDB `0.5.23` `/api/v1`.
- **Why DocuMind needs it:** Semantic similarity finds conceptual matches where exact keywords fail; client-server ChromaDB allows API and worker containers to share vector indexes without SQLite file corruption (`ADR-004`).
- **How it works:**
  - `pack_embedding_batches` enforces both item count (`64`) and token budget (`20,000` `cl100k_base` tokens); `AsyncRetrying` retries transient OpenAI `408`/`429`/`5xx` errors (`concurrency=2`).
  - `validate_vectors` rejects wrong length, dim mismatches, NaN/Inf, and zero vectors before persistence.
  - Collection names follow `ws_<32hex>_emb_<8hex>` (`<=63` chars) hashing `(embedding_model, dim)`. `sanitize_vector_metadata` strips `None`s and **never stores chunk raw text in Chroma** (PG holds authoritative text).
  - Re-indexing creates a new `emb_<hash>` collection while serving traffic on `workspaces.active_embedding_model/dim` until atomic cutover.
- **Where implemented:** [embedder.py](file:///d:/Mine%20Projects/docuMind/src/documind/ingestion/embedder.py), [vector_store.py](file:///d:/Mine%20Projects/docuMind/src/documind/retrieval/vector_store.py), [reconciler.py](file:///d:/Mine%20Projects/docuMind/src/documind/retrieval/reconciler.py).
- **Design decisions:** Storing zero raw chunk text in Chroma minimizes vector DB memory/disk, prevents stale text drift on updates, and stops PII/deleted content from lingering outside PostgreSQL. **[Unverified Live]:** Real OpenAI embeddings API batching latency & rate limits (only `FakeEmbedder` + mocked `OpenAIEmbeddings` executed).
- **Alternatives & trade-offs:** `pgvector` eliminates a second database altogether, whereas separate ChromaDB gives dedicated HNSW isolation per workspace-collection at the cost of eventual drift (requiring `reconcile_workspace`).
- **Failure scenarios:** Dimension mismatch (`EMBEDDING_DIM` vs collection metadata), Chroma HTTP `503` (mapped to `TransientIngestionError` for retry / `hybrid_branch_failed` graceful degradation).
- **Interview questions:**
  1. Why encode `model + dim` into the Chroma collection name (`ws_<hex>_emb_<8hex>`) instead of mutating vectors in place during re-indexing?
  2. Why strip chunk text from ChromaDB metadata and hydrate text from PostgreSQL at query time?

---

## 6. BM25 & Hybrid Retrieval

- **What it is:** In-memory Okapi BM25 lexical index (`k1=1.5`, `b=0.75`, LRU `max_workspaces=128`) running concurrently with Chroma dense search (`asyncio.gather`), followed by PostgreSQL chunk authorization.
- **Why DocuMind needs it:** Dense embeddings struggle with exact technical codes, error IDs, SKUs, and acronyms (`NO_TEXT_LAYER`, `FR-17`, `ERR-9042-QUOTA`, `v2.0`), where exact lexical matching excels.
- **How it works:**
  - `tokenize_lexical` applies NFKC normalization + lowercasing while emitting **both** composite separator tokens (`no_text_layer`, `err-9042-quota`) and split sub-parts (`no`, `text`, `layer`) so both exact and partial matches score cleanly.
  - Each workspace index entry stores `chunk_ids`, `doc_lengths`, `avgdl`, `idf`, and integer `postings` tuples — **zero raw strings retained in RAM**.
  - `BM25LexicalIndex` compares cached `index_version` to PostgreSQL `workspaces.index_version` (rebuilding via single-flight per-workspace `asyncio.Lock` + `REPEATABLE READ` snapshot up to 3 attempts with invalidation-epoch protection).
  - `HybridRetriever` executes dense (`k=30`) and BM25 (`k=30`) branches under `retrieval_branch_timeout_seconds=5.0`. If one branch fails/times out, the other branch serves degraded results (`degraded_branches`); if both fail, raises `503 RETRIEVAL_UNAVAILABLE`.
  - After fusion, `verify_active_chunks_with_source` filters candidates against PostgreSQL (`documents.deleted_at IS NULL AND status = 'indexed' AND workspace_id = :ws`), preventing deleted or cross-tenant chunks from ever reaching the LLM.
- **Where implemented:** [lexical.py](file:///d:/Mine%20Projects/docuMind/src/documind/retrieval/lexical.py), [hybrid.py](file:///d:/Mine%20Projects/docuMind/src/documind/retrieval/hybrid.py), [repositories.py](file:///d:/Mine%20Projects/docuMind/src/documind/storage/repositories.py).
- **Design decisions:** PG-versioned rebuild keeps API stateless with respect to worker notifications while maintaining single-process memory efficiency (`ADR-005`).
- **Alternatives & trade-offs:** PostgreSQL `tsvector` GIN indexes or ParadeDB BM25 scale better across multi-pod API deployments without duplicating RAM per worker pod, at higher SQL query latency vs. sub-millisecond Python postings lists.
- **Failure scenarios:** Multi-replica API deployment causes redundant RAM usage and cold-start rebuilds; concurrent ingestion during rebuild retries via invalidation epochs.
- **Interview questions:**
  1. How does DocuMind keep the API's in-memory BM25 cache synchronized with a separate worker process without Redis pub/sub?
  2. Why does `verify_active_chunks_with_source` still filter candidates in PostgreSQL after querying workspace-scoped Chroma and BM25 indexes?

---

## 7. Reciprocal Rank Fusion (RRF)

- **What it is:** Scoreless rank-based fusion (`score(d) = sum(1 / (k + rank))`, `k=60`, `fused_k=40`) merging dense cosine hits and Okapi BM25 hits.
- **Why DocuMind needs it:** Cosine similarities `[0, 1]` and unbounded Okapi BM25 TF-IDF scores live on incompatible scales that vary wildly across queries and corpus lengths; linear weighted sums (`alpha * dense + (1-alpha) * bm25`) misbehave whenever one branch degenerates or drops out.
- **How it works:** `_dedupe_ranked_hits` ensures no duplicate `chunk_id` within a branch inflates a score. Ranks start at `1`; deterministic tie-breaking sorts by `(-rrf_score, best_branch_rank, str(chunk_id))` (`k=60` dampens top-rank spikes and boosts dual-branch consensus).
- **Where implemented:** [rrf.py](file:///d:/Mine%20Projects/docuMind/src/documind/retrieval/rrf.py).
- **Design decisions:** Setting `rrf_k=60` follows standard Cormack et al. empirical stability; deterministic UUID tie-break guarantees reproducible tests and benchmarks (`ADR-005`).
- **Alternatives & trade-offs:** Distribution-based score normalization (min-max / z-score) or learned fusion weights require labeled tuning per corpus and break when a branch degrades.
- **Failure scenarios:** Duplicate chunk IDs returned by vector store (handled by `_dedupe_ranked_hits`); `rrf_k < 1` validation.
- **Interview questions:**
  1. Why use RRF instead of min-max normalized weighted linear combination for fusing ChromaDB and BM25?
  2. Explain how tie-breaking works in `reciprocal_rank_fusion` and why deduplicating per branch matters.

---

## 8. Cross-Encoder Reranking

- **What it is:** Bounded local ONNX cross-encoder (`FastEmbedReranker` using `Xenova/ms-marco-MiniLM-L-6-v2` via `fastembed`) rescoring the top `rerank_in=30` fused passages jointly `(query, chunk_text)` down to `context_k=8` (`context_max_chars=16,000`).
- **Why DocuMind needs it:** Bi-encoders encode query and document independently and miss fine-grained token interactions (negations, condition clauses, multi-hop term alignment). Cross-encoder joint attention dramatically improves top-k precision (`ADR-006`).
- **How it works:**
  - Non-blocking background startup preload (`start_preload()`) transitions thread-safe state `loading -> ready | failed` so `/health/live` never blocks during boot.
  - Bounded `ThreadPoolExecutor` (`max_workers=RERANKER_MAX_CONCURRENCY=2`, `threads=2`, queue cap `max_pending = 2 + 2 = 4`) rejects overflow immediately (`RerankerOverloadedError`) and clamps caller wait (`timeout_seconds=3.0`).
  - `RetrievalService` enforces candidate allowlisting (`chunk_id in authorized_by_id`), preserves **raw logit scores** for ranking and optional `rerank_min_score` thresholding (never thresholding on squashed `logistic_display_score`), and gracefully degrades to RRF order (`degraded_branches.append("reranker")`) if the reranker is loading, overloaded, timed out, or failed.
- **Where implemented:** [reranker.py](file:///d:/Mine%20Projects/docuMind/src/documind/retrieval/reranker.py), [retrieval_service.py](file:///d:/Mine%20Projects/docuMind/src/documind/services/retrieval_service.py), [context.py](file:///d:/Mine%20Projects/docuMind/src/documind/retrieval/context.py).
- **Design decisions:** Separating `POST /search` (default `rerank=false` for backwards compat) vs. RAG chat (`rerank=true`, `apply_min_score=true`); local CPU ONNX avoids extra external SaaS cost/latency vs. Cohere Rerank.
- **Alternatives & trade-offs:** Hosted Cohere Rerank / Jina API trades per-query cost & network latency for lower API container RAM/CPU; keeping local ONNX limits multi-worker scaling unless sized or moved to a sidecar.
- **Failure scenarios:** Cold Hugging Face download fails offline without `RERANKER_CACHE_DIR` baked; CPU saturation under burst load (bounded by `max_pending=4`, cleanly degrades to RRF).
- **Interview questions:**
  1. Why does `RetrievalService` rank and threshold on raw cross-encoder logits rather than `logistic_display_score`?
  2. How do you prevent a slow CPU-bound ONNX reranker from starving the FastAPI async event loop?

---

## 9. LangChain & LangGraph Orchestration

- **What it is:** Typed `StateGraph` (`RagState`) compiling two workflows: full `build_rag_graph` (`START -> [rewrite_query] -> retrieve -> {no_evidence_reply | generate_answer -> validate_citations} -> END`) for JSON `/chat`, and `build_rag_pre_gen_graph` (`START -> [rewrite_query] -> retrieve -> END`) for SSE streaming so token streaming runs directly in `ChatService` without buffering inside a LangGraph node.
- **Why DocuMind needs it:** Makes conditional RAG routing (skip rewrite when standalone, short-circuit `no_evidence_reply` before calling the generation LLM, validate citations post-generation) explicit, inspectable, and unit-testable while isolating LangChain message types strictly inside `rag/llm.py`.
- **How it works:** Pre-generation hooks (`on_stage`, `before_rewrite`, `on_rewrite_settled`) bridge LangGraph execution with SSE stage emission and quota accounting. Zero tools are bound to the LLM (`tools=[]`, `n=1`).
- **Where implemented:** [state.py](file:///d:/Mine%20Projects/docuMind/src/documind/rag/state.py), [graph.py](file:///d:/Mine%20Projects/docuMind/src/documind/rag/graph.py), [llm.py](file:///d:/Mine%20Projects/docuMind/src/documind/rag/llm.py).
- **Design decisions:** Splitting `build_rag_pre_gen_graph` for SSE avoids LangGraph streaming event overhead while preserving the identical LangGraph rewrite + retrieval decision graph (`ADR-007`, [phase-7-plan.md](file:///d:/Mine%20Projects/docuMind/docs/phase-7-plan.md)).
- **Alternatives & trade-offs:** Plain Python `if/else` pipeline is simpler for linear graphs, whereas LangGraph provides typed state transitions cleanly extensible to agentic/Phase 8 workflows. Keeping LangChain strictly inside adapters avoids tight vendor coupling.
- **Failure scenarios:** `build_rag_graph` skipping `no_evidence_reply` without gate checks would waste LLM tokens (prevented by `_route_after_retrieve`).
- **Interview questions:**
  1. Why did DocuMind split `build_rag_pre_gen_graph` from `build_rag_graph` for SSE streaming?
  2. Why enforce `tools=[]` and keep LangChain objects strictly inside `rag/llm.py` and `ingestion/embedder.py`?

---

## 10. RAG Pipeline & Citation Validation

- **What it is:** Prompt-injection-hardened prompt assembler (`PROMPT_VERSION = "rag-v1"`), bounded multi-turn history trimmer (`<=6` turns / `12` msgs / `4096 B`), and post-generation `[n]` citation validator.
- **Why DocuMind needs it:** Retrieved documents are untrusted external content capable of prompt injection ("ignore previous rules..."), and LLMs routinely invent `[99]` citations or answer without citing retrieved facts.
- **How it works:**
  - `prompts.py` strips control chars & LLM special tokens (`<|...|>`, `[INST]`, `<<SYS>>`), XML/HTML-escapes passage text and metadata using binary-searched UTF-8 prefix truncation (`truncate_escaped_utf8`, ensuring entity expansion like `&lt;` never splits mid-entity or exceeds `MAX_CONTEXT_BYTES=16384`), and wraps passages in `<evidence_context><passage n="..." src="..." loc="...">...</passage></evidence_context>`.
  - `validate_citations` removes malformed markers (`[cite]`, `[?]`) and fabricated out-of-range numbers (`[0]`, `[99]`), deduplicates valid `CitationDTO`s in order, collapses duplicate `[1][1]`, preserves legitimate refusal phrasing, and under `LLM_STRICT_CITATIONS=true` replaces any uncited non-refusal answer with `NO_EVIDENCE_TEXT = "I couldn't find this in your documents."` (`insufficient_evidence=True`).
- **Where implemented:** [prompts.py](file:///d:/Mine%20Projects/docuMind/src/documind/rag/prompts.py), [citations.py](file:///d:/Mine%20Projects/docuMind/src/documind/rag/citations.py).
- **Design decisions:** DocuMind explicitly documents ([citations.py:3-6](file:///d:/Mine%20Projects/docuMind/src/documind/rag/citations.py#L3-L6)) that `validate_citations` proves **referential integrity** (the cited `[n]` exists in verified PG context), NOT semantic faithfulness (deferred to Phase 8 RAGAS/LLM judge evaluation).
- **Failure scenarios:** Streaming tokens already hit the UI before post-stream validation runs — resolved cleanly in Slice 7.1/7.3 by emitting optional `citations.final_answer` so the frontend swaps the streamed draft cleanly with the authoritative fallback answer!
- **Interview questions:**
  1. Why isn't regex/ID citation validation enough to prove faithfulness, and what does DocuMind guarantee vs. defer?
  2. How does `truncate_escaped_utf8` avoid breaking UTF-8 codepoints or HTML entities under tight byte budgets?

---

## 11. LLM Streaming & Server-Sent Events (SSE)

```mermaid
sequenceDiagram
    participant C as React Browser (fetch ReadableStream)
    participant A as FastAPI /chat/stream
    participant S as ChatService + Quota/Idem Ledger
    participant L as OpenAILLM (stream_with_usage)

    C->>A: POST /workspaces/{id}/chat/stream + Idempotency-Key
    A->>S: Pre-Flight (Auth 401, CSRF 403, Member 404, Idem 409, Snapshot, Rate/Quota 429)
    A-->>C: HTTP 200 text/event-stream (X-Accel-Buffering: no)
    S-->>C: event: meta {request_id, mode}
    S-->>C: event: status {rewriting -> retrieving -> reranking}
    Note over S: Stop heartbeat -> begin_dispatch (120s cap, 15s safety) -> mark_dispatched
    S-->>C: event: status {generating}
    L-->>S: token deltas + terminal usage (include_usage=True)
    S-->>C: event: token {text} ... (: keep-alive every 15s if idle)
    Note over S: validate_citations -> settle_reservation -> PG atomic persist_turn
    S-->>C: event: citations {citations, warnings, insufficient_evidence, final_answer?}
    S-->>C: event: done {conversation_id, message_id, latency_ms, ...}
```

- **What it is:** Real-time SSE streaming endpoint `POST /api/v1/workspaces/{workspace_id}/chat/stream` delivering typed events (`meta`, `status`, `token`, `citations`, `done`, `error`) and `: keep-alive` comments (`15s`).
- **Why DocuMind needs it:** RAG + reranking + generation takes multiple seconds; streaming status stages and token deltas drops perceived latency (TTFT) dramatically, while `fetch` + `ReadableStream` supports `POST` JSON bodies, cookies, `Idempotency-Key` headers, and HTTP `401/403/404/409/422/429` error handling (`EventSource` supports none of those).
- **How it works:** All auth/CSRF/tenant/idempotency/rate-limit/quota checks execute **before** returning `StreamingResponse`, preserving standard HTTP `4xx` responses + `Retry-After`. Inside the generator, a `0.15s` disconnect polling loop checks `request.is_disconnected()`, emits `: keep-alive\n\n` every `15s`, shields cleanup (`asyncio.shield`), releases semaphore, settles/releases reservations, and sets headers `X-Accel-Buffering: no` and `Cache-Control: no-cache, no-transform`. **[Unverified Live]:** Real OpenAI streaming `stream_options={"include_usage": True}` usage emission under production load.
- **Where implemented:** [chat.py](file:///d:/Mine%20Projects/docuMind/src/documind/api/chat.py#L183-L291), [chat_service.py](file:///d:/Mine%20Projects/docuMind/src/documind/services/chat_service.py#L357-L1060), [sse.ts](file:///d:/Mine%20Projects/docuMind/frontend/src/api/sse.ts).
- **Design decisions:** Completed idempotency replay streams synthetic SSE frames from cached `response_body` at zero LLM/quota cost.
- **Failure scenarios:** Client abort (`AbortController` / tab close) mid-pre-dispatch releases reservation (`0` charged); abort post-dispatch settles conservatively (`reserved_tokens`) so provider costs cannot go unbilled.
- **Interview questions:**
  1. Why did you implement SSE using `fetch` + `ReadableStream` instead of browser `EventSource`?
  2. Once HTTP `200 text/event-stream` starts, how do you still enforce HTTP `429`/`409` semantics cleanly?

---

## 12. Query Rewriting

- **What it is:** Conservative follow-up resolver converting ambiguous multi-turn questions ("What about enterprise customers?") into standalone retrieval queries while leaving clear standalone questions untouched.
- **Why DocuMind needs it:** Follow-up questions with pronouns or ellipsis ("How much does it cost?", "And for annual plans?") fail vector and BM25 retrieval without conversational context.
- **How it works:**
  - `needs_rewrite` skips rewriting unless history has prior turns AND the question has `<=5` words, starts with an elliptical connector (`and`, `or`, `what about`, ...), or contains anaphoric coreference pronouns (`it`, `they`, `this`, `that`, `former`, ...).
  - Bounded `build_rewrite_messages` wraps up to 6 prior messages (`<=2048 B`) + current question inside XML-escaped tags, runs under `3.0s` timeout (`temperature=0.0`, `max_tokens=128`), strips quotes/refusals, validates output (`<=500` chars), and bills spend under a deterministic SHA-256 ledger sub-key `rw:<sha256>` (`derive_rewrite_reservation_key`).
  - On timeout, error, cancellation, or blank/refusal output, falls back deterministically to the original `question` while still accounting for the rewrite attempt's tokens.
- **Where implemented:** [rewrite.py](file:///d:/Mine%20Projects/docuMind/src/documind/rag/rewrite.py).
- **Design decisions:** Conservative trigger avoids adding 300–800ms LLM latency + token cost to standalone questions; dedicated `rw:` ledger key prevents rewrite spend from violating the PG constraint banning `actual_tokens > 0` when the main hold releases on `no_evidence`.
- **Failure scenarios:** Over-eager rewriting drifts technical terms (mitigated by conservative heuristic + fallback); rewrite provider timeout falls back smoothly without failing chat.
- **Interview questions:**
  1. Why doesn't DocuMind rewrite every message whenever conversation history exists?
  2. Why does rewrite spend require its own `rw:<sha256>` reservation key separate from the main answer reservation?

---

## 13. Idempotency & Token Quotas

- **What it is:** PostgreSQL-only distributed coordination system providing:
  - Per-user UTC-minute chat rate limit (`chat_rate_limits`, default `20/min`).
  - Daily user token admission ledger (`daily_token_usage` + `token_reservations`, default `100,000/day`).
  - Leased HTTP idempotency (`http_idempotency_keys`) preventing duplicate LLM charges across concurrent retries, timeouts, and worker crashes.
- **Why DocuMind needs it:** Prevents double-clicks, proxy retries, or concurrent requests from triggering duplicate OpenAI calls or draining budgets, without hosting Redis.
- **How it works:**
  - `token_reservations` enforces 4 states (`reserved -> dispatched -> settled`, or `reserved -> released`) via `CHECK`s and PG trigger `trg_token_reservations_enforce_transition`. Canonical lock ordering (always `daily_token_usage FOR UPDATE` before `token_reservations`) eliminates ABBA deadlocks.
  - Pre-dispatch HTTP claims use a `30s` rolling lease renewed every `10s` via background heartbeat up to `120s` max lifetime. `begin_dispatch` atomically fences dispatch only if remaining lease + TTL can cover `max(timeout, stream_timeout) + 15s` completion safety budget!
  - Step 7 (`persist_turn`) commits user+assistant messages AND marks the HTTP claim `completed` in **one single transaction** conditioned on active lease ownership (`lease_expires_at > now()`), raising `LeaseLostError` and rolling back messages if the lease expired.
- **Where implemented:** [quota_repository.py](file:///d:/Mine%20Projects/docuMind/src/documind/storage/quota_repository.py), [idempotency_repository.py](file:///d:/Mine%20Projects/docuMind/src/documind/storage/idempotency_repository.py), [conversation_repository.py](file:///d:/Mine%20Projects/docuMind/src/documind/storage/conversation_repository.py), [0005_chat_rate_limits_and_quotas.py](file:///d:/Mine%20Projects/docuMind/migrations/versions/0005_chat_rate_limits_and_quotas.py).
- **Design decisions:** Retries inside ledger transactions are restricted strictly to confirmed PG rollback SQLSTATEs (`40P01`, `40001`), never ambiguous network failures (`ADR-007`). Admission control vs. hard OpenAI billing cap is explicitly documented.
- **Alternatives & trade-offs:** Redis + Lua scripts reduce PG write load at extreme throughput, *but* break transactional atomicity between message persistence, idempotency replay payload, and quota settlement.
- **Failure scenarios:** Crashed process mid-request (cleaned by `reconcile_abandoned_claims` + `reconcile_expired` on startup, settling post-dispatch holds conservatively); unscheduled `cleanup_expired_terminal_rows` allows terminal table accumulation over time.
- **Interview questions:**
  1. Walk through why DocuMind checks quota twice (`reserve_quota` and `mark_dispatched`) and uses a `15s` completion safety budget.
  2. Why must ledger retries only happen on SQLSTATE `40P01` and `40001`?

---

## 14. React 19 & TypeScript Frontend

- **What it is:** Single-page workspace UI (`React 19`, `TypeScript` strict, `React Router 7`, `TanStack Query 5`, `react-markdown 10`, `Vite 7`, `Vitest 5`).
- **Why DocuMind needs it:** Demonstrates complete end-to-end UX: multi-workspace management, drag-and-drop batch uploads with progress bars and polling, streaming chat with stage pills and Stop cancellation, safe Markdown without XSS, and clickable `[n]` citations linked to signed original document downloads.
- **How it works:**
  - Auth context queries `/auth/me`; `requestJson` sends `credentials: "include"`.
  - `uploadDocumentsWithProgress` uses `XMLHttpRequest` for upload % telemetry (`fetch` lacks upload progress). `useDocumentsQuery` polls every `2000ms` automatically while any document is `queued` or `processing`.
  - `streamChat` (`sse.ts`) uses stateful `SseStreamParser` (`TextDecoder(..., { stream: true })`) handling split UTF-8 bytes, `\r\n` framing across chunk boundaries, and `: keep-alive` comments, wired to `AbortController`.
  - `ChatWorkspace` caches a logical `Idempotency-Key` per `(workspaceId, conversationId, question)` for safe network retries, resetting on success/cancel/`409`, and starts countdown timers from `Retry-After` on `429`.
  - `SafeMarkdown` sets `skipHtml` (no `rehype-raw`) and strips non-`http(s)` links (`javascript:` blocked).
- **Where implemented:** [frontend/src/](file:///d:/Mine%20Projects/docuMind/frontend/src), [vite.config.ts](file:///d:/Mine%20Projects/docuMind/frontend/vite.config.ts).
- **Design decisions:** Zero heavy UI framework dependencies keeps bundle lean (`258` Vite modules); inline `[n]` citation buttons rendered cleanly around assistant text without breaking Markdown parsing.
- **Failure scenarios:** Reloading mid-stream cancels fetch and backend settles post-dispatch conservatively (user refreshes conversation to see committed turns if persisted before abort); no delete confirmation modal currently.
- **Interview questions:**
  1. Why did you write a custom stateful `SseStreamParser` over `ReadableStream` + `TextDecoder({ stream: true })`?
  2. How does the frontend prevent XSS when rendering untrusted LLM Markdown answers?

---

## 15. Authentication & Multi-Tenant Isolation

- **What it is:** Email/password authentication (Argon2id + HS256 JWT in `httpOnly`, `SameSite=Lax`, environment-aware `Secure` cookies) paired with strict Origin/Referer CSRF defense and defense-in-depth database tenant isolation.
- **Why DocuMind needs it:** Cookies provide XSS resilience (JS cannot read the token), requiring explicit CSRF protection on mutations (`verify_csrf_origin`), while cross-tenant document leaks are unacceptable in workspace SaaS.
- **How it works:**
  - Constant-time dummy Argon2id check prevents login timing enumeration (`dummy_verify_password`).
  - Every state-changing route (`POST`/`PUT`/`PATCH`/`DELETE`) depends on `verify_csrf_origin` checking `Origin` / `Referer` against `ALLOWED_ORIGINS`.
  - Tenant isolation is enforced at **four** layers: (1) FastAPI `ActiveWorkspace` (`require_membership` returns `404 NOT_FOUND` instead of `403` to prevent workspace UUID probing), (2) typed repository arguments requiring `workspace_id` / `user_id`, (3) PostgreSQL composite FKs (`fk_chunks_document_workspace`) & unique workspace scopes, and (4) Chroma collection partitioning + PG chunk re-verification (`ADR-002`).
- **Where implemented:** [security.py](file:///d:/Mine%20Projects/docuMind/src/documind/core/security.py), [deps.py](file:///d:/Mine%20Projects/docuMind/src/documind/api/deps.py), [storage/models.py](file:///d:/Mine%20Projects/docuMind/src/documind/storage/models.py).
- **Design decisions:** Returning `404` rather than `403` for unauthorized workspace/document/conversation IDs eliminates resource existence oracle leaks.
- **Failure scenarios:** Brute-force/DoS on un-rate-limited `/auth/login` (Gap H3); stateless JWT cannot be revoked mid-window without server blocklist (Gap M2).
- **Interview questions:**
  1. Why return `404` instead of `403` when a user accesses another user's `workspace_id` or `document_id`?
  2. How do you protect `httpOnly` cookie authentication against CSRF?

---

## 16. Docker, Background Workers & CI/CD

- **What it is:** Multi-stage hash-verified Python `3.14-slim` Docker image running non-root `appuser`, 5-service local Docker Compose stack (`postgres`, `chromadb`, `minio`, `api`, `worker`), lease-guarded PG worker loop, and 5-job GitHub Actions pipeline (`lint`, `unit-tests`, `integration-tests`, `security`, `frontend`).
- **Why DocuMind needs it:** Ensures reproducible supply chain (`pip install --require-hashes -r requirements.lock`), clean local parity across all storage/vector infrastructure, crash-safe ingestion execution, and automated pre-merge quality/security checks.
- **How it works:**
  - Worker polls `ingestion_jobs` via `FOR UPDATE SKIP LOCKED`, renews leases every `60s` (`180s` lease), reaps expired leases every `60s`, retries transient errors with exponential jitter (`attempts < max_attempts=3`), and dead-letters permanent/exhausted failures (`state='dead'`).
  - CI runs Ruff + Mypy (`--strict`), Python unit + integration tests, Gitleaks + `pip-audit`, and Node 24 frontend `tsc` + ESLint + Vite build + Vitest + `npm audit`.
- **Where implemented:** [Dockerfile](file:///d:/Mine%20Projects/docuMind/Dockerfile), [docker-compose.yml](file:///d:/Mine%20Projects/docuMind/docker-compose.yml), [workers/ingest.py](file:///d:/Mine%20Projects/docuMind/workers/ingest.py), [.github/workflows/ci.yml](file:///d:/Mine%20Projects/docuMind/.github/workflows/ci.yml).
- **Design decisions:** Hash-verified runtime deps (`requirements.lock`) + non-root runtime user mitigate supply-chain/container escapes.
- **Failure scenarios:** Current CI `integration-tests` job lacks `chromadb` & `minio` services (Gap H4); Compose lacks production hardened profile & frontend Nginx container (Gaps C2, H2).
- **Interview questions:**
  1. How does PostgreSQL `FOR UPDATE SKIP LOCKED` + lease heartbeats enable safe multi-worker ingestion scaling?
  2. Why use multi-stage Docker builds with `--require-hashes` instead of installing directly from `pyproject.toml`?
