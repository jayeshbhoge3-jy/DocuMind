# DocuMind — Production Readiness Audit

**Audit Date:** 2026-12-05  
**Scope:** Security, multi-tenancy, persistence, AI provider wiring, worker reliability, rate limiting, observability, container/CI hygiene, and horizontal scalability of the Phase 7 codebase.

---

## Executive Summary

DocuMind exhibits unusually strong **data integrity and failure-recovery engineering** for an application at Phase 7: fail-fast `production` settings guards, composite foreign keys for tenant isolation, PostgreSQL trigger-enforced quota FSMs, advisory locks against zombie vectors, leased HTTP idempotency (`120s` cap + completion safety window), and zero raw HTML/secrets in UI or logs.

However, DocuMind is **NOT production-deployable as-is** due to **3 CRITICAL** and **5 HIGH** operational blockers — primarily the absence of a live OpenAI integration smoke test, dev-only `docker-compose.yml` credentials/topology, a missing production frontend/reverse-proxy layer, a hardcoded MinIO health URL in `/health/ready`, un-rate-limited authentication endpoints, and a broken CI integration job lacking ChromaDB.

---

## Part 1 — Verified Capabilities vs. Untested Assumptions

| Area | Verified Capabilities (Observed in Code & Executed Tests) | Untested Assumptions / Unverified in Production |
|---|---|---|
| **Auth & Cookies** | Argon2id hashing + dummy login hash (`security.py:21-41`), HS256 JWT in `httpOnly`, `samesite="lax"` cookie, `COOKIE_SECURE` auto-enabled in `production` ([settings.py:647](file:///d:/Mine%20Projects/docuMind/src/documind/core/settings.py#L647)), verified in `test_auth_workspaces.py` | Cookie behavior under HTTPS behind a real TLS-terminating reverse proxy (`X-Forwarded-Proto`, custom `COOKIE_DOMAIN`) |
| **CSRF & Origins** | Origin/Referer validation against `ALLOWED_ORIGINS` (`verify_csrf_origin` in `deps.py:29-68`) enforced on every mutation route; tested in `test_auth_workspaces.py` | Cross-origin browser preflight (`OPTIONS`) if SPA and API ever live on separate origins (no `CORSMiddleware` exists) |
| **Tenant Isolation** | `MembershipModel` checks (`404 NOT_FOUND`), `uq_documents_id_workspace` + composite FK `fk_chunks_document_workspace` (`models.py:115,154`), workspace-prefixed Chroma collections `ws_<hex>_emb_<hash>`; tested across unit + integration suites | Performance and HNSW index behavior in ChromaDB with hundreds/thousands of concurrent workspace collections |
| **Migrations & PG** | 5 reversible migrations (`0001`–`0005`), tested forward + backward (`0003`, `0004`, `0005`), live `documind` DB at `0005` with pre-0005 `pg_dump` backup (`backups/`) | Automated zero-downtime migration rollout during rolling container deploys; automated WAL/daily backups + tested restore drill |
| **Object Storage** | Split `OBJECT_STORE_ENDPOINT` / `OBJECT_STORE_PUBLIC_ENDPOINT` presigned download URLs (`object_store.py:74-82`) verified live against MinIO in `test_ingestion_e2e.py` & Chrome E2E | Managed AWS S3 / R2 / GCS compatibility (`s3={"addressing_style": "path"}` + `/minio/health/live` assumption in `health.py`) |
| **LLM & Embeddings** | Unit tests cover `OpenAILLM` & `OpenAIEmbedder` with mocked clients (`test_llm.py`, `test_embedder.py`); production settings guard blocks `fake` providers & non-allowlisted models | **Real live OpenAI API calls** (`ChatOpenAI` `stream_options={"include_usage": True}`, `OpenAIEmbeddings`, real latency/timeouts/billing vs `daily_token_cap`) |
| **Worker Queue** | PostgreSQL `FOR UPDATE SKIP LOCKED`, 60s lease heartbeat, expired reaper, backoff/dead-letter, concurrent delete advisory lock verified against real PG + Chroma + MinIO | Multi-worker container throughput under high concurrent uploads; worker behavior with real network partitions |
| **Rate Limit & Quota** | Atomic UTC-minute PG upsert, 4-state `token_reservations` FSM + PL/pgSQL trigger, `120s` leased idempotency, startup reconciliation verified in 21 concurrency integration tests | Long-term table growth/vacuum impact on `chat_rate_limits`, `token_reservations`, and `http_idempotency_keys` (`cleanup_expired_terminal_rows` unscheduled) |
| **Observability** | `structlog` JSON in prod, `X-Request-ID` propagated via `contextvars`, stage timings emitted on `chat_stream_completed`, verified log privacy (`0` raw text/secrets) | Log aggregation shipping, alerts/SLOs, Prometheus/OTel metrics, Langfuse traces (Phase 8) |
| **Frontend & SSE** | Vite proxy `/api/v1`, `ReadableStream` chunked SSE parser, `AbortController` cancel, `SafeMarkdown`, mobile responsive layout verified in headless Chrome (`CONSOLE_ERRORS []`) | Nginx/Caddy production static serving + SSE `X-Accel-Buffering: no` behavior under real reverse proxies/CDNs |

---

## Part 2 — Findings Register (Classified by Severity)

### CRITICAL

#### C1. Live Production AI Providers (`OpenAILLM` & `OpenAIEmbeddings`) Never Tested End-to-End Against Real APIs
- **Evidence:** `.env.example`, `docker-compose.yml`, and all 129 unit + 57 integration + Chrome E2E tests execute with `LLM_PROVIDER=fake` and `EMBEDDING_PROVIDER=fake`. `test_llm.py` and `test_embedder.py` inject mock backends.
- **Risk:** Subtle provider quirks—such as whether `langchain-openai` emits terminal `usage_metadata` consistently across `ChatOpenAI.astream(..., stream_options={"include_usage": True})` versions, actual TTFT/stream latencies vs `llm_rewrite_timeout_seconds=3.0` / `llm_stream_timeout_seconds=45.0`, and real token count drift between `tiktoken` estimates and OpenAI usage—remain unverified in live traffic.
- **Remediation:** Run a gated, budget-capped manual OpenAI staging smoke test (upload real PDF/DOCX -> `OpenAIEmbeddings` -> `/chat/stream` w/ rewrite + citations) prior to production launch, and enforce vendor-side OpenAI hard monthly/daily project spend caps (since `daily_token_cap` is application admission control, not a billing firewall).

#### C2. `docker-compose.yml` Contains Hardcoded Dev Credentials, Root Container Execution, and Dev Reload Flags
- **Evidence:** [docker-compose.yml](file:///d:/Mine%20Projects/docuMind/docker-compose.yml):
  - `minio` runs as `user: "0:0"` (root, line 39) with `minioadmin:minioadmin`.
  - `postgres` exposes `5433:5432` with `documind:documind`.
  - `api` and `worker` hardcode `DATABASE_URL`, `OBJECT_STORE_ACCESS_KEY=minioadmin`, fallback `JWT_SECRET` (lines 63–87, 108–132), and `api` runs `uvicorn ... --reload` with host bind-mount `./src:/app/src:ro` (lines 56, 89).
  - Neither `api`, `worker`, nor `minio` defines Compose `healthcheck` directives.
- **Risk:** Accidental reuse in staging/VPS exposes default credentials, runs MinIO as root, enables auto-reloader overhead/race risk, and omits restart/readiness gating.
- **Remediation:** Keep `docker-compose.yml` strictly scoped to local dev (document clearly), and create an immutable `docker-compose.prod.yml` (or platform IaC such as Render/ECS/Fly) without `--reload`, without bind mounts, using injected secrets/managed services and non-root containers.

#### C3. No Automated Backup Schedule, Restore Drill, or Deployment Migration Gate
- **Evidence:** `backups/documind_pre_0005_20261205_104808.dump` shows manual backup creation prior to `0005`; `Dockerfile` CMD starts Uvicorn directly with no pre-start `alembic current` parity check or deploy pre-step.
- **Risk:** Schema/code mismatch on deploy causes runtime 500 SQL errors; hardware/volume failure without tested `pg_restore` + Chroma reindex drill risks data loss (note: ChromaDB + BM25 are rebuildable from PostgreSQL + Object Storage, *only* if PostgreSQL + Object Storage backups are intact!).
- **Remediation:** Implement managed PostgreSQL automated backups + S3 versioning/replication, add a startup schema revision assertion or CI/CD pre-deploy `alembic upgrade head`, and rehearse a restore + `reconcile_workspace` drill (Phase 10).

---

### HIGH

#### H1. Readiness Probe & S3 Client Assume MinIO Exclusively (`health.py`, `object_store.py`)
- **Evidence:**
  - [health.py:115-126](file:///d:/Mine%20Projects/docuMind/src/documind/api/health.py#L115-L126) checks `GET {object_store_endpoint}/minio/health/live`.
  - [object_store.py:44](file:///d:/Mine%20Projects/docuMind/src/documind/storage/object_store.py#L44) hardcodes `s3={"addressing_style": "path"}`.
- **Risk:** Deploying against AWS S3, Cloudflare R2, or DigitalOcean Spaces causes `/api/v1/health/ready` to permanently return `503 unhealthy` (orchestrator marks API down!). Path-style addressing fails or requires legacy flags on newer AWS S3 buckets.
- **Remediation:** Replace `/minio/health/live` with `boto3` `head_bucket` on `settings.object_store_bucket`, and make S3 addressing style (`auto`/`virtual`/`path`) configurable in `Settings`.

#### H2. Missing Production Frontend Serving & Reverse Proxy / CORS Strategy
- **Evidence:** `frontend/` runs via Vite dev proxy (`vite.config.ts`); `docker-compose.yml` has no frontend container or reverse proxy; [app.py](file:///d:/Mine%20Projects/docuMind/src/documind/api/app.py) registers **no** `CORSMiddleware`.
- **Risk:** In production, `frontend/dist` must be served over HTTPS on the same origin as `/api/v1` (recommended: Nginx/Caddy/ALB routing `/` -> static SPA and `/api/v1/*` -> FastAPI with `proxy_buffering off` / `proxy_read_timeout` >= `120s` for SSE). If deployed on separate subdomains, browser calls will fail without `CORSMiddleware` + `SameSite` cookie updates.
- **Remediation:** Add production Nginx/reverse-proxy config (disabling proxy buffering for `/chat/stream`) and verify `COOKIE_DOMAIN`, `COOKIE_SECURE=true`, and `ALLOWED_ORIGINS` together.

#### H3. Authentication Endpoints Lack Rate Limiting (`auth.py`)
- **Evidence:** [chat_rate_limits](file:///d:/Mine%20Projects/docuMind/src/documind/storage/quota_repository.py#L133) protects `/chat` and `/chat/stream`, whereas `POST /api/v1/auth/login` and `POST /api/v1/auth/register` ([auth.py:50-87](file:///d:/Mine%20Projects/docuMind/src/documind/api/auth.py#L50-L87)) perform CPU-expensive Argon2id hashing/verification (`auth_service.py`) without per-IP or per-email throttling.
- **Risk:** Credential stuffing and CPU exhaustion DoS via concurrent login/registration requests.
- **Remediation:** Enforce per-IP/per-account rate limiting at the edge/WAF/reverse proxy or via PostgreSQL sliding window before Argon2id verification.

#### H4. GitHub Actions CI Integration Job Missing ChromaDB & MinIO Service Containers
- **Evidence:** [.github/workflows/ci.yml:60-96](file:///d:/Mine%20Projects/docuMind/.github/workflows/ci.yml#L60-L96) provisions only `postgres:16-alpine` for `integration-tests`. However:
  - [test_chroma_vector_store.py:22-27](file:///d:/Mine%20Projects/docuMind/tests/integration/test_chroma_vector_store.py#L22-L27) connects unconditionally to `http://localhost:8000/api/v1/heartbeat` (no fallback -> **will fail in GitHub Actions**).
  - [tests/integration/conftest.py:136,186](file:///d:/Mine%20Projects/docuMind/tests/integration/conftest.py#L136) catches connection errors on `object_store`/`vector_store` and silently degrades to `FakeObjectStore`/`FakeVectorStore`.
- **Risk:** CI builds on GitHub `main` / PRs will fail on `test_chroma_vector_store.py` and silently lose live MinIO/Chroma coverage in the remaining integration tests.
- **Remediation:** Add `chromadb/chroma:0.5.23` and `minio` service containers (with healthchecks) to the `integration-tests` job in `.github/workflows/ci.yml`.

#### H5. Stateful In-Memory Per-Process Components Limit Horizontal & Multi-Worker API Scaling
- **Evidence:**
  - `BM25LexicalIndex` ([lexical.py](file:///d:/Mine%20Projects/docuMind/src/documind/retrieval/lexical.py)): per-process `OrderedDict` LRU (`max_workspaces=128`) rebuilt from PG snapshot when `index_version` changes.
  - `FastEmbedReranker` ([reranker.py](file:///d:/Mine%20Projects/docuMind/src/documind/retrieval/reranker.py)): loads ONNX model in-process per API worker (`threads=2`, `max_concurrency=2`).
  - `_llm_semaphore` (`ChatService`), `_upload_semaphores` (`DocumentService`), and `_active_tasks` all reside in per-process memory.
- **Risk:** Running `N` Uvicorn workers or containers multiplies ONNX + BM25 memory `N`x, increases cold-rebuild latency on cache misses across pods, and multiplies per-process `LLM_CONCURRENCY` (`4 * N` concurrent OpenAI calls).
- **Remediation:** Size RAM/CPU explicitly per API replica (1 Uvicorn worker per container with container-level horizontal scaling, tuning `LLM_CONCURRENCY` and `BM25_MAX_WORKSPACES` per pod), or migrate lexical search to PostgreSQL FTS / ParadeDB when workspace volume outgrows per-pod RAM.

---

### MEDIUM

#### M1. Periodic Maintenance Tasks Implemented & Tested, But Unscheduled
- **Evidence:** Search across `src/` and `workers/` shows zero callers for:
  - `reconcile_workspace` ([reconciler.py:22](file:///d:/Mine%20Projects/docuMind/src/documind/retrieval/reconciler.py#L22)) — drift repair between PostgreSQL chunks and ChromaDB collections runs only when invoked manually/in tests.
  - `cleanup_expired_terminal_rows` ([idempotency_repository.py:489](file:///d:/Mine%20Projects/docuMind/src/documind/storage/idempotency_repository.py#L489)) — CTE purge for retention-expired `http_idempotency_keys` is never triggered periodically; `chat_rate_limits` has no pruning function at all.
- **Remediation:** Wire periodic cleanup (`cleanup_expired_terminal_rows`, old `chat_rate_limits`) and periodic `reconcile_workspace` sweeps into the worker loop or scheduled admin cron.

#### M2. Stateless JWT Session Lacks Server-Side Revocation (`security.py`, `auth.py`)
- **Evidence:** `logout` ([auth.py:89-101](file:///d:/Mine%20Projects/docuMind/src/documind/api/auth.py#L89-L101)) deletes the browser cookie without invalidating the token server-side (`JWT_EXPIRE_MINUTES=60`). Only `user.status != 'active'` is checked in `get_current_user`.
- **Remediation:** Acceptable for short-lived 60-minute portfolio/MVP sessions, but production security requiring immediate token invalidation on logout or compromise needs a `jti` blocklist or server-side session table / token-version column on `users`.

#### M3. Sequential Worker Polling Loop & Absence of Dead-Letter Alerting (`workers/ingest.py`)
- **Evidence:** [ingest.py:69-111](file:///d:/Mine%20Projects/docuMind/workers/ingest.py#L69-L111) claims and processes one job at a time per worker process on a `1.5s` poll interval (`_backoff`, `max_attempts=3` -> `state='dead'`).
- **Risk:** One huge PDF (up to 500 pages) blocks that worker process until finished; `dead` jobs have no automated alert/metric.
- **Remediation:** Run multiple worker replicas for concurrency (safe via `FOR UPDATE SKIP LOCKED`), emit metrics/alerts when `ingestion_jobs.state = 'dead'` increments, and monitor queue lag.

#### M4. CI & Container Supply-Chain Gaps (`ci.yml`, `Dockerfile`)
- **Evidence:** [Dockerfile](file:///d:/Mine%20Projects/docuMind/Dockerfile) cleanly uses `pip install --require-hashes -r requirements.lock` and non-root `appuser`, but omits `HEALTHCHECK`, doesn't bake/pre-seed FastEmbed ONNX model weights (cold-start downloads from Hugging Face unless `rerankercache` volume is populated or `RERANKER_LOCAL_FILES_ONLY=true`), and `.github/workflows/ci.yml` `security` job lacks container image scanning (`trivy`/`grype`) and relies on `GITLEAKS_LICENSE` for `gitleaks-action@v2`.
- **Remediation:** Pre-bake or warm-mount the FastEmbed model cache for offline/deterministic container startup, add container vulnerability scanning in CI, and pin `pip-audit` against `requirements.lock`.

#### M5. Hardcoded SQLAlchemy Pool Size & Unbound Conversations List (`database.py`, `chat.py`)
- **Evidence:** [database.py:47-53](file:///d:/Mine%20Projects/docuMind/src/documind/storage/database.py#L47-L53) hardcodes `pool_size=5, max_overflow=10` (up to 15 PG connections per API/worker process); `GET /workspaces/{workspace_id}/conversations` ([chat.py:294-322](file:///d:/Mine%20Projects/docuMind/src/documind/api/chat.py#L294-L322)) returns all conversations for a user+workspace without `limit`/`offset` pagination.
- **Remediation:** Make `pool_size` / `max_overflow` configurable via `Settings` relative to `postgres max_connections`, and add pagination to `list_conversations`.

---

### LOW

#### L1. Schema-to-Feature Drift (`models.py`)
- `DocumentModel.kind` allows `'url'` and `FeedbackModel` (`0002`) exists in PostgreSQL, yet neither URL ingestion nor `POST /feedback` routes/UI exist yet (deferred to Phases 8–9).

#### L2. Minor UX Hardening Gaps (`frontend/`)
- Deleting a document in [DocumentsPanel.tsx](file:///d:/Mine%20Projects/docuMind/frontend/src/components/DocumentsPanel.tsx) triggers immediate soft-delete without a confirmation dialog; no workspace-level `Reindex` button exists in the UI even though `POST /workspaces/{id}/reindex` is implemented on the backend ([documents.py:220-240](file:///d:/Mine%20Projects/docuMind/src/documind/api/documents.py#L220-L240)).

#### L3. Benchmark Telemetry Reality
- Existing benchmark runners ([benchmark_ingestion.py](file:///d:/Mine%20Projects/docuMind/tests/benchmarks/benchmark_ingestion.py), [benchmark_retrieval.py](file:///d:/Mine%20Projects/docuMind/tests/benchmarks/benchmark_retrieval.py), [benchmark_reranking.py](file:///d:/Mine%20Projects/docuMind/tests/benchmarks/benchmark_reranking.py)) benchmark `505` synthetic docs using `FakeEmbedder`, and `benchmark_reranking.py` evaluates relevance on a curated `60`-query synthetic corpus with real ONNX cross-encoder — real production corpus latency and OpenAI end-to-end p95 remain untested under multi-user load.
