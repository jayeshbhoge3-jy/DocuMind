# DocuMind

> **Your documents. One intelligent knowledge workspace.**

DocuMind is a full-stack Retrieval-Augmented Generation (RAG) Document Intelligence Platform built with Python, FastAPI, LangGraph, PostgreSQL, ChromaDB, MinIO, BM25, FastEmbed cross-encoder reranking, Groq/OpenAI-compatible LLM inference, and a React + TypeScript + Vite frontend.

## Key Features

- **Workspace-Isolated Knowledge Enclaves**: Multi-tenant isolation enforced via PostgreSQL membership checks, composite foreign keys (`(document_id, workspace_id)`), and workspace-scoped ChromaDB collections (`ws_<id>_emb_<hash>`).
- **Resilient Async Ingestion Pipeline**: Multipart `PDF` and `DOCX` uploads validated against magic bytes, Zip-bomb/XXE payloads, and size caps, stored in S3/MinIO and processed by a lease-backed PostgreSQL worker (`FOR UPDATE SKIP LOCKED`) with deterministic chunking.
- **Hybrid Retrieval & Cross-Encoder Reranking**: Combines ChromaDB dense vector search and in-memory workspace BM25 lexical search via Reciprocal Rank Fusion (RRF), verifies active chunks against PostgreSQL, and reranks candidates locally with FastEmbed (`Xenova/ms-marco-MiniLM-L-6-v2`).
- **Grounded LangGraph RAG & Streaming Citations**: Supports conservative follow-up query rewriting, token-quota reservation/settlement, Server-Sent Events (SSE) token streaming, strict citation verification, signed original-file downloads, conversation history pagination, and message feedback.
- **Hardened Authentication & Edge Controls**: Argon2id password hashing, `httpOnly` JWT session cookies, `ALLOWED_ORIGINS` CSRF protection, bounded sliding-window auth rate limiting, security response headers, and optional Langfuse observability.

## Architecture Overview

DocuMind is structured as a **Modular Monolith** with two Python processes backed by PostgreSQL, ChromaDB, and S3-compatible object storage (MinIO), paired with a React SPA frontend:

```mermaid
flowchart LR
    UI["React 19 + Vite SPA<br/>(localhost:5173)"] -->|/api/v1 REST + SSE| API["FastAPI Backend<br/>(documind.api.app :8080)"]
    API -->|Auth, Workspaces, Jobs, Chat History| PG[("PostgreSQL 16<br/>(:5433)")]
    API -->|Upload / Presigned Downloads| S3[("MinIO / S3<br/>(:9000)")]
    API -->|Dense + BM25 + RRF| RET["Hybrid Retrieval &<br/>FastEmbed Reranker"]
    RET --> CH[("ChromaDB 0.5.23<br/>(:8000)")]
    RET --> PG
    API -->|Query Rewrite & Answer Stream| LLM["Groq / OpenAI / Fake LLM"]
    WRK["Ingestion Worker<br/>(workers.ingest)"] -->|FOR UPDATE SKIP LOCKED| PG
    WRK -->|Extract PDF/DOCX| S3
    WRK -->|Embed & Upsert| CH
```

- **API Process** (`documind.api.app`): Serves REST and Server-Sent Events (SSE) endpoints under `/api/v1` for cookie-based JWT authentication, workspace isolation, multipart PDF/DOCX uploads, signed downloads, hybrid retrieval, LangGraph RAG streaming/non-streaming chat, conversation history, message feedback, and health checks.
- **Worker Process** (`workers.ingest`): Polls PostgreSQL job queues (`FOR UPDATE SKIP LOCKED`), validates and extracts PDF/DOCX documents from object storage, creates deterministic chunks, generates embeddings, indexes into PostgreSQL + ChromaDB, and periodically cleans up expired leases/idempotency/rate-limit records.
- **Retrieval & Reranking**: Hybrid retrieval fuses dense vector search (ChromaDB) and workspace-scoped BM25 lexical search via Reciprocal Rank Fusion (RRF), followed by FastEmbed cross-encoder reranking (`Xenova/ms-marco-MiniLM-L-6-v2`) and strict citation validation. Dense vectors support free local CPU embeddings via FastEmbed (`BAAI/bge-small-en-v1.5`, 384 dimensions) as well as `openai` and offline `fake` (1536 dimensions) providers.
- **Frontend SPA** (`frontend/`): React + TypeScript + Vite application featuring the **Orbital Obsidian** UI across authentication, AI Chat & Source Inspector (`/`), Dashboard (`/dashboard`), Document Library (`/documents`), Workspaces (`/workspaces`), and Settings (`/settings`).

### RAG & Hybrid Retrieval Pipeline

1. **Query Rewriting (Follow-Ups)**: Follow-up turns can rewrite coreferent questions conservatively using the configured `rewrite_llm` under an isolated quota reservation, skipping rewrite on single-turn or self-contained queries.
2. **Parallel Hybrid Search**: Executes ChromaDB dense similarity search alongside workspace-scoped BM25 lexical search, then merges candidates with Reciprocal Rank Fusion (RRF).
3. **PostgreSQL Provenance Verification & Reranking**: Filters fused candidates against non-deleted PostgreSQL chunks (`verify_active_chunks_with_source`) and scores top candidates using the local FastEmbed ONNX cross-encoder (`Xenova/ms-marco-MiniLM-L-6-v2`).
4. **Grounded Generation & Citation Validation**: Prompts the configured LLM (`groq`, `openai`, or offline `fake`) with bounded context passages, validates citation markers against retrieved chunk indices, and persists user/assistant turns atomically.

## Technology Stack

- **Backend**: Python 3.12+, FastAPI, Uvicorn, SQLAlchemy (async), asyncpg, Alembic, Pydantic Settings
- **Orchestration & AI**: LangGraph, LangChain OpenAI/Text Splitters, Groq free tier (or OpenAI-compatible/fake dev provider), local FastEmbed embeddings (`BAAI/bge-small-en-v1.5`) & cross-encoder reranker (`Xenova/ms-marco-MiniLM-L-6-v2`), optional Langfuse tracing
- **Databases & Storage**: PostgreSQL 16 (source of truth, migrations `0001`–`0005`), ChromaDB 0.5.x (vector index), MinIO / S3-compatible object storage, in-memory BM25 lexical index
- **Frontend**: React 19, TypeScript, Vite 7, React Router, TanStack Query, `react-markdown`, Vitest + Testing Library

## Prerequisites

- **Python** 3.12+ (with `pip` / virtual environment support)
- **Node.js** 20+ / npm (for the React + Vite frontend)
- **Docker & Docker Compose** (optional/recommended for running PostgreSQL, ChromaDB, MinIO, API, and Worker containers locally)

## Environment Configuration

1. Copy the template environment file (never commit `.env` or expose real API keys):

   ```bash
   cp .env.example .env
   ```

2. Key variables in `.env.example` include:
   - **Database**: `DATABASE_URL` (default `postgresql+asyncpg://documind:documind@localhost:5433/documind`), `TEST_DATABASE_URL` (`documind_test`), `DB_POOL_SIZE`, `DB_MAX_OVERFLOW`
   - **Vector & Object Store**: `CHROMA_HOST`, `CHROMA_PORT`, `OBJECT_STORE_ENDPOINT`, `OBJECT_STORE_BUCKET`, `OBJECT_STORE_ACCESS_KEY`, `OBJECT_STORE_SECRET_KEY`, `OBJECT_STORE_USE_IAM_ROLE`, `OBJECT_STORE_ADDRESSING_STYLE`, `SIGNED_URL_TTL_SECONDS`
   - **Auth & Rate Limiting**: `JWT_SECRET` (minimum 32 bytes in production), `JWT_EXPIRE_MINUTES`, `COOKIE_DOMAIN`, `ALLOWED_ORIGINS`, `AUTH_RATE_LIMIT_LOGIN_PER_MIN`, `AUTH_RATE_LIMIT_REGISTER_PER_MIN`, `AUTH_RATE_LIMIT_WINDOW_SECONDS`, `AUTH_RATE_LIMIT_MAX_KEYS`, `TRUST_PROXY_HEADERS`, `TRUSTED_PROXY_CIDRS`
   - **LLM (Groq Free Tier / OpenAI / Fake — No Paid Services Required by Default)**:
     - Zero paid APIs are required by default: local development and offline tests run at **$0** with `LLM_PROVIDER=fake`, `EMBEDDING_PROVIDER=fake` (or local CPU `fastembed`), `RERANKER_PROVIDER=fastembed`, and self-hosted Docker dependencies.
     - For live free-tier LLM inference, DocuMind uses **Groq-hosted models** (`LLM_PROVIDER=groq`, `GROQ_API_KEY`, `GROQ_MODEL=openai/gpt-oss-120b`, `GROQ_REWRITE_MODEL=openai/gpt-oss-20b`, `GROQ_BASE_URL=https://api.groq.com/openai/v1`) paired with local CPU FastEmbed embeddings/reranking so no paid LLM or embedding subscriptions are needed. (`openai` remains an optional OpenAI-compatible choice if configured.)
   - **Embeddings (FastEmbed / FakeEmbedder / OpenAI)**:
     - **FastEmbed (local CPU semantic retrieval)**: `EMBEDDING_PROVIDER=fastembed`, `EMBEDDING_MODEL=BAAI/bge-small-en-v1.5`, `EMBEDDING_DIM=384` (optional: `EMBEDDING_CACHE_DIR`, `EMBEDDING_LOCAL_FILES_ONLY`, `EMBEDDING_THREADS`).
     - **FakeEmbedder (offline dev/test default)**: `EMBEDDING_PROVIDER=fake`, `EMBEDDING_MODEL=text-embedding-3-small`, `EMBEDDING_DIM=1536` (deterministic synthetic hashes for offline tests/existing 1536-dim workspaces; forbidden in `production`).
     - **Collection dimension compatibility**: Chroma collection names encode model, version, and dimension (`ws_<id>_emb_<hash>`). Never mix `1536`-dim (`fake`/`openai`) and `384`-dim (`fastembed`) collections in an existing workspace without reindexing via `POST /api/v1/workspaces/{id}/reindex` or using a newly created workspace.
   - **Reranker**: `RERANKER_PROVIDER` (`fastembed` or `fake`), `RERANKER_MODEL`
   - **Observability (optional)**: `LANGFUSE_ENABLED`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`

### Production security configuration (Order 3)

Production assumes a **same-origin** deployment: the React SPA and `/api/v1` are served from one HTTPS origin behind a reverse proxy such as Caddy. The API does not register permissive CORS middleware; cross-origin browser deployments are unsupported until a separate CORS order.

Production startup validates the following and fails fast with the offending variable name:

- `ALLOWED_ORIGINS`: at least one valid `https://` origin; wildcard, `null`, localhost, loopback, private, and link-local origins are rejected. Values are normalized for exact CSRF matching.
- `AUTH_RATE_LIMIT_LOGIN_PER_MIN` / `AUTH_RATE_LIMIT_REGISTER_PER_MIN`: must be `> 0` in production (sliding-window per-IP and per-account throttling before Argon2id verification, bounded by `AUTH_RATE_LIMIT_MAX_KEYS`).
- `OBJECT_STORE_ACCESS_KEY` / `OBJECT_STORE_SECRET_KEY`: both must be set, or `OBJECT_STORE_USE_IAM_ROLE=true` must be set with both keys empty.
- `EMBEDDING_BASE_URL` / `GROQ_BASE_URL` / `LLM_BASE_URL`: when configured, must use `https://` in production; custom non-official proxy hosts require `EMBEDDING_ALLOW_UNVERIFIED_PROXY_IN_PROD=true` or `LLM_ALLOW_UNVERIFIED_PROXY_IN_PROD=true`. Official OpenAI (`https://api.openai.com/v1`) and Groq (`https://api.groq.com/openai/v1`) endpoints are allowed by default.
- `SIGNED_URL_TTL_SECONDS`: must be between 60 and 3600 seconds.
- `TRUST_PROXY_HEADERS`: remains `false` by default. When enabled in production, `TRUSTED_PROXY_CIDRS` must list the reverse-proxy networks (cannot include `0.0.0.0/0` or `::/0`); forwarded headers are only trusted when the immediate peer is inside one of those CIDRs. `X-Forwarded-For` is resolved right-to-left so attacker-prepended hops are ignored.

Deployment-dependent values deliberately left unresolved until the deployment review:

- Exact production domain(s) and HTTPS `ALLOWED_ORIGINS`.
- Reverse-proxy/CDN topology, trusted proxy CIDRs, and whether the proxy strips client-supplied forwarding headers.
- Uvicorn `--proxy-headers` / `FORWARDED_ALLOW_IPS`: keep disabled, or restrict it to the same trusted proxy CIDRs, so `request.client.host` remains the real immediate peer and forwarding headers are not trusted twice.
- Whether S3 uses static keys (for example MinIO) or an explicit IAM role, and whether `OBJECT_STORE_PUBLIC_ENDPOINT` is HTTPS.
- Embedding provider activation and reindex timing (existing 1536-dimension collections remain untouched).
- Reverse-proxy SSE buffering/timeouts and cookie domain/secure settings.

## Docker Dependency Services

Start only the stateful infrastructure containers (PostgreSQL `5433` -> `5432`, ChromaDB `8000`, MinIO `9000` API / `9001` console):

```powershell
docker compose up -d postgres chromadb minio
```

> **Windows Note:** `docker-compose.yml` also defines `api` (`--reload` over a read-only `./src:/app/src:ro` bind mount) and `worker`. On Windows Docker Desktop, Rust `watchfiles` (`--reload`) inside Linux containers can fail with `os error 5` on bind mounts. For reliable local Windows development, run PostgreSQL, ChromaDB, and MinIO in Docker and run FastAPI, the ingestion worker, and Vite natively on the host as shown below. On Linux/macOS, `docker compose up --build` starts the full stack.

Verify API health endpoints once the backend is running:

```powershell
curl http://127.0.0.1:8080/api/v1/health/live
curl http://127.0.0.1:8080/api/v1/health/ready
```

## Local Setup & Startup

### Windows PowerShell (Preferred Local Workflow)

Assuming `.env` is configured and Docker dependency services (`postgres`, `chromadb`, `minio`) are running:

```powershell
# 1. Create and activate virtual environment (first-time setup)
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install backend with dev dependencies (first-time setup)
pip install -e ".[dev]"

# 3. Check or apply database migrations
.venv\Scripts\alembic.exe current
.venv\Scripts\alembic.exe upgrade head

# 4. Terminal 1 — Start the FastAPI server (port 8080; `--reload` optional on Windows host)
.venv\Scripts\uvicorn.exe documind.api.app:create_app --factory --host 127.0.0.1 --port 8080

# 5. Terminal 2 — Start the ingestion worker
.venv\Scripts\python.exe -m workers.ingest

# 6. Terminal 3 — Install frontend packages (first-time) and start Vite (port 5173)
npm.cmd --prefix frontend install
npm.cmd --prefix frontend run dev
```

### Linux / macOS

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
alembic upgrade head
uvicorn documind.api.app:create_app --factory --host 0.0.0.0 --port 8080 --reload
# Separate terminal:
python -m workers.ingest
# Separate terminal:
npm --prefix frontend install && npm --prefix frontend run dev
```

Vite runs on `http://localhost:5173` and proxies `/api/v1` requests to `http://localhost:8080` (`VITE_API_PROXY_TARGET` override supported).

## Testing & Verification Commands

### Backend Checks

```powershell
# Lint, formatting, and strict type checks
.venv\Scripts\ruff.exe check src/ workers/ tests/ migrations/
.venv\Scripts\ruff.exe format --check src/ workers/ tests/ migrations/
.venv\Scripts\mypy.exe src/ workers/

# Unit tests (no external DB/services required)
.venv\Scripts\pytest.exe tests/unit/ -v --tb=short

# Integration tests (drops/recreates isolated TEST_DATABASE_URL `documind_test`; requires live PostgreSQL, ChromaDB, MinIO)
.venv\Scripts\pytest.exe tests/integration/ -v --tb=short
```

*(On Linux/macOS with `.venv` activated, omit the `.venv\Scripts\` prefix and `.exe` suffix.)*

### Frontend Checks

```bash
# From repository root (or inside frontend/ without --prefix)
npm --prefix frontend run typecheck
npm --prefix frontend run lint
npm --prefix frontend test
npm --prefix frontend run build
```

On Windows PowerShell where execution policies block `.ps1` shims, use `npm.cmd --prefix frontend run <script>` or `npm.cmd --prefix frontend test`.

## API Documentation Location

- **Interactive OpenAPI / Swagger UI**: `http://localhost:8080/docs` (and OpenAPI schema at `http://localhost:8080/openapi.json`) when the FastAPI backend is running.
- **Architecture & Evaluation Docs**: See [architecture-deep-dive.md](docs/architecture-deep-dive.md), [groq-setup.md](docs/groq-setup.md), [evaluation-metrics.md](docs/evaluation-metrics.md), and ADRs under `docs/adr/`.

## Screenshots

### Authentication (`/login`)
![DocuMind Login Screen](docs/screenshots/01-login.png)

### Dashboard (`/dashboard`)
![DocuMind Dashboard](docs/screenshots/02-dashboard.png)

### Document Library (`/documents`)
![DocuMind Document Library](docs/screenshots/03-documents.png)

### AI Chat & Source Inspector (`/`)
![DocuMind AI Chat and Citation Inspector](docs/screenshots/04-chat-citations.png)

## Known Limitations

- **Supported Document Formats**: Only PDF and DOCX uploads are enabled; URL ingestion is deferred and not implemented.
- **Offline Embeddings Default**: `EMBEDDING_PROVIDER=fake` (`1536` dims) is kept in `.env.example` for zero-cost offline testing and existing `1536`-dim development collections; configure `EMBEDDING_PROVIDER=fastembed` (`BAAI/bge-small-en-v1.5`, `384` dims) for free local CPU semantic retrieval on new or reindexed workspaces.
- **Rate Limiter Scope**: Auth endpoint rate limiting (`BoundedSlidingWindowLimiter`) uses bounded in-memory sliding windows per API process; multi-replica production deployments should share a distributed store or stickiness.
- **Frontend Settings & Workspace Scope**: No backend user-preferences update, password-change, or workspace rename/delete endpoints exist; the Settings and Workspaces views expose only backend-supported read-only profile fields, session verification/logout, workspace switching/creation/reindexing, and service health checks.
- **Document List Window**: The Document Library loads up to 100 documents per query (`limit=100, offset=0`), so client-side search, filters, and status breakdowns reflect the loaded batch alongside the server-reported `total`.
