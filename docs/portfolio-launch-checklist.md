# DocuMind — Portfolio Launch & Production Hardening Checklist

**Current Baseline:** Phase 7 Complete (`PASS`), Dev DB `documind` at Alembic `0005`, `LLM_PROVIDER=fake` default preserved.  
**Rule:** Items below are **audit recommendations only** — do not mutate application code or start Phase 8 without explicit approval.

---

## Track A — Portfolio Launch Checklist (Zero Feature Code Required)

- [ ] **1. Move Verified Screenshots Into Repository**
  - Copy the 3 verified Phase 7 screenshots into `docs/assets/screenshots/`:
    - From `C:\Users\Asus\.gemini\antigravity\brain\5a540f7f-c577-4cc2-b67e-9ba1a8c6e878\ui-auth-login.png`
    - From `C:\Users\Asus\.gemini\antigravity\brain\5a540f7f-c577-4cc2-b67e-9ba1a8c6e878\ui-workspace-chat-citations-desktop.png`
    - From `C:\Users\Asus\.gemini\antigravity\brain\5a540f7f-c577-4cc2-b67e-9ba1a8c6e878\ui-workspace-mobile.png`
  - *(Optional polish)* Capture one additional screenshot with a multi-document real-OpenAI citation response once a live smoke key is approved.
- [ ] **2. Clean Workspace & `.gitignore` Before `git init`**
  - Add `/backups/` (and `*.dump`) to [.gitignore](file:///d:/Mine%20Projects/docuMind/.gitignore) so `backups/documind_pre_0005_20261205_104808.dump` is never committed.
  - Ensure `.env` stays ignored and `.env.example` contains zero real keys.
  - Add root `LICENSE` (MIT text matching [pyproject.toml](file:///d:/Mine%20Projects/docuMind/pyproject.toml#L11)).
- [ ] **3. Add Sample Demo Documents**
  - Create `examples/sample-docs/` containing 2–3 small, clean sample PDF/DOCX files (e.g., an architecture policy DOCX + technical manual PDF) so portfolio reviewers can drag-and-drop test locally in <60 seconds.
- [ ] **4. Rewrite Root `README.md` (Replace Frozen Phase 0 Content)**
  - Update status from `Phase 0 — Foundation` to **Phases 1–7 Complete**.
  - Embed desktop & mobile screenshots via relative paths.
  - Include Mermaid system diagram + clear honest scope matrix (separating implemented PDF/DOCX/Hybrid/SSE/Quota features from deferred Phase 8–10 features like URL ingestion, OCR, feedback UI, Langfuse/RAGAS).
  - Document exact Quick Start (`docker compose up --build`, `alembic upgrade head`, `cd frontend && npm install && npm run dev`, `LLM_PROVIDER=fake` vs. `openai`) and link [ADR-001](file:///d:/Mine%20Projects/docuMind/docs/adr/001-mvp-stack-decisions.md)–[ADR-007](file:///d:/Mine%20Projects/docuMind/docs/adr/007-langgraph-and-rag-generation-decisions.md) and [architecture-deep-dive.md](file:///d:/Mine%20Projects/docuMind/docs/architecture-deep-dive.md).
- [ ] **5. Final Pre-Push Gate Run**
  - Re-run `gitleaks detect --no-git --redact` across the entire repo, `ruff`, `mypy`, `pytest tests/unit`, `pytest tests/integration`, and `frontend` checks before initializing Git and pushing.

---

## Track B — Production Hardening Checklist (Required Before Public Deploy)

### Priority 1 — Blockers (Must Fix Before Staging/Prod)
- [ ] **P1.1 Live OpenAI Smoke Test:** Verify `OpenAIEmbeddings` + `OpenAILLM` (`gpt-4o-mini` non-streaming & SSE `stream_options={"include_usage": True}`) against real OpenAI APIs, and set hard monthly/daily billing limits in OpenAI dashboard.
- [ ] **P1.2 Fix CI Integration Services:** Add `chromadb/chroma:0.5.23` and `minio` service containers to [.github/workflows/ci.yml](file:///d:/Mine%20Projects/docuMind/.github/workflows/ci.yml) `integration-tests` job so live vector/object tests pass cleanly without silent fake fallback.
- [ ] **P1.3 Generic S3 Healthcheck & Addressing Config:** Replace MinIO-specific `/minio/health/live` in [health.py](file:///d:/Mine%20Projects/docuMind/src/documind/api/health.py#L115) with `boto3` `head_bucket`, and make `s3.addressing_style` configurable in [object_store.py](file:///d:/Mine%20Projects/docuMind/src/documind/storage/object_store.py#L44) for AWS S3 compatibility.
- [ ] **P1.4 Production Container Topology & Reverse Proxy:** Add production Dockerfile/Nginx (or managed PaaS routing) serving `frontend/dist` and proxying `/api/v1` with `proxy_buffering off` for SSE; create `docker-compose.prod.yml` removing `--reload`, root MinIO `0:0`, bind mounts, and hardcoded passwords.
- [ ] **P1.5 Auth Endpoint Rate Limiting:** Add per-IP / per-email throttling on `POST /auth/login` and `POST /auth/register` before Argon2id work ([auth.py](file:///d:/Mine%20Projects/docuMind/src/documind/api/auth.py)).

### Priority 2 — Operational & Reliability Hardening
- [ ] **P2.1 Schedule Maintenance Sweeps:** Wire periodic calls to `reconcile_workspace` ([reconciler.py](file:///d:/Mine%20Projects/docuMind/src/documind/retrieval/reconciler.py)) and `cleanup_expired_terminal_rows` ([idempotency_repository.py](file:///d:/Mine%20Projects/docuMind/src/documind/storage/idempotency_repository.py#L489)), plus pruning for `chat_rate_limits`.
- [ ] **P2.2 FastEmbed Cache & Container Checks:** Pre-bake or persist FastEmbed ONNX model cache cleanly when `RERANKER_LOCAL_FILES_ONLY=true`; add `HEALTHCHECK` to [Dockerfile](file:///d:/Mine%20Projects/docuMind/Dockerfile) and Trivy image scan to CI.
- [ ] **P2.3 DB Pool & Migration Rollout Gate:** Externalize `pool_size` / `max_overflow` ([database.py](file:///d:/Mine%20Projects/docuMind/src/documind/storage/database.py)) into `Settings`; enforce pre-deploy `alembic upgrade head` + automated DB/S3 backups & tested restore drill.
- [ ] **P2.4 API Ergonomics & Session Revocation:** Paginate `GET /conversations`, evaluate JWT `jti` / token-version revocation on logout, and add delete confirmation + reindex button in frontend UI.

---

## Track C — Recommended Next Milestone Order (Dependency-Safe)

1. **Immediate (Low-Risk / High Impact): Portfolio & CI Alignment**
   - Move screenshots into repo, add `LICENSE` + sample docs, rewrite `README.md`, update `.gitignore` (`backups/`), and fix CI `integration-tests` service containers (`chromadb` + `minio`) so GitHub Actions turns green on push.
2. **Next Milestone Option A (Recommended for AI Engineer Portfolio): Phase 8 — Observability & Evaluation**
   - Implement `POST /api/v1/feedback` (backing existing `FeedbackModel`) + UI thumbs up/down, Langfuse tracing exporter behind `LANGFUSE_*` settings, and a versioned golden evaluation set + RAGAS faithfulness/recall CI/benchmark gate.
3. **Next Milestone Option B (Required Before Public Users): Production Hardening & Staging Deploy**
   - Execute Priority 1 items (live OpenAI smoke test, S3 `head_bucket` readiness fix, auth rate limiting, Nginx SPA + SSE proxy, managed Postgres/S3 backups & restore drill).
4. **Deferred Beyond That: Phase 9 Optional Scope**
   - SSRF-safe URL ingestion (`kind="url"`), multi-user workspace invitations (`owner`/`member` management), and multi-pod PG FTS/ParadeDB evaluation if scale demands it.
