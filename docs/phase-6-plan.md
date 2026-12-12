# DocuMind Phase 6 Plan — LangGraph Orchestration & Grounded RAG Generation

**Status:** Revision 14 — Final Pre-Implementation Plan (`plan` mode only — zero code, migration, lockfile, Docker, or database changes applied)  
**Date:** 2026-12-02  
**Gravitas Policy Record:**
```json
{
  "planning": "deep",
  "context_depth": "dependency",
  "verification_depth": "impact",
  "delegation": "none",
  "reason_codes": [
    "new-orchestration-framework-langgraph",
    "prompt-injection-untrusted-context",
    "citation-integrity-vs-faithfulness",
    "admission-control-vs-actual-provider-usage",
    "dispatch-time-quota-recheck-under-for-update",
    "canonical-parent-first-lock-ordering-no-deadlocks",
    "claim-scoped-heartbeat-and-completion-safety-budget",
    "bounded-120s-lease-heartbeat-and-cte-cleanup",
    "conservative-local-14-message-reservation-bound",
    "fail-closed-pre-dispatch-tightening",
    "db-trigger-enforced-reservation-fsm"
  ]
}
```
**Verified Baseline:** Phases 0–5 completed (`99 passed` automated tests, Phase 4 & 5 benchmarks completed, offline `alembic heads` at `0004 (head)` with local Docker PostgreSQL stopped after host reboot, zero commits/pushes).

---

## 0. Locked Decisions (Approved for Phase 6)

1. **API scope:** Non-streaming JSON `POST /api/v1/workspaces/{workspace_id}/chat`, `GET /api/v1/workspaces/{workspace_id}/conversations`, and `GET /api/v1/workspaces/{workspace_id}/conversations/{conversation_id}` in Phase 6; SSE streaming (`/chat/stream`) deferred to Phase 7.
2. **Query rewriting (`FR-08`):** Deferred to Phase 7. Phase 6 runs direct hybrid retrieval + reranking without an extra rewrite LLM call.
3. **Strict citation fallback:** Enabled by default (`LLM_STRICT_CITATIONS=true`). Non-refusal outputs lacking any valid `[n]` citation fall back to `NO_EVIDENCE_TEXT` (`"I couldn't find this in your documents."`) with warning `"answer_lacks_valid_citations"`.
4. **Per-user chat rate limiting:** Enforced atomically in PostgreSQL (`RATE_LIMIT_CHAT_PER_MIN=20`, returning `429 RATE_LIMITED` + `Retry-After` header). In-memory-only counters are forbidden in production.
5. **Admission control, actual usage accounting & proxy policy:** Enforces **application reservation & dispatch admission control (`Guarantee A`)** via PostgreSQL atomic checks, fail-closed `mark_dispatched`, `4`-state `token_reservations`, PG trigger FSM enforcement, and Migration `0005` (`Section 6.2`, awaiting approval). Explicitly distinguishes **admission control** (gating new reservations and dispatches) from **actual daily provider consumption** (`Guarantee B` is not a hard cap: concurrent in-flight calls or overages can push reported `used_tokens` above `daily_token_cap`). Production retains `_ALLOWLISTED_OPENAI_MODEL_ENCODINGS` and default-disabled custom `LLM_BASE_URL` proxies.
6. **LLM provider cost protection:** `LLM_PROVIDER="fake"` remains default across dev, test, `.env.example`, and `docker-compose.yml`; production startup rejects `"fake"` and disabled limits.

---

## 1. Current Architecture Assessment

Direct inspection of Phases 0–5, `RetrievalService`, and `.venv`:
- [settings.py](file:///d:/Mine%20Projects/docuMind/src/documind/core/settings.py) defines `llm_api_key`, `llm_answer_model`, `llm_rewrite_model`, `rate_limit_chat_per_min=20`, `daily_token_cap=100000`, `context_k=8`, `context_max_chars=16000`.
- [docker-compose.yml](file:///d:/Mine%20Projects/docuMind/docker-compose.yml) runs `postgres`, `chromadb:0.5.23`, `minio`, `api`, and `worker` (**no Redis**); multi-worker coordination uses PostgreSQL.
- `tiktoken==0.14.0` is locked in `requirements.lock` and verified in `.venv`: `tiktoken.encoding_name_for_model` maps `gpt-4o-mini`, `gpt-4o`, `gpt-4.1-mini`, `gpt-4.1` -> `o200k_base` and `gpt-4-turbo` -> `cl100k_base`; `tiktoken.get_encoding(...)` downloads `.tiktoken` files unless cached (`TIKTOKEN_CACHE_DIR`), so local request bounds run **100% offline via UTF-8 byte ceilings**.
- `ChatOpenAI` (`langchain-openai==1.8.5`) exposes `max_tokens` (`tools=[]`, `n=1`).
- [models.py](file:///d:/Mine%20Projects/docuMind/src/documind/storage/models.py#L234-L283) defines `ConversationModel` and `MessageModel` without `seq`, token columns, rate-limit windows, or quota/reservation tables.
- [app.py](file:///d:/Mine%20Projects/docuMind/src/documind/api/app.py#L88-L95) `handle_documind_error` must forward `Retry-After` response headers when `retry_after` is in `exc.detail`.
- `RetrievalService.retrieve_and_rerank` ([retrieval_service.py](file:///d:/Mine%20Projects/docuMind/src/documind/services/retrieval_service.py)) + `prepare_evidence_context` ([context.py](file:///d:/Mine%20Projects/docuMind/src/documind/retrieval/context.py#L8-L53)) handle hybrid retrieval, PG authorization, reranking, and evidence prep (`99 passed`); `LLM` & `FakeLLM` exist in [ports.py](file:///d:/Mine%20Projects/docuMind/src/documind/domain/ports.py#L150-L159) and [fakes.py](file:///d:/Mine%20Projects/docuMind/src/documind/domain/fakes.py#L54-L78).

---

## 2. Updated Architecture & Fail-Closed Reservation State Flow

### 2.1 Request Execution Flow

```
  POST /api/v1/workspaces/{workspace_id}/chat [+ optional Idempotency-Key header]
    │  [CurrentUser + ActiveWorkspace (404 cross-tenant) + verify_csrf_origin]
    ▼
  ChatService (src/documind/services/chat_service.py)
    ├── 0. Input Validation, HTTP Claim Acquisition & Immediate Pre-Dispatch Heartbeat (§5.1):
    │      - Validate question <= 2000 chars AND <= 4096 UTF-8 bytes + optional Idempotency-Key header (422 if malformed)
    │      - Compute usage_date (UTC — intentional daily scope §5.1) & canonical request_fingerprint = SHA-256(ws, conv, question)
    │      - Derive stable DB reserve_idempotency_key (from HTTP key if supplied, else fresh UUID) BEFORE any retry loop
    │      - If Idempotency-Key header supplied: atomic claim/lookup on http_idempotency_keys(user_id, workspace_id, 'chat', usage_date, key):
    │          * On new claim: acquires status='in_progress', lease_token=UUID, lease_generation=1, reservation_id=NULL,
    │            lease_expires_at=now()+30s, dispatch_started=FALSE, expires_at=(usage_date+1d+1h UTC)
    │          * Different request_fingerprint -> 409 Conflict (IDEMPOTENCY_KEY_CONFLICT); zero LLM/quota side effects
    │          * Already 'completed' -> immediately return cached 200 ChatResponse (0 reservations, 0 LLM calls, 0 messages)
    │          * Already 'abandoned' or 'failed' -> reject 409 Conflict (require new key; NEVER spawns duplicate LLM call!)
    │          * Already 'in_progress' & lease_expires_at > now() -> reject 409 Conflict (active claim in flight)
    │          * Already 'in_progress' & lease_expires_at <= now() -> fence via CAS -> 'abandoned' (bump lease_generation,
    │            rotate lease_token) & reconcile linked reservation cleanly -> return 409 Conflict (NO second LLM dispatch!)
    │      - START SCOPED HEARTBEAT IMMEDIATELY after new claim acquisition (covering Steps 1, 2, and 3 inside one
    │        cancellation-safe try/except/finally block):
    │          * Ticks every 10s -> renews lease_expires_at = LEAST(now() + 30s, created_at + 120s) via ownership CAS
    │            (WHERE status='in_progress' AND dispatch_started=FALSE AND lease_token=:tok AND lease_generation=:gen
    │             AND lease_expires_at > now() AND created_at + interval '120 seconds' > now())
    │          * On lease loss / 120s cap (0 rows): cancels pre-dispatch work immediately, releases any still-'reserved'
    │            hold (actual_tokens=0), never reclaims same key, never dispatches, exits 409/503
    │          * On any Step 1–3 error or client/shutdown cancellation: shielded cleanup stops & awaits heartbeat task,
    │            releases any 'reserved' hold, and CAS-marks still-owned claim 'failed' (except no_evidence_reply -> Step 7)
    ├── 1. Snapshot History Read (under active heartbeat; no DB write lock held):
    │      - Verify conversation_id matches (id, workspace_id, user_id) -> 404 otherwise (triggers cancellation-safe cleanup)
    │      - Load committed history ORDER BY seq DESC LIMIT (2 * llm_max_history_turns = 12),
    │        reverse to ASC, trim cleanly to <= 12 messages AND <= 4096 UTF-8 bytes;
    │        capture snapshot_max_seq (0 for new conversation; COALESCE(MAX(seq), 0) for existing)
    ├── 2. Atomic Rate Limit, Idempotent Reservation & Immediate Claim Linking (Canonical Lock Order §3.5):
    │      - Increment chat_rate_limits (user_id, utc_minute) -> 429 RATE_LIMITED (+ Retry-After)
    │      - reserve_quota(user_id, usage_date, reserve_idempotency_key, reserve_tokens, pre_dispatch_ttl=30s):
    │          * Retries ONLY on explicit PG rollback SQLSTATE 40P01/40001 (never connection drops/unknown commits!)
    │          * Ensure parent daily_token_usage(user_id, usage_date) exists (ON CONFLICT DO NOTHING)
    │          * Lock daily_token_usage(user_id, usage_date) FOR UPDATE FIRST
    │          * Check existing token_reservations(user_id, usage_date, reserve_idempotency_key) FOR UPDATE SECOND:
    │              - If found & status=='reserved' & expires_at > db_now: return active reservation untouched (no duplicate insert/increment)
    │              - If found & status=='reserved' & expires_at <= db_now: reconcile inline ('reserved' -> 'released',
    │                actual_tokens=0, reserved_tokens -= old_reserved) -> COMMIT -> return terminal 'released' row
    │                (NEVER return expired hold as active & NEVER silently create replacement reservation!)
    │              - If found & status IN ('dispatched','settled','released'): return existing state untouched;
    │                caller aborts without creating replacement reservation or calling LLM (ConflictError/503)
    │          * Otherwise inline reconcile expired rows (ORDER BY reservation_id FOR UPDATE) BEFORE cap check
    │          * Admission check: used_tokens + reserved_tokens + reserve_tokens <= daily_token_cap
    │            (Guarantee A: Application Reservation & Dispatch Admission Control -> 429 QUOTA_EXCEEDED + Retry-After)
    │          * Insert token_reservations(status='reserved', idempotency_key, dispatched_at=NULL, expires_at=now+30s) & add reserved_tokens
    │      - LINK RESERVATION IMMEDIATELY to http_idempotency_keys (if keyed):
    │          * UPDATE http_idempotency_keys SET reservation_id=:rid, updated_at=now()
    │            WHERE id=:hk_id AND status='in_progress' AND dispatch_started=FALSE
    │              AND lease_token=:tok AND lease_generation=:gen AND lease_expires_at > now() RETURNING id
    │          * If 0 rows updated (claim lost during Step 1/2): immediately release_reservation(:rid, actual_tokens=0),
    │            stop heartbeat, never reclaim key, abort 409/503 before Step 3!
    ├── 3. Pre-Dispatch Retrieval, 14-Message Bounding & Heartbeat Handoff (still status='reserved'):
    │      - Node [retrieve] -> RetrievalService.retrieve_and_rerank(..., rerank=True) (runs under Step 0 heartbeat)
    │      - Branch:
    │          ├── Insufficient Evidence -> Node [no_evidence_reply] -> stop & await heartbeat cleanly ->
    │          │                          release_reservation (0 billed) -> Step 7 atomic persistence + ownership proof
    │          └── Evidence Available -> prompts.py builds up to 14 messages (1 sys + <=12 hist + 1 user),
    │                                    context post-escaping bounded to llm_max_context_bytes (16384 B);
    │                                    compute local tight_reserve_tokens = est_req_tokens + llm_max_tokens;
    │                                    acquire LLM Semaphore + stop & await heartbeat cleanly before Step 4
    ├── 4. Claim Lease Fence (120s Cap + Completion Budget) & Fail-Closed Pre-Dispatch Checkpoint (PostgreSQL):
    │      - Completion safety budget llm_completion_safety_seconds (default 15.0s) covers response handling,
    │        citation validation, Step 6 quota settlement, and Step 7 atomic persistence.
    │      - If Idempotency-Key claimed: atomically prove & cap lease BEFORE setting dispatch_started=TRUE:
    │          * UPDATE http_idempotency_keys SET dispatch_started=TRUE,
    │            reservation_id=COALESCE(reservation_id, :rid),
    │            lease_expires_at=LEAST(now() + make_interval(secs => :http_dispatch_lease_seconds),
    │                                   created_at + interval '120 seconds'),
    │            updated_at=now()
    │            WHERE id=:hk_id AND status='in_progress' AND lease_token=:tok AND lease_generation=:gen
    │              AND lease_expires_at > now()
    │              AND LEAST(now() + make_interval(secs => :http_dispatch_lease_seconds),
    │                        created_at + interval '120 seconds')
    │                  >= now() + make_interval(secs => :llm_timeout_seconds + :llm_completion_safety_seconds)
    │            RETURNING lease_expires_at, now() AS db_now
    │          * (Default http_dispatch_lease_seconds=95s, llm_completion_safety_seconds=15s -> fails closed if remaining
    │            window < llm_timeout_seconds + 15s; 120s created_at ceiling is NEVER extended!)
    │          * If 0 rows (fenced/expired/remaining < provider_timeout + completion_safety):
    │            abort cleanly 409/503, release 'reserved' hold ('reserved' -> 'released'), NO LLM call!
    │      - mark_dispatched(reservation_id, tight_reserve_tokens, dispatch_ttl=90s, http_lease_expires_at?) [§3.5]:
    │          0. Non-locking lookup of (user_id, usage_date) for reservation_id (no reservation lock held!)
    │          1. Lock daily_token_usage(user_id, usage_date) FOR UPDATE FIRST
    │          2. Lock token_reservations(reservation_id) FOR UPDATE SECOND & revalidate (user_id, usage_date, status, expires_at)
    │          3. Verify status == 'reserved' AND expires_at > db_now:
    │             - If status != 'reserved': abort 503, NO LLM call
    │             - If status == 'reserved' AND expires_at <= db_now: reconcile expired row inline ('reserved' -> 'released',
    │               actual_tokens=0, daily_token_usage.reserved_tokens -= old_reserved) -> COMMIT -> abort 503, NO LLM call!
    │             - If keyed AND (http_lease_expires_at - db_now) <= llm_completion_safety_seconds (stalled past viable window):
    │               release ('reserved' -> 'released', actual_tokens=0) -> COMMIT -> abort 503, NO LLM call!
    │          4. Verify tight_reserve_tokens <= old_reserved (= row.reserved_tokens):
    │             - If tight_reserve_tokens > old_reserved:
    │                 DO NOT DISPATCH! Release ('reserved' -> 'released', actual_tokens=0,
    │                 daily_token_usage.reserved_tokens -= old_reserved) -> COMMIT -> raise 503 LLM_UNAVAILABLE!
    │          5. Fresh dispatch-time quota check WITHOUT double-counting old_reserved:
    │             - other_reserved = daily_token_usage.reserved_tokens - old_reserved
    │             - projected_total = daily_token_usage.used_tokens + other_reserved + tight_reserve_tokens
    │             - If projected_total > daily_token_cap (e.g., overage or concurrent in-flight completion):
    │                 DO NOT DISPATCH! Release ('reserved' -> 'released', actual_tokens=0,
    │                 daily_token_usage.reserved_tokens -= old_reserved) -> COMMIT -> raise 429 QUOTA_EXCEEDED (+ Retry-After)!
    │          6. Only if all checks pass:
    │             - Shrink row.reserved_tokens = tight_reserve_tokens
    │             - Update daily_token_usage.reserved_tokens = other_reserved + tight_reserve_tokens
    │             - Transition status: 'reserved' -> 'dispatched', dispatched_at=now(), expires_at=now()+90s -> COMMIT
    ├── 5. External LLM Call + Citation Validation (Preserving Completion Safety Budget):
    │      - Compute clamped provider timeout preserving full llm_completion_safety_seconds budget:
    │        effective_llm_timeout = min(llm_timeout_seconds,
    │                                    reservation_ttl_remaining - llm_completion_safety_seconds,
    │                                    http_lease_remaining - llm_completion_safety_seconds)
    │        (If <= 0 before dispatch, settle_conservative and abort 503 without external call!)
    │      - Invoke OpenAILLM / FakeLLM (tools=[], n=1, max_tokens=1024, timeout=effective_llm_timeout;
    │        never auto-retries ambiguous APITimeoutError)
    │      - Node [validate_citations] -> referential integrity + strict fallback
    ├── 6. Terminal Settlement / Release (try/finally — Canonical Lock Order §3.5, never re-runs LLM):
    │      - Runs prior to Step 7 (and even if completion processing later overruns HTTP lease window, actual provider usage
    │        and overages are still reconciled into token_reservations & daily_token_usage!):
    │      - Each operation reads (user_id, usage_date) non-lockingly first, locks daily_token_usage FOR UPDATE FIRST,
    │        locks token_reservations FOR UPDATE SECOND, revalidates identity + status:
    │      - Still 'reserved' -> release_reservation -> status='released', actual_tokens=0, reserved_tokens -= old_reserved
    │      - Response received while 'dispatched' -> settle_reservation -> status='settled',
    │        reserved_tokens -= row.reserved_tokens, used_tokens += charged_tokens (even if > row.reserved_tokens!)
    │      - Post-dispatch timeout/error/cancel -> settle_conservative(actual_tokens=row.reserved_tokens)
    │      - Already 'settled' by conservative expiry reconciler before late worker finished:
    │          -> late-response overage reconciliation (canonical lock order): if reported actual_tokens > row.actual_tokens,
    │             charge positive delta onto row.actual_tokens & used_tokens; else idempotent no-op; reject response -> 503!
    │      - On pre-commit failure where no conversation turn commits: if owning (lease_token, lease_generation) & lease unexpired,
    │        CAS http_idempotency_keys.status='failed' (keeping retention expires_at)
    └── 7. Single Atomic Conversation + Leased HTTP Idempotency Completion Transaction:
           - SELECT conversation FOR UPDATE -> next_seq = COALESCE(MAX(seq), 0) + 1
           - Insert user (seq=next_seq) + assistant (seq=next_seq+1)
           - PROVE HTTP CLAIM OWNERSHIP BEFORE COMMIT (when Idempotency-Key present):
               * UPDATE http_idempotency_keys SET status='completed', response_status=200,
                 response_body=ChatResponse JSON, updated_at=now()
                 WHERE id=:hk_id AND status='in_progress' AND lease_token=:tok
                   AND lease_generation=:gen AND lease_expires_at > now() RETURNING id
               * If 0 rows updated (completion overran safety budget -> lease_expires_at <= now(), OR already fenced
                 'abandoned' by recovery/duplicate!): ROLLBACK entire Step 7 transaction!
                 (ZERO messages saved; 120s cap is NEVER extended; if still 'in_progress' & lease_expires_at <= now(),
                  fence via CAS -> 'abandoned'; reject stale worker 409/503; NO second LLM call permitted!)
           - COMMIT together (snapshot_max_seq recorded)
```

### 2.2 Reservation Finite State Machine

```
                      no_evidence / retrieval error / pre-dispatch cancel /
                      tight_reserve > old_reserved / dispatch-time quota exhausted / expired while 'reserved'
  [NEW] ──► ( reserved ) ────────────────────────────────────────────────────────► [ released ]
                 │                                                                  (terminal &
                 │ mark_dispatched() ONLY when ALL pass under FOR UPDATE:           immutable:
                 │   status=='reserved' AND tight<=old_reserved AND                 actual_tokens=0,
                 │   (used + (reserved - old_reserved) + tight <= cap)              dispatched_at=NULL)
                 ▼
          ( dispatched ) ──┬──► LLM response received ───────────────────────────► [ settled ]
                           │    (reconcile actual_tokens or missing-usage est.)     (terminal; only
                           │                                                         monotonic positive
                           └──► post-dispatch timeout / cancel / worker crash ──────► overage delta
                                (reconciler or finally settles conservatively:        allowed on
                                 actual_tokens = row.reserved_tokens)                 actual_tokens)
```

---

## 3. Quota Guarantees, Provider Policy, Fail-Closed Tightening & Transition Enforcement

### 3.1 Guarantee A — Application Reservation and Dispatch Admission Control
- **Two-Stage Atomic Admission Control (`reserve_quota` + `mark_dispatched`):**
  - At **`reserve_quota`**: PostgreSQL atomically checks `used_tokens + reserved_tokens + new_reservation <= daily_token_cap` before admitting a new reservation (`429 QUOTA_EXCEEDED` + `Retry-After` if insufficient).
  - At **`mark_dispatched` (fresh dispatch-time recheck)**: Immediately before moving `'reserved' -> 'dispatched'`, `mark_dispatched` locks `daily_token_usage FOR UPDATE` then `token_reservations FOR UPDATE` and rechecks latest committed quota without double-counting `old_reserved`: `(used_tokens + (reserved_tokens - old_reserved) + tight_reserve_tokens) <= daily_token_cap`. If an overage or concurrent in-flight completion has since exhausted `daily_token_cap`, `mark_dispatched` **refuses dispatch**, releases `'reserved' -> 'released'` (`actual_tokens = 0`), decrements `old_reserved` from `daily_token_usage.reserved_tokens`, and returns **`429 QUOTA_EXCEEDED`** (`+ Retry-After`).
- **Sole Provider-Dispatch Gate (`mark_dispatched`):** `mark_dispatched` remains the only gate prior to calling the LLM adapter and fails closed (`'reserved' -> 'released'`, controlled `503`) whenever `tight_reserve_tokens > old_reserved`.
- **Full Actual Usage Accounting & Post-Overage Blocking:** Actual provider usage is reconciled in full (`used_tokens += actual_tokens`), including any usage exceeding the reservation (`actual_tokens > row.reserved_tokens`). If actual usage exceeds `daily_token_cap`, the application records the full overage and blocks **subsequent** reservation admissions (`reserve_quota`) AND pending pre-dispatch transitions (`mark_dispatched`) while the applicable daily quota remains exhausted.
- **Admission Control vs. Actual Daily Consumption:** Already-dispatched requests or concurrent in-flight requests may complete and report additional usage; therefore, **actual provider usage CAN exceed `daily_token_cap`**. Guarantee A is strictly an **application-side admission-control mechanism**, not a hard cap on actual provider consumption or billing.
- **Crash Recovery Retained:** Preserves atomic settlement, conservative post-dispatch settlement (`dispatched -> settled` at `reserved_tokens`), pre-dispatch `'reserved'` expiry release (`reserved -> released` at `0`), and monotonic overage reconciliation.

### 3.2 Guarantee B — Provider Billing Protection (Not Enforced by App Accounting)
- **No Hard Provider Billing Cap:** DocuMind does **not** claim or enforce a hard cap on actual provider consumption or billing from local estimates or admission checks:
  - The local calculation (`2,080 + ... <= 27,680`) is a **conservative application-side estimate under documented assumptions** — **not** a guaranteed OpenAI serialization or billing contract.
  - Provider-side serialization updates, tokenizer drift, model changes, hidden server system overhead, reasoning tokens, concurrent in-flight completions, and vendor billing behavior cannot be capped locally by an application formula or proven by finite tests.
  - **Overage Reconciliation:** Reported `actual_tokens > row.reserved_tokens` is charged in full into `used_tokens` (including monotonic positive deltas after prior conservative expiry settlement), logged (`quota_reservation_overage`), and prevents **subsequent** admissions while the daily quota remains exhausted under Guarantee A.
  - **Defense-in-Depth Recommendation:** Configure provider-side spending limits / hard project budgets in the LLM vendor billing dashboard as an independent billing safeguard.
- **Allowlist & Default-Disabled Proxy Policy (Retained Unchanged):**
  - `_ALLOWLISTED_OPENAI_MODEL_ENCODINGS` remains `"gpt-4o-mini": "o200k_base"`, `"gpt-4o": "o200k_base"`, `"gpt-4.1-mini": "o200k_base"`, `"gpt-4.1": "o200k_base"`, `"gpt-4-turbo": "cl100k_base"`.
  - In **`environment == "production"`**, startup rejects `"fake"`, rejects models outside `_ALLOWLISTED_OPENAI_MODEL_ENCODINGS`, and disables arbitrary custom `LLM_BASE_URL` proxies by default (`llm_allow_unverified_proxy_in_prod=False`).

### 3.3 Fail-Closed Pre-Dispatch Tightening & Dispatch-Time Quota Recheck (`mark_dispatched`)
- `min(old_reserved, tight_reserve_tokens)` is **prohibited**. Under strict lock order (`daily_token_usage FOR UPDATE` -> `token_reservations FOR UPDATE`):
  1. Verify `row.status == 'reserved'` (abort cleanly with `503` if already released on expiry).
  2. **Capacity vs. initial reservation:** If `tight_reserve_tokens > old_reserved`, **block provider dispatch**, release `'reserved' -> 'released'` (`actual_tokens = 0`), decrement `daily_token_usage.reserved_tokens -= old_reserved`, commit, and raise controlled `503 LLM_UNAVAILABLE`.
  3. **Dispatch-time quota recheck (exact aggregate arithmetic):** Compute `other_reserved = daily_token_usage.reserved_tokens - old_reserved` (avoiding double-counting `old_reserved`) and `projected_total = daily_token_usage.used_tokens + other_reserved + tight_reserve_tokens`. If `projected_total > daily_token_cap`, **block provider dispatch**, release `'reserved' -> 'released'` (`actual_tokens = 0`), decrement `daily_token_usage.reserved_tokens -= old_reserved`, commit, and raise **`429 QUOTA_EXCEEDED`** (+ `Retry-After`).
  4. **Dispatch commit:** Only if all checks pass (`tight_reserve_tokens <= old_reserved` AND `projected_total <= daily_token_cap`), update `row.reserved_tokens = tight_reserve_tokens`, set `daily_token_usage.reserved_tokens = other_reserved + tight_reserve_tokens`, and transition `'reserved' -> 'dispatched'`.
- **Subsequent `finally` idempotency:** Any `release_reservation` call after `mark_dispatched` committed a `'released'` rejection sees terminal `status == 'released'` and performs a no-op, ensuring every rejected reservation is released **once**.
- **Application Dispatch Invariant:** No request can dispatch from the application when `tight_reserve_tokens > old_reserved` OR when latest committed daily usage + active holds + `tight_reserve_tokens` exceeds `daily_token_cap`.

### 3.4 Database Transition Enforcement vs. Row `CHECK` Constraints
- Row-level SQL `CHECK` constraints inspect only single-row state (`NEW`) and cannot block `'settled' -> 'dispatched'`. Therefore Migration `0005` combines:
  1. **Row `CHECK` constraints (`Section 6.2`):** Enforce single-row domain & field invariants per status (`dispatched_at`, `resolved_at`, `actual_tokens`).
  2. **PostgreSQL `BEFORE UPDATE` trigger (`enforce_token_reservation_transition`):** Enforces exact one-way transitions (`reserved -> {reserved, dispatched, released}`, `dispatched -> {dispatched, settled}` with immutable `reserved_tokens`, `settled -> settled` allowing ONLY monotonic non-decreasing `actual_tokens` for overage reconciliation while keeping status/reserve/timestamps immutable, `released -> released` completely immutable, and immutable identity keys `reservation_id, user_id, usage_date, idempotency_key`).
  3. **Repository CAS guards:** Parameterized updates filter `WHERE reservation_id = :rid AND status = :expected_status` after canonical `FOR UPDATE` locking and treat terminal duplicates idempotently.

### 3.5 Canonical Quota Lock-Order Protocol, Idempotent Reserve, Deadlock/Serialization Retry & Edge Cases
Every transaction touching both `daily_token_usage` and `token_reservations` **must strictly acquire locks in parent-first order**:
1. **`daily_token_usage(user_id, usage_date) FOR UPDATE`** **FIRST**
2. **`token_reservations(reservation_id) FOR UPDATE`** **SECOND** (and deterministic `ORDER BY reservation_id ASC FOR UPDATE` when updating multiple rows in a bucket)

**Critical Invariant:** **No code path may hold a `token_reservations` row lock while acquiring or waiting on a `daily_token_usage` row lock.**

- **Discovery Protocol for Operations Starting With Only `reservation_id`:**
  Operations parameterized by `reservation_id` (`mark_dispatched`, `release_reservation`, `settle_reservation`, `settle_conservative`, and late-response overage reconciliation) execute an **unlocked** lookup first (`SELECT user_id, usage_date FROM token_reservations WHERE reservation_id = :rid` — holding zero locks across the lookup), then lock `daily_token_usage(user_id, usage_date) FOR UPDATE`, then lock `token_reservations(reservation_id) FOR UPDATE`, and **revalidate** `row.user_id == uid`, `row.usage_date == udate`, and current `row.status`.
- **Idempotent `reserve_quota` Protocol (`idempotency_key` + `usage_date` fixed BEFORE retry loop):**
  - Before entering the DB retry helper, the caller generates/receives a stable `idempotency_key` (`str(uuid4())` or deterministic hash derived from `(user_id, workspace_id, 'chat', usage_date, http_idempotency_key)`) and fixes `usage_date` (`UTC` date) so every confirmed `40P01`/`40001` retry uses the exact same `(user_id, usage_date, idempotency_key)` tuple.
  - Protected in storage by **`uq_token_reservations_user_date_idempotency`: `UNIQUE (user_id, usage_date, idempotency_key)`** (`Section 6.2`).
  - Inside `reserve_quota` (after locking `daily_token_usage FOR UPDATE` first), look up `WHERE user_id = :uid AND usage_date = :udate AND idempotency_key = :ikey FOR UPDATE`:
    - If found with `status == 'reserved'` AND `expires_at > db_now`: return the existing active reservation (`idempotent_replay=True`) without inserting a new row or incrementing `reserved_tokens`.
    - If found with `status == 'reserved'` AND **`expires_at <= db_now` (Expired Replay):** NEVER return an expired reservation as an active hold! Reconcile it atomically inside the same locked transaction (`'reserved' -> 'released'`, `actual_tokens = 0`, `resolved_at = db_now`, `resolution_reason = 'expired_pre_dispatch'`, `daily_token_usage.reserved_tokens -= existing.reserved_tokens` decremented **exactly once**), commit, and return the resulting terminal `'released'` reservation (`idempotent_replay=True`, no silent replacement reservation created — caller must issue a new request / new `Idempotency-Key`).
    - If found with `status IN ('dispatched', 'settled', 'released')`: return the existing reservation and its current status (`idempotent_replay=True`) without creating a replacement reservation or mutating counters; the service caller refuses treating it as a fresh reservation (`ConflictError` / `409` or `503`) and **must not** dispatch a duplicate LLM call.
- **Operation-by-Operation Audit (All 7 Quota Operations):**
  - **Shared Strict DB Retry Scope:** All 7 ledger operations (`reserve_quota`, `mark_dispatched`, `release_reservation`, `settle_reservation`, `settle_conservative`, `reconcile_expired`, and late-response overage reconciliation) run through `run_ledger_txn_with_retry(...)`, which retries (max `3` attempts, `10ms–50ms` jitter) **ONLY when PostgreSQL explicitly reports rolled-back SQLSTATE `40P01` (`DeadlockDetectedError`) or `40001` (`SerializationFailureError`)**. **Never retry connection failures, pool/socket drops, timeouts, or unknown/ambiguous commit outcomes automatically** (`503 LLM_UNAVAILABLE` surfaced immediately without blind retries). **External LLM API calls sit strictly outside this helper and are NEVER repeated due to a DB ledger retry.**
  - `reserve_quota`: Uses fixed `(user_id, usage_date, idempotency_key)` -> ensure parent (`ON CONFLICT DO NOTHING`) -> lock `daily_token_usage FOR UPDATE` -> check existing `idempotency_key` (and reconcile expired `'reserved'` hit to `'released'` before returning!) -> inline expire other `'reserved'`/`'dispatched'` rows (`ORDER BY reservation_id FOR UPDATE`) -> cap check -> insert `'reserved'` & increment `reserved_tokens`.
  - `mark_dispatched`: Non-locking `(user_id, usage_date)` lookup -> lock `daily_token_usage FOR UPDATE` -> lock `token_reservations FOR UPDATE` -> revalidate identity, `status == 'reserved'`, and **`expires_at > db_now`** (if `status == 'reserved'` AND `expires_at <= db_now`, reconcile `'reserved' -> 'released'` (`actual=0`, decrement `reserved_tokens` once), commit, and abort `503` with **zero LLM call**!) -> tighten / quota recheck -> update `daily_token_usage` & transition `'dispatched'` (or release `'released'`).
  - `release_reservation`: Non-locking `(user_id, usage_date)` lookup -> lock `daily_token_usage FOR UPDATE` -> lock `token_reservations FOR UPDATE` -> revalidate identity -> if `'reserved'`, transition `'released'` (`actual=0`) & subtract `reserved_tokens`; if `'released'`/`'settled'`, idempotent no-op; if `'dispatched'`, forbid release (trigger + error; caller uses `settle_conservative`).
  - `settle_reservation`: Non-locking `(user_id, usage_date)` lookup -> lock `daily_token_usage FOR UPDATE` -> lock `token_reservations FOR UPDATE` -> revalidate identity -> if `'dispatched'`, transition `'settled'` (`actual=charged_tokens`), subtract `row.reserved_tokens` & add `charged_tokens`; if `'settled'` with `reported > row.actual_tokens`, apply overage delta; else idempotent no-op.
  - `settle_conservative`: Non-locking `(user_id, usage_date)` lookup -> lock `daily_token_usage FOR UPDATE` -> lock `token_reservations FOR UPDATE` -> revalidate identity -> if `'dispatched'`, settle at `actual_tokens = row.reserved_tokens`; if `'reserved'`, release (`0` charged); if terminal `'settled'`/`'released'`, idempotent no-op.
  - `reconcile_expired` (startup/periodic sweep): Non-locking `SELECT DISTINCT user_id, usage_date FROM token_reservations WHERE status IN ('reserved', 'dispatched') AND expires_at <= now() ORDER BY user_id, usage_date` -> per `(user_id, usage_date)` bucket txn, lock `daily_token_usage FOR UPDATE` FIRST -> lock expired rows `ORDER BY reservation_id FOR UPDATE` SECOND -> release `'reserved'`, settle `'dispatched'` conservatively, apply parent deltas.
  - Late-response overage reconciliation: Non-locking `(user_id, usage_date)` lookup -> lock `daily_token_usage FOR UPDATE` FIRST -> lock `token_reservations FOR UPDATE` SECOND -> revalidate identity & `'settled'` -> if `reported > row.actual_tokens`, increment `used_tokens += (reported - row.actual_tokens)` & update `row.actual_tokens = reported`; else no-op; always reject stale response (`503`).
- **Missing-Row & Unknown Commit Handling:**
  - **Missing `reservation_id`** (in pre-lookup or after `FOR UPDATE`): Log `quota_reservation_missing`, abort cleanly (`503` in `mark_dispatched`/`settle`; logged no-op in cleanup `release`).
  - **Missing parent `daily_token_usage` row** (on existing reservation): Log integrity alert and abort cleanly (`503`).
  - **Duplicate terminal operations:** Strict idempotent no-ops returning current terminal status without modifying aggregate counters.
  - **Connection drop / ambiguous commit outcome:** Abort immediately without automatic retry (`503 LLM_UNAVAILABLE`); never silently create a duplicate reservation or re-run an external LLM request. If a post-LLM settlement fails after an unknown commit/connection loss, `'dispatched'` expires safely under TTL reconciliation (`expired_dispatched_conservative`).

---

## 4. Conservative Local Application Reservation Bound (`14` Messages, `27,680` Ceiling)

### 4.1 Consistent 6-Turn (12 History Messages -> 14 Total Messages) Definition
Across `Settings`, `ConversationRepository`, `prompts.py`, `UsageQuotaRepository`, and tests:
- **`llm_max_history_turns = 6`** means **6 complete user/assistant turns = up to `12` prior history messages (`2 * 6`)**.
- History loading queries `ORDER BY seq DESC LIMIT 12`, reverses to `ASC`, and trims cleanly to `<= 12` messages and `<= 4,096` UTF-8 bytes; `prompts.py` enforces `<= 12` history messages plus `1` system + `1` current user message = **`MAX_MESSAGES = 14`**.

### 4.2 Conservative Local Application Reservation Bound (`§4.2`)
For serialized `messages` (`tools=[]`, `n=1`, `max_tokens=1,024`, no `name` fields):
- **Explicit Scope of Local Bounds:** Under stated byte-level BPE assumptions (`o200k_base`/`cl100k_base`, `disallowed_special=()`), enforcing post-escaping UTF-8 byte limits strictly constrains **text content tokens** ($\text{tokens}_{\text{BPE}}(s) \le \text{bytes}_{\text{UTF-8}}(s)$). However, **`TOKENS_PER_MESSAGE = 4` (per-message role/boundary wrappers) and `REPLY_PRIMING_TOKENS = 8` are conservative local application estimates — NOT a guaranteed OpenAI serialization contract.**

| Local Request Component | Enforced Runtime Ceiling | Local Estimate / Bound Basis | Allowance (Tokens) |
|-------------------------|--------------------------|------------------------------|--------------------|
| **1. System prompt text** | `MAX_SYSTEM_PROMPT_BYTES = 800` UTF-8 bytes | Byte-BPE text ceiling | `800` |
| **2. Wrapper tags & user prefix** | `MAX_WRAPPER_BYTES = 64` UTF-8 bytes | Byte-BPE text ceiling | `64` |
| **3. Escaped passage headers (`<= 8`)** | `context_k = 8` x (`48 B` tags + `48 B` `source` + `48 B` `location`) | `8 * 144 = 1,152` byte-BPE ceiling | `1,152` |
| **4. Message framing & reply priming** | `MAX_MESSAGES = 14` (`1` sys + `12` hist + `1` user) | Local estimate: `14 * 4 + 8` *(non-contractual)* | `64` |
| **Template & Framing Allowance (`#1`–`#4`)** | Derived strictly from named values above | `800 + 64 + 1,152 + 64` | **`2,080`** |
| **5. User question (`question`)** | `<= 2,000` chars **AND** `<= 4,096` UTF-8 bytes (`422` above) | Cached `tiktoken` or UTF-8 bytes | `<= 4,096` |
| **6. Conversation history (`history`)** | `<= 12` messages (`6` Q&A turns) **AND** `<= 4,096` UTF-8 bytes | Cached `tiktoken` or UTF-8 bytes | `<= 4,096` |
| **7. Escaped evidence context** | **Post-escaping** `<= 16,384` UTF-8 bytes (`llm_max_context_bytes`) | Offline UTF-8 byte ceiling | `16,384` |
| **8. Completion parameter** | `settings.llm_max_tokens = 1,024` | `ChatOpenAI(max_tokens=1024)` parameter | `1,024` |

- **Pre-Retrieval Application Reservation Formula:**
  $$\text{reserve\_tokens} = 2080 + \text{content\_bound}(\text{question}) + \text{content\_bound}(\text{history}) + 16384 + 1024$$
  - **Maximum pre-retrieval reservation (`4,096 B` question + `4,096 B` 12-message history):**
    $$2{,}080 + 4{,}096 + 4{,}096 + 16{,}384 + 1{,}024 = \mathbf{27{,}680\text{ tokens}}$$
  - **First-turn example (`100 B` question, `0` history):**
    $$2{,}080 + 100 + 0 + 16{,}384 + 1{,}024 = \mathbf{19{,}588\text{ tokens}}$$
  - **Pre-dispatch tightening formula (`mark_dispatched`):** `tight_reserve_tokens = sum(content_bound(m["content"]) + 4 for m in messages) + 8 + llm_max_tokens` (e.g., `2` messages totaling `2,300 B`: `2,300 + 16 + 1,024 = 3,340` tokens), gated fail-closed (`tight_reserve_tokens <= old_reserved`).
- **Missing Provider Usage Fallback:** When `usage` is omitted (`usage is None`), settlement uses the conservative local estimate `sum(content_bound(m["content"]) + 4 for m in messages) + 8 + max(1, completion_bound)`, logs `provider_usage_missing=True`, and clearly marks this charge as an application-side fallback estimate rather than verified provider billing.

---

## 5. Conversation Snapshot Concurrency, API Contract & Security (Retained)

- **`snapshot_max_seq` (`RagState`, `ChatResultDTO`, structlog, `ChatResponse.snapshot_max_seq`):** Step 1 captures `0` or committed `MAX(seq)`. Concurrent `POST /chat` turns on the same `conversation_id` do not hold DB locks across LLM calls and may share the same committed `snapshot_max_seq`, while Step 7 `SELECT ... FROM conversations ... FOR UPDATE` assigns monotonic atomic `(seq+1, seq+2)` pairs (`ORDER BY seq ASC`).
- **API Contract (`src/documind/api/chat.py`, `/search` untouched):**
  - `POST /api/v1/workspaces/{workspace_id}/chat`: Accepts `{question, conversation_id?}` + optional `Idempotency-Key` HTTP header (`1..128` printable chars); returns `{conversation_id, message_id, answer, insufficient_evidence, citations[], warnings[], degraded_branches[], snapshot_max_seq, prompt_version, pipeline_version, latency_ms}` (or `404` / `409 Conflict` / `422` / `429 + Retry-After` / `503`).
  - `GET /api/v1/workspaces/{workspace_id}/conversations` & `/{conversation_id}`: `ORDER BY seq ASC`, `(workspace_id, current_user.id)` scoped (`404` cross-tenant/cross-user).

### 5.1 Leased HTTP-Level Idempotency, Crash Recovery & Retention (`http_idempotency_keys`)

#### 5.1.1 Intentional UTC `usage_date` Scope (API Contract Decision)
- **Intentional Daily Scope:** `http_idempotency_keys` scopes uniqueness to `(user_id, workspace_id, operation, usage_date, idempotency_key)` where `operation = 'chat'` and `usage_date` is the UTC calendar date captured at request start.
- **API Contract Semantics:** Reusing the same `Idempotency-Key` within the **same UTC calendar date** guarantees idempotent deduplication/replay; reusing an `Idempotency-Key` on a **different UTC calendar date** is intentionally treated as a **separate idempotency scope** (permitting a new reservation and turn cleanly aligned with daily `token_reservations` partitioning and bounded DB retention). Clients must generate a fresh UUID `Idempotency-Key` per logical chat submission rather than pinning keys across days.

#### 5.1.2 Lease Ownership, Recovery State Machine & Fence Guarantees
```
                        clean pre-commit error (422/429/503) by owning (lease_token, lease_generation)
                      ┌──────────────────────────────────────────────────► [ failed ] (terminal)
                      │
  [NEW] ──► ( in_progress ) ──┬──► Step 7 CAS proves (lease_token, lease_generation, lease_expires_at > now())
            [lease_token,     │                                          ► [ completed ] (cached 200 JSON)
             lease_gen = 1,   │
             30s pre-dispatch │   lease_expires_at <= now() (recovered by background reaper OR incoming duplicate)
             -> 95s dispatch, └──► CAS sets status='abandoned', lease_generation++, new lease_token
             max 120s total]                                             ► [ abandoned ] (terminal; NEVER
                                                                            re-dispatches second LLM call!)
```
- **Lease Ownership, Hard 120s Lifetime Cap & Compare-And-Set Transitions:**
  - Every new HTTP claim sets `lease_token = uuid4()`, `lease_generation = 1`, `lease_expires_at = now() + 30s`, `dispatch_started = FALSE`, `reservation_id = NULL`, and links `reservation_id` immediately in Step 2 as soon as `reserve_quota` commits.
  - **Pre-Dispatch Heartbeat Protocol (Starts Immediately After Step 0 Claim Acquisition):**
    - **Full Pre-Dispatch Scope (`Steps 1–3`):** Starts immediately after Step 0 successfully acquires an `'in_progress'` claim—**before** Step 1 history loading (`ORDER BY seq DESC LIMIT 12`), Step 2 rate-limit + `reserve_quota` + `reservation_id` linking CAS, and Step 3 retrieval, prompt assembly, and LLM semaphore wait—all wrapped in one cancellation-safe `try/except/finally` block.
    - **Cadence, Rolling Lease & Hard 120s Cap:** Scoped `asyncio.Task` ticks every **`10s`** (`http_heartbeat_interval_seconds = 10.0`), extending the `30s` rolling lease via `lease_expires_at = LEAST(now() + interval '30 seconds', created_at + interval '120 seconds')` strictly gated by ownership CAS:
      `WHERE id = :id AND status = 'in_progress' AND dispatch_started = FALSE AND lease_token = :tok AND lease_generation = :gen AND lease_expires_at > now() AND created_at + interval '120 seconds' > now()`.
    - **Immediate Reservation Linking (`Step 2`):** Immediately upon `reserve_quota` return, executes `UPDATE http_idempotency_keys SET reservation_id = :rid, updated_at = now() WHERE id = :hk_id AND status = 'in_progress' AND dispatch_started = FALSE AND lease_token = :tok AND lease_generation = :gen AND lease_expires_at > now()`. If `0` rows match (claim lost during Step 1/2), immediately calls `release_reservation(:rid, actual_tokens=0)`, stops heartbeat, never reclaims the key, and aborts `409`/`503` before Step 3.
    - **Lease Loss & Cancellation-Safe Cleanup (`Steps 1–3`):** If heartbeat renewal updates `0` rows (external fence or `120s` cap reached), it fires a cancellation signal aborting history loading, quota reservation, retrieval, prompt assembly, or semaphore waiting **before** Step 4 (`mark_dispatched`), calls `release_reservation` on any created `'reserved'` hold (`actual_tokens = 0`), **never reclaims the same `Idempotency-Key`**, never dispatches, and exits `409`/`503`. On any failure in Step 1 (`404`/read error), Step 2 (`429`/quota error), Step 3 (retrieval error), client disconnect (`CancelledError`), or FastAPI lifespan shutdown, shielded `finally` stops & awaits the heartbeat task (zero orphaned tasks), releases any un-dispatched `'reserved'` hold (`0` billed), and CAS-marks still-owned `'in_progress'` claims `'failed'` (`no_evidence_reply` instead stops heartbeat cleanly upon exiting Step 3, releases `'reserved'` quota, and proceeds to Step 7 ownership proof).
  - **Capped Dispatch Transition & Completion Safety Budget (`llm_completion_safety_seconds`):**
    - Explicit configurable **`llm_completion_safety_seconds`** (default **`15.0s`** in `Settings`) reserves post-provider processing time exclusively for: (1) provider response handling, (2) citation validation & strict fallback (`validate_citations`), (3) quota settlement (`Step 6`), and (4) Step 7 atomic conversation + `http_idempotency_keys` completion persistence. `Settings` startup checks require `http_dispatch_lease_seconds >= llm_timeout_seconds + llm_completion_safety_seconds` and `dispatch_ttl >= llm_timeout_seconds + llm_completion_safety_seconds`.
    - Step 4 computes `new_lease = LEAST(now() + make_interval(secs => :http_dispatch_lease_seconds), created_at + interval '120 seconds')` (default `95s`, capped strictly at `created_at + 120s`) directly in SQL and **fails closed before setting `dispatch_started = TRUE`** (`0` rows updated -> releases `'reserved'` hold, zero LLM call) unless `(new_lease - now()) >= (llm_timeout_seconds + llm_completion_safety_seconds)` (e.g., `20s + 15s = 35s` required remaining window; claims aged `90s` or `115s` fail closed cleanly with `0` provider calls). Inside `mark_dispatched`, keyed claims also abort `'reserved' -> 'released'` (`actual_tokens = 0`, `503`) if remaining HTTP lease `<= llm_completion_safety_seconds`.
    - **Clamped Provider Timeout Preserving Completion Budget:** Step 5 clamps provider timeout using both deadlines while preserving the full completion budget:
      `effective_llm_timeout = min(llm_timeout_seconds, reservation_ttl_remaining - llm_completion_safety_seconds, http_lease_remaining - llm_completion_safety_seconds)` (if `<= 0` before dispatch, settles conservatively and fails `503` without calling the external provider).
    - **Overrun Behavior (`lease_expires_at <= now()` During Completion):** The **`120s` absolute claim lifetime (`created_at + 120s`) is NEVER extended** to rescue overrun completion processing. Because Step 6 settles quota before Step 7, actual provider usage and overages are still reconciled accurately into `token_reservations` & `daily_token_usage.used_tokens`. When Step 7 runs its ownership CAS (`WHERE id = :hk_id AND status = 'in_progress' AND lease_token = :tok AND lease_generation = :gen AND lease_expires_at > now() RETURNING id`), `0` rows match -> the **entire Step 7 transaction rolls back (ZERO messages persisted)**, any still-`'in_progress'` expired claim is CAS-fenced to `'abandoned'`, stale caller rejects with `409`/`503`, and **no second LLM call is ever permitted for the same `Idempotency-Key`**.
- **Abandoned Claim Recovery & Race Safety (No Second LLM Execution):**
  - Startup/periodic sweep (`reconcile_abandoned_http_claims`) and any incoming duplicate request observing `status = 'in_progress' AND lease_expires_at <= now()` run an atomic fence CAS (`UPDATE http_idempotency_keys SET status = 'abandoned', lease_generation = lease_generation + 1, lease_token = gen_random_uuid(), updated_at = now() WHERE id = :id AND status = 'in_progress' AND lease_expires_at <= now() RETURNING id, reservation_id, dispatch_started`) and reconcile any linked `reservation_id` (`release_reservation` when `dispatch_started = FALSE` on `'reserved'`, or `reconcile_expired()` when `dispatch_started = TRUE` so dispatched holds expire conservatively).
  - **Lease expiry NEVER permits a second LLM invocation on the same key** (regardless of whether `dispatch_started` is `TRUE` or `FALSE`, and critically protecting in-flight calls where `dispatch_started = TRUE`). Any client request on `'abandoned'` or `'failed'` receives **`409 Conflict`** (`IDEMPOTENCY_CLAIM_ABANDONED` / `RESERVATION_NOT_REUSABLE`) and must use a fresh `Idempotency-Key`.
- **Canonical Input Fingerprinting & Concurrent Requests (`409 Conflict`):** Computes `request_fingerprint = SHA-256(canonical_json({"workspace_id": ..., "conversation_id": ..., "question": normalized_question}))`. Fingerprint mismatch returns **`409 Conflict`** (`IDEMPOTENCY_KEY_CONFLICT`). Active unexpired `'in_progress'` duplicate returns **`409 Conflict`** (`IDEMPOTENCY_IN_PROGRESS`). Completed replay returns stored `200 ChatResponse` across any worker with zero new reservations/LLM calls/messages. (Unkeyed requests use ephemeral `uuid4()` reservation keys; existing DB `40P01`/`40001` retry preservation of `reserve_idempotency_key` remains intact.)

#### 5.1.3 Record Retention (`expires_at`) & Concurrency-Safe Cleanup
- **Separate Timestamps:** `lease_expires_at` (`30s`–`120s`) controls **active worker lease expiry only**; `expires_at` (`retention`) controls **record purge eligibility**: `expires_at = (usage_date + interval '1 day' + interval '1 hour') AT TIME ZONE 'UTC'` (`~25h` max, ensuring cached `200` replies and `'failed'`/`'abandoned'` non-reuse fences remain active throughout their entire UTC `usage_date` scope + 1h safety buffer!).
- **Safe Concurrent Cleanup (CTE + `DELETE ... USING` With Outer Predicate Recheck):** Periodic cleanup deletes ONLY expired terminal rows in bounded batches using valid PostgreSQL CTE locking + target predicate recheck:
  ```sql
  WITH doomed AS (
      SELECT id
      FROM http_idempotency_keys
      WHERE expires_at <= now()
        AND status IN ('completed', 'failed', 'abandoned')
      ORDER BY expires_at ASC, id ASC
      LIMIT :batch_size
      FOR UPDATE SKIP LOCKED
  )
  DELETE FROM http_idempotency_keys AS target
  USING doomed
  WHERE target.id = doomed.id
    AND target.expires_at <= now()
    AND target.status IN ('completed', 'failed', 'abandoned');
  ```
  Active `'in_progress'` claims are never targeted, and `FOR UPDATE SKIP LOCKED` + the outer `DELETE` recheck prevent concurrent cleanup races against workers committing Step 7 completion or overlapping cleanup batches.

### 5.2 Citation Guarantees & Prompt-Injection Defenses (Retained From Revision 2)

---

## 6. Final Consistency Audit & Migration `0005` Specification

### 6.1 Aggregate Invariants & UTC Rollover
- Across all transitions (`reserve`, idempotent duplicate-key replays, `mark_dispatched` pass/shrink/tight-abort/quota-reject, `release`, `settle`, `reconcile_expired` on `'reserved'` and `'dispatched'`, idempotent terminal repeats, concurrent in-flight completions, and overage deltas):
  - `daily_token_usage.reserved_tokens == SUM(reserved_tokens WHERE status IN ('reserved', 'dispatched'))`
  - `daily_token_usage.used_tokens == SUM(COALESCE(actual_tokens, 0) WHERE status = 'settled')`
- Note on exact dispatch-time arithmetic: because `daily_token_usage.reserved_tokens` includes the current `'reserved'` row (`old_reserved`), subtracting `old_reserved` (`other_reserved = reserved_tokens - old_reserved`) before adding `tight_reserve_tokens` avoids double-counting and keeps `reserved_tokens == SUM(...)` exact on both approval (`other_reserved + tight_reserve_tokens`) and dispatch rejection (`reserved_tokens - old_reserved`).
- Because already-dispatched or concurrent in-flight dispatches settle in full, `used_tokens` may legitimately exceed `daily_token_cap` while both aggregate invariants remain exact; once `used_tokens >= daily_token_cap`, subsequent `reserve_quota` admissions AND queued pre-dispatch `mark_dispatched` transitions reject (`429 QUOTA_EXCEEDED`).
- `usage_date` pinned on `token_reservations` at `reserve` (`UTC`), preventing midnight rollover bugs.
- All trigger assertions (`enforce_token_reservation_transition`), CAS updates (`WHERE reservation_id = :rid AND status = :expected_status`), and `daily_token_usage` aggregate updates run inside canonical `daily_token_usage FOR UPDATE -> token_reservations FOR UPDATE` transactions (`§3.5`), guaranteeing sequential per-bucket serialization with zero lock-order inversions.

### 6.2 Proposed Migration `0005_chat_rate_limits_and_quotas.py` (`0004 -> 0005`)

> [!IMPORTANT]
> **Proposed specification only** — no migration file created or executed. Dev DB remains at offline head `0004 (head)`.

1. **`chat_rate_limits`:** `(user_id, window_start)` PK, `request_count >= 0`, `ix_chat_rate_limits_window`.
2. **`daily_token_usage`:** `(user_id, usage_date)` PK, `used_tokens >= 0`, `reserved_tokens >= 0`.
3. **`token_reservations`:** `reservation_id` PK, `user_id`, `usage_date`, `idempotency_key` (`TEXT NOT NULL`, `CHECK (length(trim(idempotency_key)) > 0)`), `reserved_tokens > 0`, `actual_tokens`, `status IN ('reserved', 'dispatched', 'settled', 'released')`, `created_at`, `dispatched_at`, `expires_at`, `resolved_at`, `resolution_reason`; `uq_token_reservations_user_date_idempotency`: `UNIQUE (user_id, usage_date, idempotency_key)`; FK `(user_id, usage_date) -> daily_token_usage`; partial active-hold indexes (`WHERE status IN ('reserved', 'dispatched')`); single-row `CHECK` constraints (`ck_token_reservations_dispatched_ts`, `ck_token_reservations_no_release_after_dispatch`, `ck_token_reservations_terminal_resolved`) **plus** PostgreSQL `BEFORE UPDATE` trigger `trg_token_reservations_enforce_transition` (also enforces `idempotency_key` immutability).
4. **Create table `http_idempotency_keys` (Leased Cross-Worker `POST /chat` Idempotency):**
   - Columns: `id UUID PRIMARY KEY DEFAULT gen_random_uuid()`, `user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE`, `workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE`, `operation TEXT NOT NULL`, `usage_date DATE NOT NULL`, `idempotency_key TEXT NOT NULL`, `request_fingerprint TEXT NOT NULL`, `status TEXT NOT NULL`, `lease_token UUID NOT NULL DEFAULT gen_random_uuid()`, `lease_generation INTEGER NOT NULL DEFAULT 1`, `lease_expires_at TIMESTAMPTZ NOT NULL`, `dispatch_started BOOLEAN NOT NULL DEFAULT FALSE`, `reservation_id UUID NULL REFERENCES token_reservations(reservation_id) ON DELETE SET NULL`, `response_status INTEGER NULL`, `response_body JSONB NULL`, `created_at TIMESTAMPTZ NOT NULL DEFAULT now()`, `expires_at TIMESTAMPTZ NOT NULL`, `updated_at TIMESTAMPTZ NOT NULL DEFAULT now()`.
   - Constraints: `uq_http_idempotency_scope`: `UNIQUE (user_id, workspace_id, operation, usage_date, idempotency_key)`, `ck_http_idempotency_op`: `CHECK (operation IN ('chat'))`, `ck_http_idempotency_status`: `CHECK (status IN ('in_progress', 'completed', 'failed', 'abandoned'))`, `ck_http_idempotency_gen_pos`: `CHECK (lease_generation >= 1)`, `ck_http_idempotency_key_len`: `CHECK (length(trim(idempotency_key)) > 0 AND length(idempotency_key) <= 128)`, `ck_http_idempotency_completed_payload`: `CHECK (status != 'completed' OR (response_status = 200 AND response_body IS NOT NULL))`.
   - Indexes: `ix_http_idempotency_lease_active` on `(lease_expires_at) WHERE status = 'in_progress'` (abandoned claim recovery sweep) and `ix_http_idempotency_retention` on `(expires_at) WHERE status IN ('completed', 'failed', 'abandoned')` (safe terminal cleanup sweep).
5. **`messages` Safe 4-Step Migration (Zero Duplicate Index):** Nullable `seq`, `prompt_tokens`, `completion_tokens` -> `ROW_NUMBER() OVER (PARTITION BY conversation_id ORDER BY created_at ASC, id ASC)` backfill -> `NOT NULL`, `seq >= 1`, token checks, `uq_messages_conv_seq` (`UNIQUE (conversation_id, seq)` — **no duplicate `ix_messages_conv_seq`**).
6. **Reversible `downgrade()` (`0005 -> 0004`):** Drops trigger & trigger function -> drops `messages` constraints/columns -> drops `http_idempotency_keys` & indexes -> drops `token_reservations` & partial indexes -> drops `daily_token_usage` -> drops `chat_rate_limits` & index.

---

## 7. Complete Acceptance Tests & Implementation Slices (`0` failed, `0` skipped)

Tests verify implementation accounting rules and report observed model deltas cleanly; **no test or document claims that finite runs prove a universal provider billing ceiling**:

1. **Allowlisted Models, 14-Message Framing & Delta Reporting (`test_prompts.py`, `test_llm.py`, `test_settings.py`, `test_rate_limit_quota.py`):**
   - **Per-model reservation tests:** Exercise local reservation calculation (`<= 27,680` max bound across `14` messages = `1` sys + `12` hist + `1` user, `<= 4,096 B` question/history, `<= 16,384 B` post-escaping context, `1,024` completion) for **every** model in `_ALLOWLISTED_OPENAI_MODEL_ENCODINGS` (`gpt-4o-mini`, `gpt-4o`, `gpt-4.1-mini`, `gpt-4.1`, `gpt-4-turbo`), asserting production config rejects `fake`, non-allowlisted models, and default-disabled proxies.
   - **Estimated vs. reported prompt comparison:** Compares local estimated prompt tokens against provider `usage.prompt_tokens` and records observed difference (`provider_prompt_tokens - local_estimate`) without claiming a universal provider guarantee.
   - Adversarial Unicode (ZWJ/4-byte emojis -> `422` above `4,096 B`), `<`/`>` escaping saturation (`<= 16,384 B`), and `<= 12` history message consistency across repository & prompt builder.
2. **Overage Accounting, Canonical Lock Concurrency, Expiry & Fail-Closed Guards (`test_rate_limit_quota.py`):**
   - **Settlement-vs-Dispatch interleaving (Real PostgreSQL integration):** Concurrently execute `settle_reservation` (with overage) and `mark_dispatched` on sibling reservations under the same `(user_id, usage_date)` -> verify canonical lock serialization completes cleanly with **zero deadlocks (`40P01`)**, either admits cleanly within cap or rejects with `429 QUOTA_EXCEEDED`, **zero double charging / double release**, and exact aggregate invariants.
   - **Concurrent expiry reconciliation stress (Real PostgreSQL integration):** Concurrently invoke `reconcile_expired()` alongside live `reserve_quota`, `mark_dispatched`, `settle_reservation`, and `release_reservation` across active and expired reservations for the same `(user_id, usage_date)` -> assert **zero deadlocks**, **zero double-release/double-settle**, and exact `daily_token_usage` (`reserved_tokens == ActiveHolds`, `used_tokens == SettledSpend`).
   - **Reservation idempotency & strict `40P01`/`40001` retry tests (Real PostgreSQL integration):**
     - Repeated `reserve_quota` with same `(user_id, usage_date, idempotency_key)`: returns existing `'reserved'` row without creating a second reservation or re-incrementing `reserved_tokens`; when existing row is already `'dispatched'`, `'settled'`, or `'released'`, returns existing terminal/progressed state without silently creating a replacement reservation and caller blocks duplicate LLM dispatch.
     - Concurrent duplicate `reserve_quota` requests (`asyncio.gather`) using the same `idempotency_key`: serialize under `daily_token_usage FOR UPDATE`, persist exactly `1` reservation row, increment `reserved_tokens` once, and preserve aggregate invariants.
     - Confirmed `40P01` / `40001` rollback retry: fault-injected explicit PostgreSQL SQLSTATE `40P01` and `40001` rollbacks on `reserve_quota` (preserving pre-generated `idempotency_key` and fixed `usage_date`) and on `settle_reservation` succeed on retry with `1` reservation row and **`== 1`** external LLM call.
     - Ambiguous commit / connection-loss handling: simulated connection/socket/commit-timeout failure on `reserve_quota` and `settle_reservation` **does NOT automatically retry** and does not create duplicate reservations (`503 LLM_UNAVAILABLE`); verify exact `daily_token_usage` (`reserved_tokens == ActiveHolds`, `used_tokens == SettledSpend`) across all scenarios.
   - **Bounded retry edge cases:** Missing reservation row, missing parent row handling, and duplicate terminal calls remain no-ops / fail cleanly without touching counters.
   - **Concurrent reserve + first-request overage blocks second request at `mark_dispatched`:**
     1. Two requests (`R1`, `R2`) both pass `reserve_quota` while daily quota headroom exists.
     2. `R1` dispatches first and completes with an overage exhausting `daily_token_cap`.
     3. `R2` attempts `mark_dispatched` after `R1`'s overage -> `R2` is **rejected at `mark_dispatched` with `429 QUOTA_EXCEEDED` (+ `Retry-After`)**.
     4. Verify `R2`'s reservation transitions `'reserved' -> 'released'` **exactly once** (including subsequent `finally` idempotent no-op), **zero external provider call occurs for `R2`**, and both `daily_token_usage.reserved_tokens == SUM(reserved_tokens WHERE status IN ('reserved', 'dispatched'))` and `used_tokens == SUM(settled.actual_tokens)` remain exact.
   - **Concurrent `mark_dispatched` serialization:** Simultaneous `mark_dispatched` calls for the same `(user_id, usage_date)` serialize cleanly under PostgreSQL row locks (`daily_token_usage FOR UPDATE -> token_reservations FOR UPDATE`), allowing dispatches only within available cap and rejecting excess cleanly (`429 QUOTA_EXCEEDED`).
   - **Single-request overage > reservation:** Simulated provider returning `actual_tokens > row.reserved_tokens` charges **full** `actual_tokens` in `used_tokens`, logs `quota_reservation_overage`, and blocks subsequent admissions/dispatches (`429 QUOTA_EXCEEDED`) while quota remains exhausted.
   - **Post-expiry conservative overage reconciliation:** Reservation conservatively settled on timeout/crash (`expired_dispatched_conservative` at `reserved_tokens`), followed by late provider response reporting `actual_tokens > settled.actual_tokens` -> positive delta (`actual_tokens - OLD.actual_tokens`) added monotonically to both `token_reservations.actual_tokens` and `daily_token_usage.used_tokens`, preserving exact `used_tokens == SUM(settled.actual_tokens)` while still rejecting stale response delivery (`503`).
   - **No double-counting:** Concurrent & repeated `settle` / `release` / `reconcile_expired` on the same `reservation_id` charge/release at most once and stay idempotent.
   - **Missing provider usage fallback:** `FakeLLM(usage=(None, None, None))` settles conservative complete-request estimate (`provider_usage_missing=True`, explicitly labelled estimate).
   - **Fail-closed `mark_dispatched` & PG trigger immutability:** Equal, smaller, and larger `tight_reserve_tokens` (`> old_reserved` aborts & releases pre-dispatch cleanly with `503`); direct SQL and app attempts to revert `'settled'`/`'released'` fail; UTC rollover and crash expiry (`'reserved' -> 'released'`, `'dispatched' -> 'settled'`) verified.
   - **Expired reservation replay & dispatch-expiry checks (Real PostgreSQL integration):**
     - Replay of expired `'reserved'` reservation (`expires_at <= now()`) in `reserve_quota`: atomically transitions `'reserved' -> 'released'` (`actual_tokens = 0`), decrements `daily_token_usage.reserved_tokens` once, never returns the expired hold as active, does not silently create a replacement reservation, and requires a new logical request key.
     - `mark_dispatched` invoked after TTL expiry (`expires_at <= now()`): releases `'reserved' -> 'released'` (`actual_tokens = 0`), decrements aggregate once, rejects dispatch cleanly (`503`), and asserts **zero external provider calls**.
     - Exact aggregate invariants (`daily_token_usage.reserved_tokens == ActiveHolds`, `used_tokens == SettledSpend`) verified after every scenario.
   - **HTTP `Idempotency-Key` lease recovery, retention & cross-worker suite (`test_chat_rag.py`, `test_http_idempotency_lease.py` against real PG):**
     - Same `Idempotency-Key` retried across two separate FastAPI app instances/workers sharing PostgreSQL (`app1`, `app2`): second worker returns identical cached `200 ChatResponse` cleanly without new reservation, second LLM call (`call_count == 1`), or duplicate messages.
     - Concurrent duplicate HTTP `POST /chat` requests (`asyncio.gather`) sharing the same `Idempotency-Key`: `1` reservation created, LLM called once (`call_count == 1`), `1` `(user + assistant)` turn persisted, concurrent duplicate receives `409 Conflict`.
     - Same `Idempotency-Key` reused with different `question` or different `conversation_id`: rejected with **`409 Conflict`**, zero new reservations, zero LLM calls, zero messages persisted.
     - Replay after successful completion: returns cached `200` with `0` extra reservations, `0` extra LLM invocations, `0` duplicate conversation messages, and exact quota aggregate invariants.
     - **Process-crash recovery (pre-dispatch & post-dispatch `dispatch_started=True`):** Worker 1 crashes/stalls leaving `'in_progress'` claim -> `lease_expires_at` passes -> recovery worker fences `'in_progress' -> 'abandoned'` (`lease_generation++`, rotated `lease_token`) and reconciles linked `token_reservations`; subsequent HTTP retry with same `Idempotency-Key` receives `409 Conflict` with **zero** duplicate LLM execution.
     - **Claim-age boundary checks (`25s`, `30s`, `60s`, `85s`/`90s`, `115s`):** With `llm_timeout_seconds = 20s`, `llm_completion_safety_seconds = 15s` (`35s` required dispatch window), `http_dispatch_lease_seconds = 95s`, `max_claim_lifetime = 120s`:
       - Age `25s` -> `LEAST(now()+95s, created_at+120s) == created_at+120s` (`95s` remaining `>= 35s`): dispatch succeeds, LLM timeout bounded `min(20s, res_rem-15s, lease_rem-15s)`.
       - Age `30s` -> unrenewed `lease_expires_at <= now()` rejects (`0` rows, zero LLM calls); heartbeat-renewed passes (`90s` remaining `>= 35s`, `lease_expires_at == created_at+120s`).
       - Age `60s` (heartbeat-renewed) -> passes (`60s` remaining `>= 35s`, `lease_expires_at == created_at+120s`).
       - Age `85s` (`35s` left `>= 35s`) passes while `90s` (`30s` left `< 35s`) **fails closed before `dispatch_started=TRUE`** because remaining lease cannot cover `llm_timeout_seconds + llm_completion_safety_seconds` (`0` LLM calls, `'reserved'` hold released cleanly).
       - Age `115s` -> `LEAST(...)` yields only `5s` remaining (`< 35s` required window): dispatch CAS **rejects dispatch cleanly**, stops before LLM (`0` provider calls), releases `'reserved'` quota hold cleanly.
     - **Immediate pre-dispatch heartbeat (slow history & slow quota reservation across `30s` boundary) (`test_http_idempotency_lease.py` against real PG):**
       - **Slow history read (`> 30s`):** Step 1 history query crosses the initial `30s` HTTP lease boundary while Step 0's `10s` heartbeat keeps the claim alive (`<= 120s` cap), then Step 2 `reserve_quota` + immediate `reservation_id` linking CAS succeed and turn completes (`call_count == 1`).
       - **Slow quota reservation (`> 30s`):** Step 2 `reserve_quota` stalls past the initial `30s` HTTP lease boundary under real PG contention while heartbeat keeps the claim alive, links `reservation_id` immediately upon commit, and proceeds cleanly.
       - **Lease loss & cancellation/shutdown cleanup across Steps 1–3:** Fenced lease or `120s` cap hit during history read, quota reservation, retrieval, prompt assembly, or semaphore wait immediately cancels pre-dispatch work, stops before `mark_dispatched` (`0` LLM calls), releases any still-`'reserved'` hold (`actual_tokens = 0`), never reclaims the same `Idempotency-Key`, and cleanly handles history/quota/retrieval failures, `CancelledError`, and FastAPI lifespan shutdown with zero orphaned tasks.
     - **Provider completion budget boundary tests (just inside & just outside lease window) (`test_http_idempotency_lease.py` against real PG):**
       - **Completion just inside window:** Provider returns near clamped timeout (`effective_llm_timeout`); response handling, `validate_citations`, Step 6 quota settlement, and Step 7 atomic commit finish inside `llm_completion_safety_seconds` (`lease_expires_at > now()`) -> commits both messages + `'completed'` replay cleanly (`200`), reservation `'settled'`.
       - **Completion just outside window:** Provider returns near `effective_llm_timeout`, then post-provider Step 5/6/7 processing overruns `lease_expires_at` (`<= now()` or `120s` lifetime reached) -> `120s` ceiling is NEVER extended, Step 6 still reconciles actual provider usage & overages accurately in `token_reservations`/`daily_token_usage`, Step 7 ownership CAS matches `0` rows and rolls back **zero messages**, claim is fenced `'abandoned'`, stale request returns `409`/`503`, and retry with same key returns `409` with **zero** second LLM calls.
     - **Concurrent CTE cleanup, overlapping batches & completion race (`test_http_idempotency_lease.py`):** Multiple concurrent cleanup workers (`asyncio.gather`) running overlapping batches (`batch_size = 5` on `20` retention-expired terminal rows) via `WITH doomed AS (... FOR UPDATE SKIP LOCKED) DELETE ... USING` delete disjoint rows with zero deadlocks and `0` rows remaining; concurrent cleanup racing against Step 7 completion never deletes active `'in_progress'` rows.
     - **Stale-worker completion rejection & UTC date scope:** Original Worker 1 wakes after lease expiry / fencing with an LLM result and runs Step 7 -> ownership CAS (`WHERE status='in_progress' AND lease_token=:tok AND lease_generation=:gen AND lease_expires_at > now()`) returns `0` rows -> **entire Step 7 transaction rolls back**, **zero messages persisted**, and row remains `'abandoned'`; reuse on a different UTC `usage_date` yields a distinct idempotency scope.
     - Assert exact quota aggregate invariants (`daily_token_usage.reserved_tokens == ActiveHolds`, `used_tokens == SettledSpend`) across every scenario.
3. **Migration `0005`, Atomic Persistence, Snapshot Concurrency & Security (`test_migrations_and_quota.py`, `test_chat_rag.py`, `test_citations.py`, `test_rag_graph.py`):**
   - `0004 -> 0005` `ROW_NUMBER()` backfill with tied timestamps + `downgrade -> upgrade`; atomic `(user + assistant)` persistence with zero orphans; concurrent `POST /chat` returning `snapshot_max_seq` and monotonic `seq = 1..6`; multi-worker PG `429 RATE_LIMITED`; 6-class prompt injection; citation integrity + strict fallback; deleted-doc exclusion; cross-tenant `404`.
4. **Implementation Slices (`6.1`–`6.4`) & Expected Files:**
   - **New files:** `migrations/versions/0005_chat_rate_limits_and_quotas.py` *(pending approval)*, `src/documind/rag/{__init__,state,prompts,citations,llm,graph}.py`, `src/documind/services/chat_service.py`, `src/documind/api/chat.py`, `docs/adr/007-langgraph-and-rag-generation-decisions.md`, unit/integration suites (`test_prompts.py`, `test_citations.py`, `test_llm.py`, `test_rag_graph.py`, `test_rate_limit_quota.py`, `test_http_idempotency_lease.py`, `test_migrations_and_quota.py`, `test_chat_rag.py`).
   - **Modified files:** `pyproject.toml`, `uv.lock`, `requirements.lock`, `requirements-dev.lock`, `.env.example`, `docker-compose.yml`, `src/documind/core/{errors,settings}.py`, `src/documind/storage/{models,repositories}.py`, `src/documind/domain/{models,fakes}.py`, `src/documind/api/{schemas,app}.py`, `tests/unit/{test_settings,test_fakes}.py`, `tests/integration/conftest.py`.
   - **Slice 6.1:** `langgraph` lockfiles, Phase 6 `settings.py` (byte/14-msg caps, allowlist, proxy block, TTLs, `llm_completion_safety_seconds`, `http_heartbeat_interval_seconds`, `http_*_lease_seconds` & startup budget validation), `QuotaExceededError` + `Retry-After` handler, DTOs, `FakeLLM`, ADR-007, Migration `0005` (`token_reservations`, `http_idempotency_keys`, `messages.seq`) + ORM models.
   - **Slice 6.2:** `rag/prompts.py` (`<= 14` msgs, `<= 16,384 B` post-escaping context, template caps), `rag/citations.py`, `rag/llm.py` (`OpenAILLM` + `build_llm`).
   - **Slice 6.3:** `rag/state.py`, `rag/graph.py`, `ConversationRepository` (`seq`, `<= 12` history, `snapshot_max_seq`), `UsageQuotaRepository` (4-state FSM, fail-closed `mark_dispatched`, overage deltas), `HttpIdempotencyRepository` (leased claims, CAS renewal/fencing, safe `SKIP LOCKED` cleanup), `ChatService`.
   - **Slice 6.4:** `api/chat.py` (`Idempotency-Key` header + `409 Conflict` / replay), `schemas.py`, `app.py` (startup reconcilers + `Retry-After`), `docker-compose.yml`, E2E suites, full `pytest` (`0` failed/skipped), `ruff`, `mypy --strict`, `pip-audit`, `gitleaks`, live Docker `/chat` E2E PASS (`0005`).
