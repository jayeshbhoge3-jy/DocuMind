# ADR-007: Phase 6 LangGraph Orchestration and RAG Generation Decisions

- **Status:** Accepted (Phase 6 Revision 14 baseline; Slice 6.1 implemented, Slices 6.2–6.4 staged)
- **Date:** 2026-12-02
- **Context:** Phase 6 introduces multi-turn conversation storage, grounded RAG generation via LangGraph behind the domain `LLM` port (`FakeLLM` default offline, `OpenAILLM` behind allowlist/proxy guards), PostgreSQL-backed rate limiting, atomic quota reservation/admission control, and leased cross-worker HTTP idempotency without introducing Redis or external locking services.

## Decisions

1. **Scope, Latency, and Port Separation:**
   - Phase 6 delivers non-streaming JSON `POST /api/v1/workspaces/{workspace_id}/chat`, `GET /api/v1/workspaces/{workspace_id}/conversations`, and `GET /api/v1/workspaces/{workspace_id}/conversations/{conversation_id}`. SSE streaming (`/chat/stream`) and optional query rewriting (`FR-08`) remain deferred to Phase 7.
   - `documind.domain.ports.LLM` defines the framework-independent contract (`stream`, `complete`, and `complete_with_usage`), keeping backward compatibility with Phase 0–5 `LLM.complete(...) -> str` while exposing structured `LLMCompletionDTO` / `LLMUsageDTO` token telemetry.
   - Zero tools (`tools=[]`, `n=1`) are exposed to the generation model. `LLM_STRICT_CITATIONS=true` enforces referential citation integrity with fail-safe fallback to `"I couldn't find this in your documents."` when non-refusal outputs lack valid `[n]` citations.

2. **Cost Protection, Allowlist, and Default-Disabled Proxy Policy:**
   - `LLM_PROVIDER="fake"` is the default in development, tests, and `.env.example` so offline execution never incurs unintended paid OpenAI API calls.
   - Startup validation in `environment="production"` rejects `LLM_PROVIDER="fake"`, rejects disabled rate/quota limits (`RATE_LIMIT_CHAT_PER_MIN <= 0` or `DAILY_TOKEN_CAP <= 0`), requires `LLM_ANSWER_MODEL` to be in `ALLOWLISTED_OPENAI_MODEL_ENCODINGS` (`gpt-4o-mini`, `gpt-4o`, `gpt-4.1-mini`, `gpt-4.1`, `gpt-4-turbo`), and disables custom `LLM_BASE_URL` proxies by default (`LLM_ALLOW_UNVERIFIED_PROXY_IN_PROD=false`).

3. **Application Admission Control (Guarantee A) vs. Actual Provider Usage (Guarantee B):**
   - **Guarantee A — Application Reservation and Dispatch Admission Control:** PostgreSQL enforces two-stage admission checks at `reserve_quota` (`used_tokens + reserved_tokens + new_reservation <= daily_token_cap`) and immediately before provider dispatch at `mark_dispatched` (rechecking fresh committed totals after potential concurrent overages and failing closed if `tight_reserve_tokens > old_reserved`, emitting `429 QUOTA_EXCEEDED` + `Retry-After` or `503`).
   - **Guarantee B — No Hard Application Billing Cap:** Actual provider usage is reconciled in full into `daily_token_usage.used_tokens`, including usage exceeding a reservation or pushing daily totals over `daily_token_cap` due to concurrent in-flight completions or provider tokenization differences. Local byte-bounded framing (`<= 14` messages = `1` system + `<= 12` history + `1` user, `<= 27,680` max local reserve) is a conservative admission estimate rather than a contractual provider billing cap; vendor-dashboard project spend caps are recommended as an independent safeguard.

4. **Canonical Lock Order, Reservation FSM, and Strict Ledger Retry Scope:**
   - All transactions touching `daily_token_usage` and `token_reservations` strictly acquire `daily_token_usage(user_id, usage_date) FOR UPDATE` first and `token_reservations` second (deterministic `ORDER BY reservation_id` when sweeping buckets), preventing ABBA deadlocks.
   - Migration `0005` enforces the four-state FSM (`reserved -> {dispatched, released}`, `dispatched -> settled`, `settled -> settled` monotonic non-decreasing `actual_tokens` only, `released -> released` immutable) via single-row `CHECK` constraints plus PostgreSQL `BEFORE UPDATE` trigger `trg_token_reservations_enforce_transition`.
   - Automatic retries in ledger transactions are restricted to confirmed PostgreSQL rollback SQLSTATE `40P01` or `40001` with a pre-generated stable `idempotency_key` (`UNIQUE (user_id, usage_date, idempotency_key)`), never on ambiguous commits, connection losses, or external LLM timeouts.

5. **Leased HTTP Idempotency (`120s` Cap) and Completion Safety Budget:**
   - `http_idempotency_keys` scopes keys intentionally to `(user_id, workspace_id, 'chat', usage_date, idempotency_key)` (UTC calendar date) with `lease_token`, monotonic `lease_generation`, and retention `expires_at = (usage_date + 1 day + 1 hour) UTC`.
   - A scoped `10s` pre-dispatch heartbeat starts immediately upon claim acquisition (covering Step 1 history read, Step 2 `reserve_quota` + immediate `reservation_id` linking, and Step 3 retrieval/prompt/semaphore wait), renewing the `30s` rolling lease up to a strict `created_at + 120s` hard ceiling and canceling cleanly on lease loss or errors without reclaiming the same key.
   - Explicit configurable `LLM_COMPLETION_SAFETY_SECONDS` (`15.0s` default) reserves post-provider processing time for response handling, citation validation, quota settlement, and atomic Step 7 persistence. Pre-dispatch lease handoff (`dispatch_started=TRUE`) fails closed unless `LEAST(now() + http_dispatch_lease_seconds, created_at + 120s) >= now() + llm_timeout_seconds + llm_completion_safety_seconds`, provider timeouts are clamped while preserving the full completion safety budget, Step 7 message commits require active claim ownership (`lease_expires_at > now()`), lease expiry never permits a second LLM invocation on the same key, and terminal cleanup uses bounded `WITH doomed AS (... FOR UPDATE SKIP LOCKED) DELETE ... USING`.
