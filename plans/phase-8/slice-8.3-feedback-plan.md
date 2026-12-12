# DocuMind — Phase 8, Slice 8.3: User Feedback System (PRD FR-13) Implementation Plan

- **Phase:** 8 — Observability & Evaluation
- **Slice:** 8.3 — User Feedback (FR-13)
- **Status:** Proposed (Plan Only — Awaiting Approval)
- **Target Schema Baseline:** Alembic `0005` (`0002_core_schema.py` through `0005_chat_rate_limits_and_quotas.py`)
- **Zero-Cost Constraint:** PostgreSQL primary persistence + optional zero-cost Langfuse `create_score` (no paid services/APIs)

---

## 1. Current-State Audit

Inspection of the current repository confirms that core feedback persistence primitives already exist at the schema and ORM layers, while service, API, Langfuse scoring, and frontend feedback layers do not yet exist.

| Layer | Current State | Verified Implementation |
|---|---|---|
| **Database Schema** | `feedback` table exists from Migration `0002` with PK `id`, `message_id` FK (`CASCADE`), `user_id` FK (`CASCADE`), `rating` (`CHECK rating IN ('up', 'down')`), nullable `reason` (`Text`), `created_at` (`TIMESTAMPTZ DEFAULT now()`), and `UniqueConstraint("message_id", "user_id", name="uq_feedback_message_user")`. No `updated_at` column or `reason` length check constraint exists in `0002`. | [`migrations/versions/0002_core_schema.py`](../../migrations/versions/0002_core_schema.py#L265-L289) |
| **SQLAlchemy ORM** | `FeedbackModel` matches `0002` identically (`id`, `message_id`, `user_id`, `rating`, `reason`, `created_at`, `ck_feedback_rating`, `uq_feedback_message_user`). `MessageModel.trace_id` (`Text`, nullable) exists. | [`src/documind/storage/models.py`](../../src/documind/storage/models.py#L260-L324) |
| **Trace ID Persistence** | Both streaming (`ChatService.run_prepared_stream`) and non-streaming (`ChatService.chat`) generate one UUID4 `trace_id` per fresh turn and persist it in `messages.trace_id` via `ConversationRepository.persist_turn`. Legacy messages may have `trace_id = NULL`. | [`src/documind/services/chat_service.py`](../../src/documind/services/chat_service.py), [`src/documind/storage/conversation_repository.py`](../../src/documind/storage/conversation_repository.py#L273-L285) |
| **Repositories** | `ConversationRepository` handles tenant-scoped `load_snapshot`, `persist_turn`, `list_conversations`, and `get_conversation_detail` (`workspace_id` + `user_id` check + `404 NotFoundError`). No feedback repository or feedback hydration in `get_conversation_detail` exists yet. | [`src/documind/storage/conversation_repository.py`](../../src/documind/storage/conversation_repository.py#L115-L410) |
| **Domain DTOs** | `ConversationMessageDTO` exposes `id`, `conversation_id`, `seq`, `role`, `content`, `citations`, `prompt_tokens`, `completion_tokens`, `trace_id`, `prompt_version`, `pipeline_version`, `created_at`. No feedback DTO exists yet. | [`src/documind/domain/models.py`](../../src/documind/domain/models.py#L311-L327) |
| **Auth & Tenant Isolation** | `CurrentUser` validates the `httpOnly` JWT cookie; `verify_csrf_origin` validates `Origin`/`Referer` against `ALLOWED_ORIGINS` (`403 CSRF_ORIGIN_MISMATCH`); `ActiveWorkspace` (`require_membership`) checks `memberships` and raises `404 NOT_FOUND` for non-members. | [`src/documind/api/deps.py`](../../src/documind/api/deps.py#L29-L98), [`docs/adr/002-auth-and-schema-decisions.md`](../../docs/adr/002-auth-and-schema-decisions.md) |
| **Chat API & Schemas** | Routes under `/api/v1/workspaces/{workspace_id}` include `/chat`, `/chat/stream`, `/conversations`, `/conversations/{conversation_id}`. No feedback endpoints exist. Note: `ChatResponse`, `MessageResponse`, `StreamMetaEvent`, and `ChatStreamDoneEvent` currently include optional `trace_id`. | [`src/documind/api/chat.py`](../../src/documind/api/chat.py#L52-L367), [`src/documind/api/schemas.py`](../../src/documind/api/schemas.py#L244-L341) |
| **Observability** | `ObservabilityTracer` / `LangfuseTracer` (`langfuse==5.3.0`) provides `start_trace`, `start_span`, `start_generation`, `flush`/`aclose`, and `ALLOWED_TRACE_METADATA_KEYS`. Verified in installed `langfuse==5.3.0`: `Langfuse.create_score(*, name, value, trace_id, score_id, data_type, comment, metadata, timestamp, ...)` buffers asynchronously in `ScoreConsumer` (`POST /api/public/scores`), requires **both** matching `id` and `timestamp` to overwrite (`CreateScoreRequest.timestamp`), and score deletion is exposed only via direct REST `Langfuse.api.scores.delete(score_id)` / `Langfuse.async_api.scores.delete(score_id)` (`DELETE /api/public/scores/{score_id}`), subject to 15–30s async ingestion lag. `ObservabilityTracer` does not expose `record_score` / `withdraw_score` yet. | [`src/documind/observability/base.py`](../../src/documind/observability/base.py), [`src/documind/observability/langfuse_tracer.py`](../../src/documind/observability/langfuse_tracer.py) |
| **Frontend Chat UI** | `ChatWorkspace.tsx` renders persisted `messages` via `useConversationDetailQuery`, streams via `streamChat` (`sse.ts`), invalidates conversation queries on `"done"`, and shows citation pills + error/rate-limit banners. `frontend/src/api/types.ts` `MessageResponse` omits `trace_id`. No feedback API calls or thumbs UI exist yet. | [`frontend/src/components/ChatWorkspace.tsx`](../../frontend/src/components/ChatWorkspace.tsx#L307-L341), [`frontend/src/api/client.ts`](../../frontend/src/api/client.ts), [`frontend/src/api/types.ts`](../../frontend/src/api/types.ts#L95-L106) |

---

## 2. Functional Requirements & Acceptance Criteria

### Functional Requirements
1. **Submit / Update Rating:** Authenticated, authorized users can submit `"up"` or `"down"` feedback on any persisted assistant message they own within an authorized workspace.
2. **Optional Reason / Comment:** Feedback submissions accept an optional text `reason` (trimmed; blank normalized to `null`; bounded to `<= 1000` characters and `<= 4096` UTF-8 bytes).
3. **Message & Trace Binding:** Feedback is persisted against `(message_id, user_id)` in PostgreSQL and correlated internally to `messages.trace_id` when present (if `trace_id` is `NULL`, e.g., legacy data, PostgreSQL feedback still succeeds normally without emitting a Langfuse score).
4. **Strict Tenant & Ownership Isolation:** Cross-workspace requests, non-member workspace requests, unowned conversation messages, or nonexistent `message_id`s all return `404 NOT_FOUND`.
5. **Assistant-Only Enforcement:** Submitting feedback against an authorized user-role message (`role == 'user'`) is rejected with `422 INVALID_FEEDBACK_TARGET`.
6. **Upsert & Withdraw Semantics:** Duplicate submissions for `(message_id, user_id)` update the single row idempotently rather than creating duplicate rows or failing with `409`/`500`; users may also remove (`DELETE`) their feedback on an assistant message.
7. **Hydration on Conversation Load:** `GET /api/v1/workspaces/{workspace_id}/conversations/{conversation_id}` hydrates `messages[].feedback` for the requesting user so previously submitted feedback displays immediately after refresh or conversation switch.
8. **Frontend UX & States:** Assistant message cards render accessible thumbs-up / thumbs-down controls, optional reason input, loading/pending disabled state, persisted/saved visual indicator, error feedback with retry/dismiss, and clear/toggle capability.
9. **Public Response Hygiene:** Feedback API endpoints neither accept client-supplied `trace_id` nor return `trace_id` in feedback payloads. Existing frontend chat types do not store or display `trace_id`.

### Acceptance Criteria
- [ ] Submitting `up` or `down` with optional `reason` persists cleanly in PostgreSQL `feedback` and returns `200 OK` without exposing `trace_id`.
- [ ] Re-submitting feedback on the same `(message_id, user_id)` updates `rating` and `reason` atomically in a single row (`uq_feedback_message_user`), including under concurrent requests.
- [ ] `DELETE` removes the caller's feedback row on that message idempotently (`204 No Content`) while leaving the message intact.
- [ ] Reloading a conversation returns `messages[i].feedback` populated for rated assistant messages (`null` otherwise and always `null` for `user` messages).
- [ ] Cross-tenant user or non-member receives `404 NOT_FOUND`; unauthenticated receives `401`; cross-origin state-changing call receives `403 CSRF_ORIGIN_MISMATCH`; user-message feedback returns `422`.
- [ ] When Langfuse is enabled and `message.trace_id` is a valid UUID, a `user_feedback` numeric score (`1.0` for `"up"`, `0.0` for `"down"`) and paired `user_feedback_status` categorical state are recorded with matching `score_id` + `timestamp=feedback.created_at` via `to_w3c_trace_id(trace_id)` **without** exporting raw `reason` text or message contents; on withdrawal (`DELETE`), bounded `async_api.scores.delete` + `user_feedback_status="withdrawn"` ensures withdrawn scores are not silently treated as active; Langfuse failures never fail the HTTP request.
- [ ] Frontend displays thumbs controls on persisted assistant messages, handles loading/success/error/hydrated states, passes Vitest + React Testing Library, `tsc --noEmit`, ESLint, and Vite production build.

---

## 3. Database Design & Migration Assessment

### Assessment: Is a New Alembic Migration Necessary?
**No new Alembic migration is strictly necessary.** Migration `0002` already created `feedback` cleanly with every constraint needed for integrity:

```sql
CREATE TABLE feedback (
    id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    message_id UUID NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    user_id    UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    rating     TEXT NOT NULL CHECK (rating IN ('up', 'down')),
    reason     TEXT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_feedback_message_user UNIQUE (message_id, user_id)
);
```

### Trade-offs & Schema Decision
| Aspect | Option A: Zero Migration (Recommended) | Option B: Migration `0006` |
|---|---|---|
| **Timestamp on Updates** | Keep `created_at`; no `updated_at` column (or reuse `created_at` untouched on upsert). | Add `updated_at TIMESTAMPTZ NOT NULL DEFAULT now()` + index if product audit requires update timestamp. |
| **Reason Bounds** | Enforced in Pydantic (`max_length=1000`, `<= 4096` UTF-8 bytes) and service layer (`strip()` + empty-to-`None`). | Add DB `CHECK (reason IS NULL OR char_length(reason) <= 1000)`. |
| **Assistant-Only Guard** | Enforced atomically in repository SQL (`role = 'assistant'` check inside authorized query/transaction). | Trigger or composite FK `(message_id, role)` constraint. |
| **Operational Impact** | Zero schema drift, zero migration risk on `documind`/`documind_test`, preserves verified `0005` state. | Requires running/verifying `0006` upgrade/downgrade and updating ORM parity tests. |

**Recommendation:** Proceed with **Option A (Zero Migration on schema `0005`)**. If `updated_at` tracking on `feedback` edits is explicitly desired later, it can be deferred or added cleanly as an optional decision at review (see Section 13).

### Repository Query & Concurrency Correctness
Using PostgreSQL `INSERT ... ON CONFLICT (message_id, user_id) DO UPDATE`:
1. Inside one transaction (`async with session_factory() as session, session.begin():`):
   - Verify workspace membership (`memberships`).
   - Load `(MessageModel.id, MessageModel.role, MessageModel.trace_id)` joined to `ConversationModel` with `ConversationModel.id == MessageModel.conversation_id`, `ConversationModel.workspace_id == workspace_id`, `ConversationModel.user_id == user_id` (optionally `FOR SHARE` on the `messages` row to serialize against concurrent conversation/document cascades).
   - If row is missing -> `NotFoundError("Message not found.")` (`404`).
   - If `role != "assistant"` -> `ValidationError("INVALID_FEEDBACK_TARGET", "Feedback can only be submitted for assistant messages.")` (`422`).
   - Execute `postgresql.insert(FeedbackModel).values(...).on_conflict_do_update(constraint="uq_feedback_message_user", set_={"rating": rating, "reason": clean_reason}).returning(...)`.
2. This eliminates TOCTOU races on concurrent duplicate clicks (`uq_feedback_message_user` cannot raise `IntegrityError`).

---

## 4. Backend API Contract

All endpoints live under the existing authenticated workspace-scoped router (`/api/v1/workspaces/{workspace_id}`) in [`src/documind/api/chat.py`](../../src/documind/api/chat.py) (or a dedicated `feedback.py` router mounted at `/api/v1/workspaces/{workspace_id}`). Keeping them on the `/workspaces/{workspace_id}` path enforces uniform `ActiveWorkspace` checks across all chat and feedback resources.

### A. Submit or Update Feedback
**`PUT /api/v1/workspaces/{workspace_id}/messages/{message_id}/feedback`** *(Recommended primary route)* **or `POST /api/v1/workspaces/{workspace_id}/messages/{message_id}/feedback`**
- Recommendation: Support **`POST`** (matching existing `retry_document` / `chat` mutation style across frontend/backend and CSRF checks) or **`PUT`**; **`POST`** is consistent with every single mutation in `api/chat.py` and `api/documents.py` (`PUT` is unused elsewhere in the codebase). Wait — using `POST /api/v1/workspaces/{workspace_id}/messages/{message_id}/feedback` with upsert semantics matches the existing codebase style cleanly.
- **Dependencies:** `verify_csrf_origin`, `CurrentUser`, `ActiveWorkspace`.
- **Status Code:** `200 OK`

#### Request JSON
```json
{
  "rating": "down",
  "reason": "Citation [1] did not answer the SLA question."
}
```
- `rating`: `"up" | "down"` (required).
- `reason`: `string | null` (optional, default `null`; trimmed; blank whitespace normalized to `null`; max `1000` characters and `4096` UTF-8 bytes).
- Extra unknown fields forbidden (`model_config = ConfigDict(extra="forbid")` or standard Pydantic validation — specifically never accepting `trace_id`, `user_id`, or `workspace_id` from request body).

#### Response JSON (`200 OK`)
```json
{
  "id": "8e1e9080-0bd1-492c-8736-d50060754a54",
  "message_id": "2c9d1b64-5d0f-4f2b-a2ce-8d31df1a1002",
  "rating": "down",
  "reason": "Citation [1] did not answer the SLA question.",
  "created_at": "2026-12-10T17:40:12.345678Z"
}
```
*(Notice: `trace_id` and `user_id` are intentionally omitted from `FeedbackResponse`.)*

### B. Remove Feedback (Optional Toggle-Off)
**`DELETE /api/v1/workspaces/{workspace_id}/messages/{message_id}/feedback`**
- **Dependencies:** `verify_csrf_origin`, `CurrentUser`, `ActiveWorkspace`.
- **Behavior:** Verifies workspace membership + message ownership in `workspace_id` (`404` if unauthorized/missing, `422` if `role != "assistant"`), deletes `feedback` row matching `(message_id, current_user.id)` if present, and returns `204 No Content` (idempotent delete).

### C. Conversation Hydration Extension (`GET /workspaces/{workspace_id}/conversations/{conversation_id}`)
Extend existing `MessageResponse` in [`src/documind/api/schemas.py`](../../src/documind/api/schemas.py#L279-L293) with one backward-compatible optional field:
```python
class FeedbackSummaryResponse(BaseModel):
    id: UUID
    message_id: UUID
    rating: Literal["up", "down"]
    reason: str | None = None
    created_at: datetime
```
And on `MessageResponse`:
```python
    feedback: FeedbackSummaryResponse | None = None
```
- Existing clients ignoring unknown optional keys remain 100% compatible.
- **Note on existing `trace_id` fields (Requirement 10):** `ChatResponse`, `MessageResponse`, `StreamMetaEvent`, and `ChatStreamDoneEvent` currently expose `trace_id` from Slice 8.1 (verified in `test_telemetry.py` and `test_chat_stream.py`). Slice 8.3 will **not** expose `trace_id` in `FeedbackResponse`, will **not** accept `trace_id` in `FeedbackRequest`, and will keep `trace_id` out of frontend TypeScript interfaces (`frontend/src/api/types.ts`). *(Whether to deprecate/hide `trace_id` in `ChatResponse`/`MessageResponse` in non-debug mode is flagged as an open question in Section 13 so we do not break Slice 8.1 tests unprompted.)*

---

## 5. Authentication, Authorization & Tenant-Isolation Strategy

Defense-in-depth across HTTP dependencies, service layer, and SQL predicates:

1. **Authentication (`401`):** `CurrentUser` extracts `documind_session` cookie and validates HS256 JWT + active user status.
2. **CSRF Protection (`403`):** `verify_csrf_origin` validates `Origin`/`Referer` against `settings.allowed_origins` on both `POST` and `DELETE`.
3. **Workspace Membership (`404`):** `ActiveWorkspace` dependency confirms `(workspace_id, current_user.id)` in `memberships`; returns `404 NOT_FOUND` on non-membership or missing workspace (never `403` for tenant resources per ADR-002).
4. **Conversation & Message Ownership (`404`):** Repository joins `MessageModel` → `ConversationModel` with strict predicates:
   - `MessageModel.id == message_id`
   - `ConversationModel.workspace_id == workspace_id`
   - `ConversationModel.user_id == current_user.id`
   If another user in the *same* workspace or another workspace owns the conversation, the query yields `None` and raises `404 NOT_FOUND`.
5. **Role Guard Ordering (`422` after AuthZ):** Check `role == "assistant"` **only after** membership + conversation ownership succeed, preventing cross-tenant inference of message UUID roles.
6. **Caller Identity Binding:** `user_id` comes exclusively from `CurrentUser.id`, never from request body/headers.

---

## 6. Duplicate Feedback, Update Semantics & Langfuse Withdrawal Semantics

### PostgreSQL Semantics (System of Record)
- **Single Row per `(message_id, user_id)`:** Guaranteed by `uq_feedback_message_user`.
- **`DELETE ... RETURNING` Support:** `delete_feedback` returns the deleted row's `(id, created_at, trace_id)` when present so downstream Langfuse withdrawal can reference the exact deterministic score ID and original timestamp.
- **Behavior Matrix:**
| Scenario | Backend Behavior | DB Result | Langfuse Behavior (if enabled + valid `trace_id`) |
|---|---|---|---|
| First rating (`up` or `down`) | `INSERT` via `ON CONFLICT DO UPDATE`, returns `200` | 1 row created | Queue `create_score(name="user_feedback", value=1.0\|0.0, data_type="NUMERIC", score_id=f"fb-{row.id}", timestamp=row.created_at, trace_id=w3c_id)` + `user_feedback_status` (`CATEGORICAL`: `"up"`\|`"down"`, `score_id=f"fb-status-{row.id}", timestamp=row.created_at`) |
| Duplicate identical rating | `ON CONFLICT DO UPDATE` no-op update, returns `200` | Same 1 row preserved | Re-sending exact same `id` (`score_id`) + `timestamp` (`row.created_at`) updates idempotently in Langfuse |
| Switch `up` ↔ `down` or edit `reason` | `ON CONFLICT DO UPDATE` updates `rating` and `reason`, returns `200` | Same 1 row updated in place | Same `score_id=f"fb-{row.id}"` **and** preserved `timestamp=row.created_at` updates `1.0` ↔ `0.0` and `user_feedback_status` cleanly |
| `DELETE` feedback (withdrawal) | Deletes matching `(message_id, user_id)`, returns `204` | 0 rows | Bounded flush + best-effort `async_api.scores.delete(f"fb-{row.id}")` **and** queued `create_score(name="user_feedback_status", value="withdrawn", data_type="CATEGORICAL", score_id=f"fb-status-{row.id}", timestamp=row.created_at)` |
| Legacy message (`trace_id IS NULL`) | Succeeds normally in PG | 1 row saved | Skips Langfuse score cleanly (`trace_id` absent) |
| Invalid `reason` or `role='user'` | Rejects before write (`422`) | No write | No Langfuse call |

### Verified Langfuse 5.3.0 SDK Capabilities & Withdrawal Limitations
Direct inspection of the installed `langfuse==5.3.0` package confirms the following exact behavior:
1. **Queued Creation & Idempotent Updates Require Both `id` and `timestamp`:** `Langfuse.create_score(...)` (`langfuse/_client/client.py`) enqueues score dictionaries onto `ScoreConsumer` (`langfuse/_task_manager/score_consumer.py`), which batches uploads to `POST /api/public/scores` (`flush_at=15`, `flush_interval=1s`). In `langfuse/api/scores/types/create_score_request.py`, the `timestamp` specification explicitly states: *"To update an existing score, send it again with the same id and timestamp."* Passing `score_id` alone while letting `create_score` default `timestamp` to `now()` does **not** reliably overwrite an existing score.
2. **Score Deletion API & Asynchronous Ingestion Lag:** Top-level `Langfuse` has no `delete_score` convenience method and `ScoreConsumer` only batches creations. Score deletion is exposed exclusively via the generated REST sub-clients `Langfuse.api.scores.delete(score_id)` and `Langfuse.async_api.scores.delete(score_id)` (`DELETE /api/public/scores/{score_id}`). Crucially, `Langfuse.api` explicitly documents that ingestion is asynchronous and `flush()` only guarantees API delivery (`202`), with read/delete visibility lagging typically **15–30 seconds** (or longer under load).
3. **Why Deterministic `score_id` + Best-Effort `delete` Alone Is Insufficient for Withdrawal:**
   - **Rapid Submit → Withdraw Race:** If a user submits a rating (`create_score` queued in `ScoreConsumer`) and withdraws within seconds (`DELETE .../feedback`), `async_api.scores.delete(score_id)` can hit `404` during the 15–30s processing window, or run before `ScoreConsumer` uploads the batch — leaving the withdrawn `1.0`/`0.0` numeric score active in Langfuse.
   - **Transient REST Failures:** Direct `DELETE /api/public/scores/{score_id}` failures (timeout, `429`, `5xx`) cannot fail the HTTP response after PostgreSQL commits, leaving an orphaned numeric score in Langfuse without background retry.
   - **Numeric Average Corruption:** Overwriting a `"NUMERIC"` score (`1.0`/`0.0`) on withdrawal via `create_score` with a sentinel value (such as `-1.0` or `0.5`) would silently corrupt mean numeric calculations.

### Safe Alternative Preventing Withdrawn Scores From Counting as Active
To prevent withdrawn feedback from ever being silently counted as active without inventing unsupported SDK methods:
1. **PostgreSQL as Sole Authoritative Analytics Source:** All product reporting, approval ratios, and future evaluation datasets query PostgreSQL `feedback` (`COUNT`/`GROUP BY rating`), where `DELETE` removes rows transactionally. Langfuse scores act strictly as trace-level diagnostic telemetry.
2. **Paired Categorical State (`user_feedback_status`) + Bounded REST Delete:**
   - Keep `"user_feedback"` strictly `"NUMERIC"` (`1.0` / `0.0`) so its numeric range stays uncorrupted, always sending **both** `score_id=f"fb-{row.id}"` and `timestamp=row.created_at`.
   - Alongside `"user_feedback"`, emit `"user_feedback_status"` (`data_type="CATEGORICAL"`, `score_id=f"fb-status-{row.id}"`, `timestamp=row.created_at`) with values `"up"`, `"down"`, or `"withdrawn"`.
   - On `DELETE .../feedback`, if `row` existed and `row.trace_id` is a valid UUID:
     1. Enqueue `"user_feedback_status"="withdrawn"` via `create_score` (handled cleanly by `ScoreConsumer`'s retry queue, updating `"fb-status-{row.id}"` to `"withdrawn"` even if immediate REST `DELETE` fails or races the 15–30s ingestion window).
     2. Perform bounded best-effort `await asyncio.wait_for(asyncio.to_thread(flush), ...)` + `await asyncio.wait_for(async_api.scores.delete(f"fb-{row.id}"), ...)` (ignoring `404`/transport errors).
   - Result: if the numeric score deletes cleanly, it disappears from Langfuse; if Langfuse's 15–30s lag or a transient error prevents deletion, `"user_feedback_status = withdrawn"` reliably marks the trace's feedback invalidated so Langfuse dashboards/exports filtering `user_feedback_status != "withdrawn"` never count stale `1.0`/`0.0` scores as active.

### Langfuse Score Safety Design
Extend `ObservabilityTracer` ([`src/documind/observability/base.py`](../../src/documind/observability/base.py)) and [`LangfuseTracer`](../../src/documind/observability/langfuse_tracer.py) with fault-isolated methods (keeping `NOOP_TRACER` zero-overhead):
```python
def record_score(
    self,
    *,
    name: str,
    value: float | str,
    trace_id: str | UUID,
    score_id: str | None = None,
    data_type: Literal["NUMERIC", "CATEGORICAL"] = "NUMERIC",
    timestamp: datetime | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> None: ...

async def delete_score(
    self,
    *,
    score_id: str,
    flush_first: bool = True,
) -> bool: ...
```
- **When `NOOP_TRACER` or `not self.enabled`:** Instant no-op, zero network calls.
- **When enabled:** Validates/converts `trace_id` with `to_w3c_trace_id(trace_id)` (catching `ValueError` on malformed/legacy IDs); filters `metadata` strictly through `sanitize_trace_metadata` (`workspace_id`, `conversation_id`, `message_id`).
- **Timeout & Error Isolation:** `FeedbackService` invokes bounded `asyncio.to_thread` / `asyncio.wait_for(..., timeout=settings.langfuse_flush_timeout_seconds)` and catches all exceptions cleanly so Langfuse outages never delay or fail PostgreSQL-backed API responses.
- **Privacy Guard:** **Never** forward `reason` text as Langfuse `comment` or `metadata`, because free-text comments can contain user PII, copied document excerpts, or secrets.

---

## 7. Frontend Integration Design

Integrate feedback cleanly into [`frontend/src/components/ChatWorkspace.tsx`](../../frontend/src/components/ChatWorkspace.tsx), [`frontend/src/api/types.ts`](../../frontend/src/api/types.ts), [`frontend/src/api/client.ts`](../../frontend/src/api/client.ts), [`frontend/src/state/workspaceHooks.ts`](../../frontend/src/state/workspaceHooks.ts), and [`frontend/src/styles/global.css`](../../frontend/src/styles/global.css).

### UI Architecture & Component Structure
Create a focused, testable child component `frontend/src/components/MessageFeedbackControls.tsx` rendered inside assistant `.message-card.assistant` cards in `ChatWorkspace.tsx` (for persisted `messages` only — **never** on in-flight/cancelled `pendingTurn` drafts before DB persistence).

### Interaction & State Flow
1. **Hydrated Initial State:** Reads `msg.feedback` (`{ id, message_id, rating, reason, created_at } | null`).
2. **Thumbs-Up / Thumbs-Down Buttons:**
   - Clicking an inactive thumb (`👍` or `👎`) triggers `submitFeedbackMutation.mutate({ messageId: msg.id, rating, reason: currentReasonOrNull })`.
   - Clicking `"down"` automatically opens the optional comment form (collapsible inline drawer below buttons) if not already open; clicking `"+ Add reason"` / `"Edit note"` after `"up"` also opens the optional comment form.
   - Clicking an already-active thumb calls `deleteFeedbackMutation.mutate(msg.id)` to withdraw the rating (disabled while any mutation for that message is pending to prevent double-submit races).
3. **Optional Comment Box:**
   - Controlled `<textarea>` (`maxLength={1000}`), character counter (`0 / 1000`), `"Save note"` button (calls `POST` with current `rating` + trimmed `reason`), and `"Cancel"` button.
   - UTF-8 byte guard matching backend (`<= 4096` bytes) shown cleanly if exceeded before network call.
4. **Loading, Success & Error States:**
   - **Loading:** Pending message buttons disabled with `aria-busy="true"` and subtle `"Saving..."` indicator.
   - **Success:** Selected button styled active (`aria-pressed="true"`), subtle `"Feedback saved"` / `"Note saved"` status text (`role="status"`), React Query cache (`queryKeys.conversationDetail(workspaceId, conversationId)`) updated optimistically/immediately via `setQueryData` + invalidated cleanly.
   - **Error:** Inline `role="alert"` error message scoped to that assistant message (preserving unsaved `reason` text in local input so the user does not lose typed comments on transient failure, with `"Retry"` / `"Dismiss"`).
5. **Security & Hygiene:** No `dangerouslySetInnerHTML`; text rendered as React text children; zero `trace_id` fields in `MessageResponse` or `FeedbackResponse` TypeScript types; zero logging of user comments to `console`.

---

## 8. Validation & Error Handling

| Condition | HTTP Status | Error Code (`error_envelope`) | Source |
|---|---|---|---|
| Missing/expired/invalid auth cookie | `401` | `UNAUTHORIZED` | `CurrentUser` |
| Cross-origin `Origin` / `Referer` on `POST`/`DELETE` | `403` | `CSRF_ORIGIN_MISMATCH` | `verify_csrf_origin` |
| Unknown `workspace_id`, non-member, unknown `message_id`, or cross-user conversation | `404` | `NOT_FOUND` | `ActiveWorkspace` / `FeedbackRepository` |
| Target message has `role == 'user'` (within authorized conv) | `422` | `INVALID_FEEDBACK_TARGET` | `FeedbackService` / `FeedbackRepository` |
| Invalid `rating` (not `'up'`/`'down'`), invalid UUID path param, extra unexpected body fields (`trace_id`) | `422` | `VALIDATION_ERROR` / FastAPI `422` | Pydantic schema / FastAPI |
| `reason > 1000` chars or `> 4096` UTF-8 bytes | `422` | Pydantic `422` | `FeedbackRequest` validator |
| Concurrent duplicate `POST` | `200` | N/A (atomic PG upsert) | `ON CONFLICT DO UPDATE` |
| Langfuse `create_score` failure / timeout | `200` | N/A (warning logged without PII/comment) | `LangfuseTracer.record_score` |

*(Wait: check existing FastAPI 422 vs `error_envelope` handling in `api/app.py`! In `api/app.py`, `DocuMindError` returns `error_envelope` while Pydantic/FastAPI `RequestValidationError` returns standard `{"detail": ...}`, and `frontend/src/api/client.ts` `extractErrorFromBody` ALREADY handles BOTH `error_envelope` and `detail` arrays/strings cleanly! Explicit business validation like `role == 'user'` raises `ValidationError(code="INVALID_FEEDBACK_TARGET", ...)` which returns `422` `error_envelope`.)*

---

## 9. Testing Strategy

### A. Backend Unit Tests (`tests/unit/test_feedback.py` + `tests/unit/test_observability_langfuse.py`)
- `FeedbackRequest` validation: `"up"` / `"down"` accepted, invalid rating rejected, whitespace-only `reason` normalized to `None`, `> 1000` chars rejected, multi-byte emoji `> 4096` UTF-8 bytes rejected, extra fields (`trace_id`) rejected.
- `FeedbackResponse` & `MessageResponse` schema serialization: confirm `FeedbackResponse` contains no `trace_id` attribute.
- `FeedbackService` unit tests (mocked repo + `InMemorySpanExporter`/mocked `LangfuseClientProtocol`):
  - Creates & updates feedback and emits sanitized numeric `create_score` + `user_feedback_status` with `to_w3c_trace_id(trace_id)`, deterministic `score_id`, and preserved `timestamp=feedback.created_at`.
  - Withdrawal (`delete_feedback`) emits `user_feedback_status="withdrawn"` + bounded `async_api.scores.delete(f"fb-{id}")`, and handles `404` / ingestion-lag exceptions cleanly without failing PostgreSQL deletion.
  - Omits raw `reason` from Langfuse `create_score` call (privacy canary check!).
  - Skips Langfuse scoring when `message.trace_id` is `None` or invalid UUID, or when `NOOP_TRACER` is active.
  - Broken Langfuse `create_score` / `delete` / timeout does **not** raise or rollback persisted feedback.
  - Logs `feedback_submitted` / `feedback_withdrawn` without exposing raw `reason` text or secrets.

### B. PostgreSQL Integration Tests (`tests/integration/test_feedback.py`)
Run against isolated `documind_test` database using existing `FakeLLM`:
1. Full journey: chat creates assistant turn with `trace_id` → `POST .../feedback` persists row in `feedback` with correct `message_id`, `user_id`, `rating`, `reason`.
2. Upsert & duplicate handling: second `POST` updates `rating` `"up"` → `"down"` and edits `reason`; verify DB still has `COUNT(*) == 1` (`uq_feedback_message_user`).
3. Concurrent duplicate `POST` (`asyncio.gather`): both succeed (`200`), 1 row exists, no `500`.
4. `DELETE .../feedback`: removes row (`204`), subsequent `GET conversation` shows `feedback: null`, repeat `DELETE` returns `204` idempotently.
5. Conversation hydration: `GET .../conversations/{id}` populates `feedback` on rated assistant messages and `null` on unrated / user messages.
6. Assistant-only check: `POST` against user message ID in same conversation returns `422 INVALID_FEEDBACK_TARGET`.
7. Auth, CSRF, and cross-tenant isolation:
   - Unauthenticated -> `401`.
   - Bad `Origin` header -> `403`.
   - User B (non-member or *same-workspace* member who does not own User A's conversation) -> `404` on both User A's assistant and user messages!
   - Cross-workspace `workspace_id` + valid `message_id` -> `404`.
8. Legacy `trace_id = NULL` message feedback succeeds and returns `200`.
9. Cascade cleanup: deleting document/workspace/conversation deletes feedback via `ON DELETE CASCADE` cleanly.
10. Mocked Langfuse client integration: verifies `create_score` called with DB `message.trace_id` converted via `UUID(trace_id).hex`, and privacy canary confirms `reason` never reaches `create_score`.

### C. Frontend Unit/Component Tests (`frontend/src/test/feedback.test.tsx` + `chat.test.tsx`)
- Renders thumbs controls on assistant messages only (never user messages or streaming/cancelled drafts).
- Hydrates active rating and saved reason from `getConversationDetail`.
- Clicking thumbs-up/down calls `submitFeedback`, disables buttons during in-flight mutation, updates UI state & cache on success.
- Expanding optional comment box, character/byte limit validation, saving note, error banner retry without losing typed `reason`, and toggling off rating via `deleteFeedback`.
- Never stores or renders `trace_id`.

---

## 10. Security & Privacy Considerations

- **No Client-Controlled Trace Scoring:** Client passes `message_id` only; server reads `trace_id` strictly from authorized `MessageModel` row in PostgreSQL.
- **No Raw Comment Leakage in Telemetry:** Free-text `reason` may contain sensitive document snippets or user PII; therefore `reason` is **never** logged in `structlog` (log `reason_len` only) and **never** sent to Langfuse (`comment` and `reason` omitted from `create_score`).
- **404 Non-Disclosure:** Cross-workspace and cross-user message probes always return uniform `404 NOT_FOUND` (including when targeting a user-role message in another user's conversation).
- **CSRF + Cookie Auth:** All `POST`/`DELETE` mutations enforce `httpOnly` JWT cookie auth (`CurrentUser`) + `Origin`/`Referer` validation (`verify_csrf_origin`).
- **XSS Prevention:** React renders `reason` strictly as text nodes inside `<textarea>` or `<p>` elements (zero HTML injection).

---

## 11. Step-by-Step Implementation Sequence

### Sub-Slice 8.3.1 — Domain DTOs, FeedbackRepository and FeedbackService Foundation
- Add `FeedbackDTO` (carrying `id`, `message_id`, `rating`, `reason`, `created_at`, plus internal fields cleanly scoped in service/repository DTOs without leaking `trace_id` externally) and optional `feedback: FeedbackDTO | None = None` on `ConversationMessageDTO` in `src/documind/domain/models.py`.
- Create `src/documind/storage/feedback_repository.py` (`FeedbackRepository`) with `upsert_feedback`, `delete_feedback` (returning deleted metadata when present), and `get_feedback_map_for_messages` (for batched hydration).
- Create `src/documind/services/feedback_service.py` (`FeedbackService`: input normalization, repository calls, privacy-safe `reason_len` logging, and optional tracer hook seam ready for 8.3.5).

### Sub-Slice 8.3.2 — Feedback API Endpoints and Authorization
- Add `FeedbackRequest` (`rating`, bounded trimmed `reason`, `extra="forbid"`) and `FeedbackResponse` (no `trace_id` / `user_id`) in `src/documind/api/schemas.py`.
- Add `POST` and `DELETE` `/workspaces/{workspace_id}/messages/{message_id}/feedback` routes in `src/documind/api/chat.py` enforcing `verify_csrf_origin`, `CurrentUser`, `ActiveWorkspace`, conversation ownership (`404`), and assistant-only target validation (`422 INVALID_FEEDBACK_TARGET`).

### Sub-Slice 8.3.3 — Conversation Feedback Hydration
- Update `ConversationRepository.get_conversation_detail` in `src/documind/storage/conversation_repository.py` to batch-load the authenticated user's feedback for returned assistant messages via `FeedbackRepository.get_feedback_map_for_messages`.
- Add `FeedbackSummaryResponse` and optional `feedback: FeedbackSummaryResponse | None = None` on `MessageResponse` in `src/documind/api/schemas.py`, and map it in `_to_message_response` in `src/documind/api/chat.py`.

### Sub-Slice 8.3.4 — Frontend Feedback Controls
- Update `frontend/src/api/types.ts` (`FeedbackRating`, `FeedbackResponse`, `FeedbackRequest`, `MessageResponse.feedback` — without adding `trace_id`), `frontend/src/api/client.ts` (`submitFeedback`, `deleteFeedback`), and `frontend/src/state/workspaceHooks.ts` (`useSubmitFeedbackMutation`, `useDeleteFeedbackMutation`).
- Create `frontend/src/components/MessageFeedbackControls.tsx`, wire into persisted assistant cards in `frontend/src/components/ChatWorkspace.tsx`, and style controls/comment drawer/status indicators in `frontend/src/styles/global.css`.

### Sub-Slice 8.3.5 — Langfuse Numeric Scoring
- Extend `ObservabilityTracer`, `NoOpTracer` (`src/documind/observability/base.py`), and `LangfuseTracer` (`src/documind/observability/langfuse_tracer.py`) with fault-isolated `record_score` (preserving `score_id=f"fb-{id}"` + `timestamp=created_at`, plus `user_feedback_status` categorical state) and bounded best-effort `delete_score` (`flush()` + `async_api.scores.delete`).
- Wire `tracer = getattr(request.app.state, "tracer", NOOP_TRACER)` into `FeedbackService` inside `src/documind/api/chat.py` and invoke bounded `record_score` / `delete_score` after PostgreSQL commits without exposing raw `reason` or failing requests on telemetry errors.

### Sub-Slice 8.3.6 — Complete Testing and Regression Verification
- Add backend unit tests (`tests/unit/test_feedback.py` + `tests/unit/test_observability_langfuse.py`), PostgreSQL integration tests (`tests/integration/test_feedback.py` against `documind_test`), and frontend component tests (`frontend/src/test/feedback.test.tsx`).
- Run complete backend and frontend verification suites (`ruff format --check`, `ruff check`, `mypy`, `pytest tests/unit`, `pytest tests/integration` when PostgreSQL/Docker is running, `uv lock --check`, `gitleaks`, `tsc --noEmit`, `npm run lint`, `npm test`, `npm run build`).

---

## 12. Risks, Edge Cases & Dependencies

- **Risk 1: `created_at` on Updates:** Because `feedback` in `0002` has only `created_at` (no `updated_at`), updating a rating keeps original `created_at`. Mitigated cleanly in UI by showing confirmation status (`"Saved"`) rather than claiming `"Edited at ..."`, unless a `0006` migration adds `updated_at`.
- **Risk 2: Deleted Document / Conversation Race:** Deleting a workspace/conversation cascades `messages` -> `feedback`. Wrapping repository verification + upsert in one transaction with `FOR SHARE` on `messages` prevents foreign-key race errors (`IntegrityError`), mapping missing rows cleanly to `404`.
- **Risk 3: Langfuse Network Latency/Outage:** Calling synchronous `create_score` inside request path could stall HTTP responses if Langfuse endpoint hangs. Mitigated via `asyncio.wait_for(asyncio.to_thread(...), timeout=settings.langfuse_flush_timeout_seconds)` + broad exception suppression so PostgreSQL-persisted feedback still returns `200` promptly. *(Note: `Langfuse.create_score` buffers/enqueues asynchronously in SDK v5, and `flush` happens asynchronously, making `to_thread` + timeout extra safe.)*
- **Risk 4: Existing `trace_id` Exposure in Pre-existing Schemas:** Slice 8.1 added `trace_id: str | None = None` on `ChatResponse`, `MessageResponse`, `StreamMetaEvent`, and `ChatStreamDoneEvent` (`api/schemas.py`), which Slice 8.1 tests currently assert. Slice 8.3 keeps those existing fields unchanged for backward compatibility unless separately approved to remove/gate them, while keeping `FeedbackRequest`/`FeedbackResponse` and frontend types free of `trace_id`.

---

## 13. Approved Baseline & Remaining Implementation Sign-Off

The following architectural decisions are confirmed:
- Zero database migration (`0005` retained; existing `0002` `feedback` table + `uq_feedback_message_user`).
- PostgreSQL upsert (`ON CONFLICT DO UPDATE`) + strict workspace/conversation ownership + assistant-only validation + optional `reason` bounds (`<= 1000` chars, `<= 4096` UTF-8 bytes).
- Strict telemetry privacy (no raw `reason` text in logs or Langfuse) and backward-compatible retention of existing Slice 8.1 `trace_id` fields on `ChatResponse`/`MessageResponse`/SSE events while excluding `trace_id` from feedback APIs and frontend types.
- Safe Langfuse update/withdrawal semantics using matched `(score_id, timestamp)` + paired `user_feedback_status` (`CATEGORICAL`) + bounded `async_api.scores.delete` + PostgreSQL as sole authoritative metrics source.
- Phased rollout strictly in sequence: **8.3.1 → 8.3.2 → 8.3.3 → 8.3.4 → 8.3.5 → 8.3.6**.

**Ready for implementation authorization (starting with Sub-Slice 8.3.1 or full approved sub-slice sequence).**
