# DocuMind — Space-Inspired UI Redesign & Product Experience Plan

- **Status:** Audit & Design Plan Only (No Application Code Modified — Awaiting Approval)
- **Date:** 2026-12-11
- **Scope:** Frontend UI/UX transformation of `frontend/` (React 19, TypeScript, Vite 7, TanStack Query 5, React Router 7)
- **Constraints:** Zero backend modifications, zero new npm dependencies, strict preservation of `httpOnly` cookie auth, CSRF/XSS guards, SSE streaming, citations, feedback, and existing Vitest suites

---

## 1. Visual Reference Synthesis & Creative Direction

Analysis of the four reference screenshots establishes a cohesive **"Orbital Obsidian"** product aesthetic — combining precision dark-mode productivity tooling with restrained cosmic atmosphere:

| Reference | Visual Patterns Observed | Translation to DocuMind |
|---|---|---|
| **Ref 1 — Cosmic Telemetry HUD** | Deep obsidian outer frame with `1px` luminous rim border, compact top bar (`brand + workspace selector` left, `status/mode` pill center, `avatar + drawer toggle` right), floating translucent telemetry card on the left with crisp 2-column numeric metrics, luminous blue-lit planet focal element, bottom quick-search pill (`⌘K`). | **Dashboard & Workspace Overview:** Atmospheric planet horizon behind translucent glass telemetry cards showing real DocuMind metrics (total docs, indexed count, conversations, workspace `index_version`), plus a clean quick-action/search bar (`⌘K` / instant filter). |
| **Ref 2 — Dark AI Chat Workspace** | Left `~260px` dark rail with brand header, workspace card, bold primary `+ New` CTA, grouped history (`Today` / `Yesterday`) with active border pill, and pinned user footer. Main chat column (`~780–820px`) with clean unboxed AI answers, subtle verification badges, right-aligned dark-glass user bubbles, inline source chips, and docked glass composer. | **AI Chat & History Rail:** Replace bright white/slate surfaces with deep navy-obsidian surfaces, grouped chronological conversation list (`Today`, `Yesterday`, `Previous 7 Days`, `Earlier`), editorial assistant typography, verified citation badges, and a docked glass-rimmed streaming composer. |
| **Ref 3 — Document Library & Inspector** | Slim left navigation rail, atmospheric hero search/filter header, filter pills, scannable document card grid with active selection ring, and persistent right-hand **Inspector** showing preview/actions and structured metadata rows. | **Document Library & Source Inspector:** Elevate documents from a cramped side tab into a full primary view with instant filename search, status filter pills (`All`, `Indexed`, `Processing`, `Failed`), drag-and-drop upload zone, document cards, and a right-hand metadata/citation inspector. |
| **Ref 4 — Deep Space Ringed Planet** | Near-black `#03060f` cosmos, crisp ice-cyan orbital ring slicing cleanly around a dark planet silhouette, restrained horizon mist, zero visual clutter. | **Atmosphere & Color Discipline:** Use `#050814`–`#090f24` backgrounds with subtle SVG/CSS orbital rings, faint starfield, and cyan (`#38bdf8`) / indigo-violet (`#6366f1`, `#818cf8`) rim accents kept at low opacity behind glass surfaces so reading contrast stays crisp (`>= 4.5:1`). |

**Guardrails Against Over-Designing:**
- Reject reference red/yellow accents in favor of DocuMind's restrained **cyan / blue / indigo-violet** palette.
- Never place bright gradients, animated particles, or planetary graphics behind long-form assistant prose or document lists where they reduce legibility.
- Avoid fake enterprise chrome (billing upsells, unimplemented team invite buttons, or unbacked "model selector" dropdowns). Every visible control must map to real DocuMind backend capabilities.

---

## 2. Existing Frontend Audit

### 2.1 Verified File & Dependency Inventory
- **Runtime stack (`frontend/package.json`):** `react` `^19.0.0`, `react-dom` `^19.0.0`, `react-router-dom` `^7.2.0`, `@tanstack/react-query` `^5.66.4`, `react-markdown` `^10.1.0`, `vite` `^7.3.8`, `typescript` `^5.7.3`, `vitest` `^5.1.2`.
- **Entry & Routing (`App.tsx`, `main.tsx`):** Single authenticated shell at `/` (`WorkspacePage`) and unauthenticated view at `/login` (`AuthPage`), wrapped in `AuthProvider` (`useAuth`) and `QueryClientProvider`.
- **API & Streaming (`api/client.ts`, `api/sse.ts`, `api/types.ts`):**
  - Cookie-only auth (`credentials: "include"`, zero `localStorage`/`sessionStorage` token storage).
  - Full endpoints wired: `getCurrentUser`, `loginUser`, `registerUser`, `logoutUser`, `listWorkspaces`, `createWorkspace`, `listDocuments`, `uploadDocumentsWithProgress` (XHR with upload progress), `retryDocument`, `deleteDocument`, `getDocumentDownloadUrl`, `reindexWorkspace`, `listConversations`, `getConversationDetail`, `submitMessageFeedback`, `deleteMessageFeedback`, plus `streamChat` (`ReadableStream` SSE parser with `AbortController` and `Idempotency-Key` preservation).
  - *Note:* `POST /api/v1/workspaces/{workspace_id}/search` (`HybridSearchRequest` / `HybridSearchResponse`) and `GET /api/v1/health/ready` exist on the backend and can be consumed read-only without any backend changes if desired for Dashboard quick search or System Status.
- **State Hooks (`state/workspaceHooks.ts`):** `useWorkspacesQuery`, `useCreateWorkspaceMutation`, `useDocumentsQuery` (auto-polls every `2s` while any doc is `queued` or `processing`), `useUploadDocumentsMutation`, `useRetryDocumentMutation`, `useDeleteDocumentMutation`, `useReindexWorkspaceMutation`, `useConversationsQuery`, `useConversationDetailQuery`, `useSubmitMessageFeedbackMutation`, `useDeleteMessageFeedbackMutation`.
- **Components:**
  - `WorkspaceSidebar.tsx`: Workspace `<select>`, inline `+ New` form, `+ New Chat` button, flat `Conversations` list, email + `Log out` footer.
  - `ChatWorkspace.tsx`: Streaming stage labels, `SafeMarkdown`, `[n]` citation pills, `MessageFeedbackControls`, `429` countdown banner, `Stop` cancellation & `Retry` key-preservation.
  - `DocumentsPanel.tsx`: Dropzone, XHR upload progress bar, partial rejection banner, document cards with inline delete confirmation, `Retry`, `Download`, and `Reindex workspace`.
  - `CitationPanel.tsx`: `[n]` citation cards with `sanitizeMarkdownUrl`-validated external `source_url` links and `isSafeHttpUrl`-validated signed download links.
  - `MessageFeedbackControls.tsx` & `SafeMarkdown.tsx`: Accessible thumbs up/down + note drawer and XSS-safe Markdown rendering (`skipHtml`).
- **Tests (`frontend/src/test/`):** 6 Vitest suites (`20` tests passing), `tsc --noEmit` (0 errors), `eslint .` (0 errors), `vite build` clean.

### 2.2 Current UX & Visual Gaps
1. **Light SaaS Shell vs. Cohesive Product Identity:** `tokens.css` uses a generic `#f8fafc` light gray canvas paired with an unstyled `#0f172a` sidebar and flat white cards.
2. **Cramped Document Management:** `DocumentsPanel` is locked inside a `360px` right-hand tab alongside `Citations`, leaving minimal room for scanning document metadata, filtering/searching files, or drag-and-drop batch uploads.
3. **No Dedicated Dashboard, Workspace Directory, or Profile/Settings View:** Users land straight into an empty chat box even before uploading documents, cannot inspect workspace metadata (`index_version`, role, created date) cleanly, and have no profile/session diagnostics screen.
4. **Flat Conversation History:** `WorkspaceSidebar` renders an ungrouped, unsearchable flat list without time grouping or pagination "Load more" support (`GET /conversations` now supports `limit`/`offset` from Slice 9.3).
5. **Citation Drawer Discoverability:** Citations share tabs with Documents, so switching to check a document forces leaving the citation view (and vice versa).

---

## 3. Proposed Design System ("Orbital Obsidian")

All tokens will live in `frontend/src/styles/tokens.css`, keeping semantic variable names clean and adding theme-specific cosmic tokens:

### 3.1 Color Palette (Deep Navy & Near-Black + Restrained Cyan/Violet)
| Token | Value | Usage |
|---|---|---|
| `--bg-cosmos` | `#040712` | Root viewport & deep-space canvas |
| `--bg-app` | `#070b19` | Primary workspace canvas |
| `--bg-sidebar` | `rgba(8, 13, 30, 0.88)` | Left navigation rail (with subtle blur) |
| `--bg-surface` | `rgba(13, 20, 42, 0.76)` | Primary glass cards, assistant bubbles, inspector panels |
| `--bg-surface-elevated` | `rgba(18, 28, 58, 0.88)` | Modals, active cards, topbar, hover states |
| `--bg-subtle` | `rgba(148, 163, 184, 0.08)` | Nested wells, code inline chips, composer input well |
| `--bg-user-bubble` | `linear-gradient(135deg, rgba(37, 99, 235, 0.24), rgba(99, 102, 241, 0.20))` | Restrained dark-glass user prompt card |
| `--border-default` | `rgba(148, 163, 184, 0.14)` | Standard `1px` hairline card border |
| `--border-strong` | `rgba(148, 163, 184, 0.26)` | Interactive inputs, buttons, active focus |
| `--border-glow` | `rgba(56, 189, 248, 0.35)` | Selected citation / active workspace / streaming card rim |
| `--text-primary` | `#f1f5f9` | Headings & primary body copy (`> 14:1` on `#070b19`) |
| `--text-secondary` | `#cbd5e1` | Secondary labels & metadata (`> 10:1`) |
| `--text-muted` | `#94a3b8` | Timestamps, hints, counts (`> 5.5:1` WCAG AA) |
| `--accent` | `#38bdf8` | Primary cyan-blue orbital highlight (links, active icons, ring glow) |
| `--accent-primary` | `#4f46e5` | Primary CTA fill (`#4f46e5` -> `#6366f1` hover, white text `#ffffff`, `> 5.9:1`) |
| `--accent-violet` | `#818cf8` | Secondary orbital/AI state accent (reranking, index badges) |
| `--accent-ring` | `rgba(56, 189, 248, 0.25)` | Keyboard `focus-visible` halo |
| `--status-success-*` | `bg: rgba(16, 185, 129, 0.14)` / `text: #6ee7b7` / `border: rgba(52, 211, 153, 0.3)` | Indexed, feedback saved, verified |
| `--status-warning-*` | `bg: rgba(245, 158, 11, 0.14)` / `text: #fcd34d` / `border: rgba(251, 191, 36, 0.3)` | Cancelled turn, queued/processing, partial rejects |
| `--status-danger-*` | `bg: rgba(239, 68, 68, 0.14)` / `text: #fca5a5` / `border: rgba(248, 113, 113, 0.32)` | Failed ingestion, errors, delete confirmation |
| `--status-info-*` | `bg: rgba(56, 189, 248, 0.14)` / `text: #7dd3fc` / `border: rgba(56, 189, 248, 0.3)` | Citation pills, stage telemetry |

### 3.2 Typography & Spacing
- **Fonts:** Keep `--font-sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif` and `--font-mono: "JetBrains Mono", "Cascadia Code", ui-monospace, monospace` (system-installed clean stack; zero blocking external font network requests in offline/sandboxed runs).
- **Scale & Rhythm:** `11px` uppercase tracked labels (`0.06em`) for rail headers, `12px–13px` dense metadata/controls (`font-variant-numeric: tabular-nums` for counts/pages/sizes), `14px` body & chat copy (`line-height: 1.6` in Markdown), `18px–24px` tight `letter-spacing: -0.02em` headings.
- **Glass Surfaces:** `.glass-panel` uses `background: var(--bg-surface); backdrop-filter: blur(14px); border: 1px solid var(--border-default); box-shadow: 0 12px 32px rgba(2, 6, 23, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.05);` with clean solid fallback for browsers without `backdrop-filter`.

---

## 4. Screen-by-Screen Redesign Plan

To preserve `/` compatibility (and existing `authWorkspace.test.tsx` flows) while giving every screen room to breathe, the authenticated `WorkspacePage` shell hosts a **Unified Multi-View Space Shell** with clean view switching (`Dashboard`, `Chat`, `Documents`, `Workspaces`, `Settings`) synced cleanly with React Router routes (`/`, `/dashboard`, `/documents`, `/workspaces`, `/settings`) — where `/` opens the active workspace's **Chat** (or **Dashboard** when `?view=dashboard` / top nav click; keeping `/` as the workspace chat + sidebar ensures zero regressions for existing tests and immediate utility).

### Screen 0 — Authentication (`/login`)
- **Layout:** Centered glass card (`max-width: 420px`) floating over the `CosmicBackdrop` ringed-planet horizon (`Ref 4` inspiration).
- **Visual Details:** Orbital glyph emblem for DocuMind, crisp dark glass input fields with cyan focus rings, subtle mode toggle (`Sign in` / `Create account`), preserved form labels (`Email address`, `Password`), validation, and error banner.

### Screen 1 — Dashboard (`Workspace Overview`)
- **Layout (Ref 1 HUD inspiration):**
  - **Top Telemetry Hero:** Compact glass banner displaying active workspace name, `index_version`, role (`owner`/`member`), quick CTAs (`+ Upload Documents`, `Ask Workspace AI`), and a subtle right-side orbital planet accent behind the hero edge.
  - **4-Card Telemetry Strip (real derived data only):**
    1. *Documents:* Total files (`docsQuery.data?.total ?? 0`) + indexed count.
    2. *Index Health:* Count of `indexed` vs `queued`/`processing` vs `failed` documents + current `index_version`.
    3. *Conversations:* Active thread count (`conversationsQuery.data?.total ?? conversations.length`).
    4. *Ground-Truth Mode:* Quick status indicator (e.g., `Hybrid BM25 + Vector + Rerank`).
  - **Two-Column Lower Grid:**
    - *Left:* **Quick Hybrid Search Preview** (optional read-only query box using existing `POST /workspaces/{id}/search` or instant jump to Chat with prefilled question) + **Recent Conversations** (click to jump straight into thread).
    - *Right:* **Recent Documents & Pipeline Status** (showing live `queued`/`processing`/`failed` badges, quick `Retry` or `Open Library`).

### Screen 2 — Workspace Management
- **Layout:** Accessible from top workspace switcher pill or dedicated `Workspaces` nav item.
- **Features (100% backed by existing APIs):**
  - Workspace grid cards displaying `name`, `role` badge, `index_version`, `created_at`, and `"Active"` cyan orbital border on the selected workspace.
  - Prominent inline/modal **"Create Workspace"** card (`POST /api/v1/workspaces`).
  - Active workspace actions: **"Switch to Workspace"** and **"Reindex Workspace"** (`POST /workspaces/{id}/reindex`) with loading/status feedback.
  - Honest scope note in UI/code: does not render unbacked rename/delete/member-invite controls since those endpoints do not exist yet.

### Screen 3 — Document Library & Upload Experience
- **Layout (Ref 3 inspiration — primary 2-pane library + right inspector):**
  - **Top Action Header:** Centered/structured library header with instant client-side search (`Filter by filename...`), status filter pills (`All`, `Indexed`, `In Progress`, `Failed`), and `Reindex workspace` action.
  - **Dropzone + Upload Telemetry:** Sleek dashed orbital dropzone supporting multi-file drag-and-drop (`PDF` / `DOCX`), animated cyan XHR progress bar, and structured partial-rejection error alerts.
  - **Document Card Grid / List:** Clean glass cards showing file-type badge (`PDF`/`DOCX`), filename, size, stage/status pill (`indexed`, `processing`, `queued`, `failed`), and inline error details on failed extractions.
  - **Right-Hand Document Inspector (or selected card actions):** Shows selected document metadata (`id`, `kind`, `size_bytes`, `status`, `stage`, `created_at`), `Download` (pre-signed URL), `Retry` (when failed), and two-step inline `Delete` confirmation (`Delete?` / `Confirm delete` / `Cancel`).
  - *Compatibility Note:* Retain `<DocumentsPanel workspaceId={...} />` as a clean reusable module rendered in both the full `Documents` view and (optionally) mobile/compact drawer so all existing unit tests in `documents.test.tsx` continue to pass cleanly.

### Screen 4 — AI Chat Interface
- **Layout (Ref 2 inspiration):**
  - **Top Context Bar:** Active workspace badge, current conversation title (or `"New conversation"`), quick toggle to open the right-hand **Citations Inspector**, and mobile navigation/drawer triggers.
  - **Message Stream (`max-width: 820px`):**
    - *Empty State:* Subtle orbital ring graphic + `"Ask your workspace"` prompt + 3 clickable starter prompts (only populated/helpful when documents exist; disabled/prompting upload when 0 indexed docs exist).
    - *User Turn:* Right-aligned translucent dark-blue glass card (`max-width: 78%`), crisp timestamp/sequence `#n`.
    - *Assistant Turn:* Full-width clean editorial prose (`SafeMarkdown` with dark-mode code blocks, tables, lists), live streaming stage pill (`Rewriting query...` → `Searching documents...` → `Reranking passages...` → `Generating...`), grounded status pill (`Verified · N citations` or `Insufficient evidence` warning), clickable `[1]` cyan citation pills, and `MessageFeedbackControls` styled in matching dark glass (`Helpful` / `Not helpful` + collapsible note editor).
    - *Cancelled Turn:* Restrained amber dashed glass notice (`Response cancelled — partial text was not saved`) with `Retry as new request` and `Dismiss`.
  - **Docked Composer:** Translucent floating bottom bar (`backdrop-filter: blur(16px)`) with multi-line textarea, keyboard shortcut hint (`Enter` to send · `Shift+Enter` newline), primary `Send` button, active `Stop` abort button while streaming, and `429 RATE_LIMITED` countdown banner.

### Screen 5 — Chat History & Conversation Management
- **Layout (Ref 2 left rail):**
  - **Sidebar Rail (`268px` desktop, collapsible to `68px` icon rail or slide-over on mobile):**
    - Brand header (`DocuMind` + orbital SVG mark) + collapse toggle.
    - Active Workspace `<select>` + `+ New` workspace trigger (preserving exact `aria-label="Active workspace"` and `+ New` label for accessibility & test continuity).
    - Primary `+ New Chat` CTA.
    - Primary view nav links: `Dashboard`, `Chat`, `Documents`, `Workspaces`, `Settings`.
    - **Conversation History List:** Instant client-side filter input (`Search conversations...`), grouped chronologically into `Today`, `Yesterday`, `Previous 7 Days`, and `Earlier` using `updated_at`, showing title, message count, active cyan-rimmed pill state, and optional `"Load more"` button if `total > items.length` (using Slice 9.3 pagination).
    - Pinned bottom user strip (`userEmail` + `Settings` shortcut + `Log out` button).

### Screen 6 — Citation & Source Preview Experience
- **Layout (Ref 3 right inspector inspiration):**
  - Persistent or toggleable right-hand **Source Inspector** (`360px` desktop, slide-over drawer `< 1120px`) dedicated cleanly to citations when in `Chat` (and document inspection when in `Documents`).
  - **Citation Cards:**
    - `[n]` cyan index badge, highlighted ring when selected via inline `[n]` pill click (`scrollIntoView` smooth), document filename, `Page X · Section: Y` metadata.
    - **Validated External Source Link:** Rendered when `citation.source_url` passes `sanitizeMarkdownUrl` (with clear `"Blocked unsafe external source URL"` fallback if invalid).
    - **Original File Download:** `"Download original"` button calling `getDocumentDownloadUrl` + `isSafeHttpUrl` check with loading & error alert states.
    - **Source Snippet Context:** Where `HybridSearch` or message citation metadata provides provenance (`page`, `heading`, `document_id`), render clean structured provenance cards; if future backend changes are ever approved, snippet excerpts could slot in cleanly without layout changes.

### Screen 7 — Settings & User Profile
- **Layout:** Clean two-column glass settings view accessible from the sidebar footer / topbar avatar:
  - **Account Profile Card:** Displays authenticated `UserResponse` (`email`, `id` monospace copyable, `status` badge `active`, `created_at` formatted date) and active session security note (`httpOnly` JWT cookie + CSRF origin protection active).
  - **Workspace Summary Card:** Lists memberships/roles (`owner`/`member`), `index_version`, and quick `Reindex workspace` action for the active workspace.
  - **Appearance & Accessibility Preferences (React memory state only — zero `localStorage`):** Toggle for `Reduced Cosmic Atmosphere` (solid obsidian background without orbital glow/stars) and `Compact Message Density`, respecting `prefers-reduced-motion` automatically.
  - **System Readiness Status (Optional Read-Only Check):** Optional `"Check API readiness"` button calling `GET /api/v1/health/ready` (non-sensitive dependency status: PostgreSQL, ChromaDB, Object Storage, Reranker — zero secrets exposed).

---

## 5. Component Reuse & Migration Strategy

Preserve all existing API, SSE, auth, and security modules untouched (`api/client.ts`, `api/sse.ts`, `api/types.ts`, `state/authContext.tsx`, `state/useAuth.ts`, `state/workspaceHooks.ts`, `utils/markdown.ts`, `components/SafeMarkdown.tsx`, `components/MessageFeedbackControls.tsx`).

| Component / Module | Strategy | Notes |
|---|---|---|
| `src/styles/tokens.css`, `global.css` | **Refactor in place** | Replace light palette with Orbital Obsidian tokens, glass panel utilities, dark Markdown styles, and responsive cosmic rules. |
| `src/components/CosmicBackdrop.tsx` | **New (pure SVG/CSS)** | Lightweight (`< 3 KB`), `aria-hidden="true"`, `pointer-events: none` ambient stars, soft nebula radial blurs, and subtle ringed planet silhouette. |
| `src/components/WorkspaceSidebar.tsx` | **Enhance in place** | Add nav view tabs (`Dashboard`, `Chat`, `Documents`, `Workspaces`, `Settings`), grouped conversation timeline, search filter, and pagination trigger while preserving existing labels (`Active workspace`, `+ New`, `+ New Chat`, `Log out`). |
| `src/components/DashboardView.tsx` | **New** | Space HUD overview composed from `useDocumentsQuery`, `useConversationsQuery`, and `activeWorkspace`. |
| `src/components/WorkspacesView.tsx` | **New** | Workspace directory, active switcher, inline creation, and reindex trigger. |
| `src/components/DocumentsPanel.tsx` | **Enhance in place** | Add search/status filter bar, grid/list layout responsiveness, and optional right-hand selected document inspector while keeping all existing upload/retry/delete-confirm/reindex behavior intact. |
| `src/components/ChatWorkspace.tsx` | **Enhance in place** | Restyle bubbles, stage telemetry, empty-state orbital prompts, and docked glass composer; keep `streamChat`, `AbortController`, `Idempotency-Key`, and `MessageFeedbackControls` logic unchanged. |
| `src/components/CitationPanel.tsx` | **Enhance in place** | Restyle dark glass citation cards, scroll-highlight active citation, preserve `sanitizeMarkdownUrl` and `isSafeHttpUrl` guards. |
| `src/components/SettingsView.tsx` | **New** | Read-only profile, active session security summary, appearance toggles (in-memory), and optional `/health/ready` check. |
| `src/pages/AuthPage.tsx`, `WorkspacePage.tsx`, `App.tsx` | **Enhance in place** | Mount `CosmicBackdrop`, support multi-view navigation (`/` default chat/workspace shell + `/dashboard`, `/documents`, `/workspaces`, `/settings` routes), preserve `/login` redirect guard. |

**Backward-Compatible API Client Extensions (Optional, Non-Breaking):**
- Extend `listConversations(workspaceId, limit = 50, offset = 0)` in `api/client.ts` (preserving default call `listConversations(workspaceId)` cleanly) to support `"Load more"` if `total > items.length`.
- Optional `getHealthReady()` in `api/client.ts` for the Settings diagnostics card.

---

## 6. Responsive Design Strategy

- **Desktop (`>= 1121px`):**
  - `268px` left navigation + grouped conversation rail (collapsible to `68px` icon rail on Chat/Documents).
  - Fluid center stage (`minmax(0, 1fr)`) with `820px` readable max-width for Chat and `1120px` max-width for Dashboard/Documents.
  - `360px` right inspector drawer when Citations or Document Inspector is open (collapsible cleanly so Chat/Documents can use full width when closed).
- **Tablet (`769px – 1120px`):**
  - Left rail narrows to `244px`; right Citations/Document Inspector becomes a smooth slide-over glass drawer (`transform: translateX(...)`).
- **Mobile (`<= 768px`):**
  - Single-column `100dvh` shell with sticky `54px` glass topbar (`Menu` left, workspace/view title center, `Inspector` right).
  - Left sidebar and right inspector become accessible slide-over drawers with backdrop scrim + `Escape` key close.
  - Composer stays pinned cleanly above mobile virtual keyboards; touch targets `>= 36px`.

---

## 7. Animation & Visual Asset Strategy

- **Zero External Media / Asset Dependencies:** All stars, nebula gradients, and ringed planets are rendered via crisp inline SVG + layered CSS `radial-gradient`s (`<CosmicBackdrop />`). Zero extra bundle weight or broken external URLs.
- **Restrained Motion Budget:**
  - Only GPU-composited properties (`transform`, `opacity`) for drawer slides (`200ms cubic-bezier(0.16, 1, 0.3, 1)`), subtle card hover elevation, and streaming stage pulse (`opacity` pulse on active stage dot).
  - Static or ultra-slow orbital drift (`>= 60s` subtle rotation only on decorative SVG ring when motion is allowed).
  - Full `@media (prefers-reduced-motion: reduce)` support disabling ambient motion and transitions immediately.

---

## 8. Minimal Phased Implementation Sequence

1. **UI-1 — Design System & Cosmic Shell (`tokens.css`, `global.css`, `CosmicBackdrop.tsx`, `AuthPage.tsx`):**
   - Establish Orbital Obsidian tokens, glass surface primitives, dark Markdown theme, ambient SVG/CSS planet backdrop, and redesigned `/login` screen.
2. **UI-2 — Navigation Shell, Sidebar & History Grouping (`App.tsx`, `WorkspacePage.tsx`, `WorkspaceSidebar.tsx`):**
   - Multi-view shell (`Dashboard`, `Chat`, `Documents`, `Workspaces`, `Settings`), grouped chronological conversations (`Today`/`Yesterday`/`Previous 7 Days`/`Earlier`), search filter, and optional `"Load more"` pagination.
3. **UI-3 — AI Chat & Citation Inspector (`ChatWorkspace.tsx`, `CitationPanel.tsx`, `MessageFeedbackControls.tsx`):**
   - Editorial dark-glass chat timeline, stage telemetry, starter prompts, docked glass composer, and enhanced Citation Inspector with smooth active-card highlight.
4. **UI-4 — Document Library & Workspace Management (`DocumentsPanel.tsx`, `WorkspacesView.tsx`, `DashboardView.tsx`):**
   - Full-stage Document Library with filename search, status pills, responsive grid + inspector, Workspace directory view, and Dashboard telemetry HUD.
5. **UI-5 — Settings & Profile (`SettingsView.tsx`) + Responsive Polish:**
   - Read-only profile/session security view, in-memory appearance toggles, optional `/health/ready` status widget, and tablet/mobile drawer + keyboard accessibility pass.
6. **UI-6 — Verification & Regression Gate:**
   - Update/add focused Vitest component tests for new views (`DashboardView`, `WorkspacesView`, `SettingsView`, grouped history, document filters) while verifying all existing 20 tests continue passing.
   - Run `tsc --noEmit`, `eslint .`, `vitest run`, and `vite build` (`dist/`), plus live visual verification in browser if local server is started.

---

**Ready for your review.** Once approved, I will begin strictly with **UI-1** (or your preferred sequence) without altering backend APIs or adding dependencies.
