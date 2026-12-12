# ADR-002: Phase 1 Authentication, Tenant Isolation, and Schema Integrity

- **Status:** Accepted
- **Date:** 2026-11-29
- **Context:** Phase 1 implements user authentication, workspace ownership/membership, and the core PostgreSQL schema (PRD §4, §9, §10.2, FR-19).

## Decisions

1. **Password Hashing (`pwdlib[argon2]` / Argon2id):**
   - Selected `pwdlib[argon2]` (Argon2id) over `passlib` because `passlib` is unmaintained and incompatible with Python 3.13+/3.14.
   - Missing-user login paths execute a precomputed dummy Argon2id check to prevent timing-based email enumeration.

2. **Session Transport & CSRF Defense:**
   - Short-lived HS256 JWT stored in an `httpOnly`, `SameSite=Lax` cookie (`documind_session`), `Secure` enforced in production (`ENVIRONMENT=production` or `DEBUG=false`).
   - Production startup strictly rejects missing, short (`< 32` chars), or placeholder `JWT_SECRET` values.
   - Because cookies are attached automatically by browsers, cookie-authenticated state-changing requests (`POST`, `PUT`, `PATCH`, `DELETE`) enforce `Origin` / `Referer` matching against `ALLOWED_ORIGINS` (`403 CSRF_ORIGIN_MISMATCH`).

3. **Case-Insensitive Email & Concurrent Registration:**
   - Emails are normalized lowercase in the repository and enforced at the PostgreSQL layer via a functional unique index `uq_users_email_lower ON users (lower(email))`.
   - Concurrent registration races hit SQLSTATE `23505` (`IntegrityError`), roll back cleanly, and return `409 Conflict` (`EMAIL_ALREADY_EXISTS`).

4. **Database-Level Tenant Integrity & 404 Isolation:**
   - `workspaces` + owner `memberships` rows are created in a single atomic transaction with `owner_id` taken strictly from the verified session.
   - `documents` carries `UNIQUE (id, workspace_id)` and `chunks` enforces a composite foreign key `(document_id, workspace_id) REFERENCES documents (id, workspace_id) ON DELETE CASCADE`, making cross-workspace chunk/document mismatches impossible at the database layer.
   - All workspace-scoped repository methods require `user_id` / `workspace_id`, and unauthorized or missing resources consistently return `404 NOT_FOUND`.
