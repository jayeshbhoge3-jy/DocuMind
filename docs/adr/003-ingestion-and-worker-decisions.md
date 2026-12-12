# ADR-003: Phase 2 Ingestion, Upload Security, and Worker Lease Decisions

- **Status:** Accepted
- **Date:** 2026-11-29
- **Context:** Phase 2 introduces MinIO/S3 object storage, PDF/DOCX uploads, background worker ingestion, and deterministic chunking (PRD §5, §10.3, §15).

## Decisions

1. **Two-Pass Upload Preflight & Bounded Memory:**
   - `POST /api/v1/workspaces/{id}/documents` runs a request-level preflight pass using `SpooledTemporaryFile(max_size=2 MB)` (`<= 4` concurrent uploads via `asyncio.Semaphore`), enforcing `25 MB` per file and `50 MB` total request limits **before** writing any MinIO object or committing any DB row.
   - Once request size limits pass, valid files are accepted independently (`202 Accepted` with `documents[]` and `errors[]` for partial multi-file failures; exact `4xx` when single-file or all files fail).

2. **DOCX Zip-Bomb & XML/XXE Defense (`defusedxml`):**
   - Do not rely solely on `python-docx`'s internal `lxml` settings. Every `.xml` and `.rels` member in the DOCX archive is inspected via `ZipInfo` limits, streaming byte-counted decompression (`<= 100 MB`, `<= 100:1` ratio), and parsed through `defusedxml.ElementTree.fromstring` before `python-docx` opens the archive.

3. **Worker Leases, Ownership Guards & Active-Job Uniqueness (`0003`):**
   - `ingestion_jobs` tracks `locked_by` and `lease_expires_at` (`180s` lease, `60s` heartbeat renewal requiring unexpired lease + matching `locked_by`).
   - All chunk replacements, document status updates, and job completions acquire `SELECT ... FOR UPDATE` on the active unexpired job row first (`LeaseLostError` rolls back stale workers cleanly).
   - Partial unique index `uq_jobs_active_doc_kind` + `SELECT ... FOR UPDATE` on retry prevent concurrent duplicate active jobs.

4. **Phase 2 `documents.status = 'indexed'` Lifecycle Semantics:**
   - Preserves PRD §4.3 `ck_documents_status` without changing enum constraints: in Phase 2, `documents.status = 'indexed'` paired with `ingestion_jobs.stage = 'chunks_persisted'` and `chunks.embedding_model = 'pending'` signifies PostgreSQL text extraction and chunk persistence are complete. Phases 3–4 will hold `'processing'` until Chroma vector upsert and BM25 `index_version` increment succeed (`stage = 'indexed'`).

5. **Hash-Verified Reproducible Lockfiles:**
   - `uv.lock` is authoritative; `requirements.lock` and `requirements-dev.lock` retain SHA-256 hashes (`uv export --frozen`) and `Dockerfile` installs dependencies with `pip install --require-hashes`.
