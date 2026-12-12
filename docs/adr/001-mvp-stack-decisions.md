# ADR-001: MVP Stack and Architecture Decisions

- **Status:** Accepted
- **Date:** 2026-11-28
- **Context:** DocuMind PRD v2.0 (§3.4, §15.2, §17.2) defines ten core architectural decisions so implementation can proceed without ambiguity.

## Decisions

| Area | Decision | Rationale | Revisit When |
|------|----------|-----------|--------------|
| Architecture | Modular monolith (FastAPI) + separate background worker process | Lowest operational cost; ingestion and query workloads still scale independently | Traffic or team size requires service extraction |
| Auth | Email/password (Argon2) + short-lived JWT in `httpOnly` cookie | Unblocks every route; easy to swap behind auth dependency | Enterprise SSO or social login is required |
| Job queue | PostgreSQL `ingestion_jobs` table with `FOR UPDATE SKIP LOCKED` | Transactional with `documents` row; avoids hosting Redis | Queue depth or latency exceeds PostgreSQL capacity |
| ChromaDB mode | Client-server HTTP mode (`chroma run`) | Embedded `PersistentClient` is SQLite-backed and unsafe for concurrent API + worker access | Multi-instance load or index outgrows single disk |
| ChromaDB layout | One collection per workspace and embedding version (`ws_<uuid>_<embver>`) | Tenant isolation by construction; workspace deletion drops the collection | Collection count limits become a bottleneck |
| BM25 index | In-memory per workspace rebuilt from PostgreSQL on `index_version` change | Simple and fast at 500+ doc scale; no second persistence problem | Rebuild latency or multi-instance memory requires PostgreSQL FTS / ParadeDB |
| PDF extraction | `pypdf` or `pdfplumber` page by page | PyMuPDF is AGPL-licensed; avoid license conflict | Commercial license obtained or OCR required |
| DOCX / HTML extraction | `python-docx` (heading paths), `httpx` + `trafilatura` (SSRF-safe) | Clean citation references (headings / URL) | Complex table extraction needed |
| Chunking | Recursive splitter, ~512 tokens, 64 overlap, per page or heading section | Clean citations without crossing boundaries | Golden set evaluation shows better size |
| LangChain scope | Loaders, splitters, and model wrappers behind domain adapters only | Prevents vendor/framework types from leaking into `domain/` | N/A |
| Frontend | React + TypeScript + Vite; `fetch` streaming for SSE | `EventSource` cannot `POST` a body or send auth headers | N/A |
| Engineering tooling | `ruff`, `mypy`, `pytest`, Docker Compose, GitHub Actions, `pip-audit`, `gitleaks` | Standard, reproducible quality and security gates | N/A |
