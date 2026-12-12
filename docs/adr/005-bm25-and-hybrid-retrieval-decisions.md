# ADR-005: Phase 4 BM25 Lexical Index and Hybrid Retrieval (RRF) Decisions

- **Status:** Accepted
- **Date:** 2026-12-01
- **Context:** Phase 4 adds workspace-isolated BM25 lexical retrieval and combines it in parallel with ChromaDB dense retrieval via Reciprocal Rank Fusion (PRD §6.1–6.5, §14.3, §17.2).

## Decisions

1. **Custom Pure-Python Inverted-Index Okapi BM25 (`BM25LexicalIndex`):**
   - Implemented in `src/documind/retrieval/lexical.py` behind the `LexicalIndex` protocol with zero new third-party dependencies.
   - Builds workspace-isolated postings lists (`term -> [(doc_idx, tf), ...]`), document lengths, and IDF statistics (`k1 = 1.5`, `b = 0.75`) inside a bounded LRU cache (`BM25_MAX_WORKSPACES = 128`).
   - Discards raw chunk body strings immediately after tokenization so duplicate document text is not retained in RAM.
   - Identifier-preserving Unicode NFKC tokenization preserves exact technical identifiers and error codes (e.g., `NO_TEXT_LAYER`, `FR-17`, `ERR-9042-QUOTA`) as well as sub-tokens.

2. **Snapshot Consistency & Single-Flight Rebuild Synchronization:**
   - Rebuilds execute inside a single PostgreSQL `REPEATABLE READ READ ONLY` transaction reading both `workspaces.index_version` and active `chunks` (`deleted_at IS NULL AND status = 'indexed'`) from one consistent snapshot.
   - Cache invalidation (`invalidate`) and cache reads/rebuilds share a per-workspace `asyncio.Lock`.
   - Before publishing a rebuilt cache entry, the adapter verifies `workspaces.index_version` and the per-workspace invalidation epoch have not advanced; if stale, it retries cleanly instead of overwriting newer state.

3. **Parallel Hybrid Retrieval & Graceful Degradation (`HybridRetriever` + `rrf.py`):**
   - Dense (`DENSE_K = 30`) and BM25 (`BM25_K = 30`) branches execute concurrently via `asyncio.gather` using independent `AsyncSession` instances and bounded branch timeouts (`RETRIEVAL_BRANCH_TIMEOUT_SECONDS = 5.0`).
   - Deterministic Reciprocal Rank Fusion (`RRF_K = 60`, `FUSED_K = 40`) deduplicates per-branch and fused chunk IDs while preserving `dense_rank`, `dense_score`, `bm25_rank`, and `bm25_score` provenance.
   - Single-branch failures degrade cleanly (`degraded_branches`), whereas dual-branch failure raises `ServiceUnavailableError` (`503 RETRIEVAL_UNAVAILABLE`) rather than masking outage as an empty result.

4. **PostgreSQL Authoritative Re-Check & Lifecycle Sync:**
   - Every final candidate returned by `HybridRetriever` and `POST /api/v1/workspaces/{workspace_id}/search` must pass `DocumentRepository.verify_active_chunks_with_source` enforcing `workspace_id`, `documents.deleted_at IS NULL`, and `documents.status = 'indexed'`, preserving fused order and returning `filename`, `source_url`, `page`, and `heading`.
   - Soft-delete (`request_delete`) and re-chunking re-index (`finalize_reindex_document`) increment `workspaces.index_version` alongside `finalize_document_indexed`, `complete_document_deleted`, and `try_activate_workspace_embedding`.
