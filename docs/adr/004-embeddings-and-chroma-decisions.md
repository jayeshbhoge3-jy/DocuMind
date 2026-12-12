# ADR-004: Phase 3 Embeddings, ChromaDB 0.5.23 Adapter, and Multi-Store Lifecycle

- **Status:** Accepted
- **Date:** 2026-11-29
- **Context:** Phase 3 connects the Phase 2 ingestion pipeline to embeddings and ChromaDB while maintaining PostgreSQL as the source of truth, preserving strict tenant isolation, and preventing concurrent ingestion/deletion races (PRD §4.2, §5.5–5.6, §6.3, §14.3, §17.2).

## Decisions

1. **Embedding Provider Abstraction (`OpenAIEmbedder` via `langchain-openai` + `FakeEmbedder`):**
   - `OpenAIEmbedder` in `src/documind/ingestion/embedder.py` wraps `langchain_openai.OpenAIEmbeddings` strictly inside the adapter layer (`text-embedding-3-small`, `dim=1536`, optional `EMBEDDING_BASE_URL`), with token- and count-bounded batching, `tenacity` retries on transient `429`/5xx/timeouts, strict vector validation (exact length, finite values, non-zero norm), and token/cost telemetry without logging secrets or chunk text.
   - `FakeEmbedder` provides deterministic unit-normalized vectors in `development` and `test`; startup settings reject `embedding_provider="fake"` and missing API keys in `production`.
   - No local FastEmbed or ONNX runtime dependencies are introduced in Phase 3.

2. **ChromaDB Client-Server Adapter (`chromadb/chroma:0.5.23` + Typed Async `httpx`):**
   - Keep the pinned `chromadb/chroma:0.5.23` service and implement `ChromaVectorStore` in `src/documind/retrieval/vector_store.py` using typed async `httpx` against `/api/v1` (verified live against `0.5.23` for `create`, `get`, `upsert`, `count`, `query`, `delete`, `dimension` inspection, and `InvalidDimension` handling).
   - Every workspace+embedding configuration maps to an isolated collection `ws_{workspace_uuid_hex}_{emb_tag}` (`<= 63` chars) with `hnsw:space: cosine`, explicit dimension validation prior to upsert, `workspace_id` `where` filters on queries, and PostgreSQL `deleted_at IS NULL AND status = 'indexed'` re-verification on all query hits.

3. **Two-Transaction Indexing Order (`Tx A -> Chroma -> Tx B`):**
   - Workers commit `documents.status = 'processing'` and new chunk metadata in PostgreSQL Tx A **before** deleting stale Chroma vectors, generating embeddings, or upserting new vectors.
   - PostgreSQL Tx B (`FOR UPDATE` on owned unexpired job + non-deleted document) atomically marks `status = 'indexed'`, updates chunk embedding metadata, and increments `workspaces.index_version` once per successful indexing operation.

4. **Document-Level Deletion Serialization:**
   - `DELETE /api/v1/documents/{id}` sets `deleted_at = now()`, `status = 'deleting'`, cancels queued ingest/reindex jobs, and enqueues a `'delete'` job (`202` idempotent; `404` cross-tenant).
   - Running worker heartbeats (`renew_lease`) abort on `deleted_at IS NOT NULL`, `claim_next_job` blocks claiming `'delete'` while an active `'ingest'`/`'reindex'` lease runs, and a PostgreSQL session advisory lock keyed by `document_id` serializes vector mutations against concurrent delete jobs so zombie vectors cannot be recreated after deletion.

5. **Two-Phase Re-indexing & Collection Retirement:**
   - `workspaces` tracks `active_embedding_model`, `active_embedding_version`, and `active_embedding_dim`. Re-indexing populates and verifies the new collection first before atomically flipping `workspaces.active_embedding_*` and retiring old collections, allowing reconciler audits to distinguish intentionally retained collections from true orphans.
