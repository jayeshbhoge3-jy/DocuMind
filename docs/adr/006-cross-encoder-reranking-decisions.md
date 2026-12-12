# ADR-006: Phase 5 Cross-Encoder Reranking Decisions

- **Status:** Accepted
- **Date:** 2026-12-01
- **Context:** Phase 5 adds cross-encoder reranking behind `documind.domain.ports.Reranker` to improve relevance ordering of PostgreSQL-verified hybrid RRF candidates and prepare citation-numbered context passages for Phase 6 (without implementing LLMs or LangGraph yet).

## Decisions

1. **ONNX Runtime via `fastembed` (`TextCrossEncoder`) vs. PyTorch `sentence-transformers`:**
   - Selected `fastembed>=0.9.0,<1.0` (`onnxruntime` CPU execution) wrapped in `FastEmbedReranker` behind the `Reranker` protocol (`RERANKER_PROVIDER=fastembed|fake`).
   - Rationale: `onnxruntime` ships compact Python 3.14 (`cp314`) wheels (~16–26 MB) with single-index `uv.lock` / `requirements.lock --require-hashes` reproducibility across Windows and `python:3.14-slim`, avoiding multi-GB PyTorch CUDA wheels and fitting CPU/memory budgets. `SentenceTransformerReranker` can be swapped in behind `Reranker` later if dedicated GPU nodes are introduced.
   - Proposed MVP candidate model: `Xenova/ms-marco-MiniLM-L-6-v2` (~80–90 MB ONNX, Apache-2.0, CPU batched inference), configurable server-side via `RERANKER_MODEL` (never client-controlled).

2. **Raw Logits for Ranking vs. Sigmoid Display & Server-Controlled Evidence Threshold:**
   - `TextCrossEncoder.rerank()` returns unbounded raw logits (`float` scalars).
   - `FastEmbedReranker` preserves raw logits as the primary ranking score (`Passage.score`, `RerankedHitDTO.rerank_score`).
   - Optional logistic Sigmoid mapping (`rerank_score_normalized`) is computed strictly for display monotonicity in `(0, 1)` and is explicitly **not** a calibrated probability.
   - Ranking and evidence sufficiency are separated: `RERANK_MIN_SCORE` defaults to `None` until calibrated on the Phase 5 calibration split, and remains strictly server-controlled (`Settings.rerank_min_score`).

3. **Leak-Proof Bounded Execution & Explicit Lifecycle State Machine:**
   - Inference executes inside a dedicated `ThreadPoolExecutor(max_workers=RERANKER_MAX_CONCURRENCY)` with fixed ONNX `threads`, `RERANKER_MAX_CHARS` input capping, and a sticky pending-slot counter decremented exclusively in `exec_future.add_done_callback(...)` upon actual thread completion so timed-out requests never release capacity prematurely.
   - Timeout cancels only the outer waiter (`asyncio.shield`), documenting honestly that running C++ `onnxruntime` kernels complete in the background while admission control sheds overload cleanly to RRF fallback.
   - Explicit `loading | ready | failed` lifecycle states keep `/health/live` immediately responsive during startup preload, guard model publication atomically, and expose reranker health on `/health/ready` (`RERANKER_REQUIRED_FOR_READY=false` default).

4. **Authorization & Privacy Boundaries:**
   - PostgreSQL `verify_active_chunks_with_source` runs strictly **before** reranking.
   - Post-rerank validation rejects unknown or duplicated `chunk_id`s against the pre-authorized candidate dictionary; reranker scores never confer authorization.
   - Raw query text and chunk bodies are omitted from structured logs.
   - `POST /api/v1/workspaces/{workspace_id}/search` keeps `rerank=false` as default for Phase 4 backward compatibility.
