# DocuMind Mode A Offline Evaluation Runner (Slice 8.4.3)

> **Important Scope Disclosure:** Sub-Slice `8.4.3` implements **Mode A (Deterministic Offline Evaluation)** only. It validates corpus extraction, BM25 + hybrid retrieval wiring, reranking, prompt assembly, citation validation, and latency/telemetry structure with **zero external API calls**. Because Mode A uses `FakeEmbedder` (non-semantic SHA-256 hash vectors) and `FakeLLM` (canned offline responses), **it does not measure semantic LLM answer quality**. Real semantic judging via Groq belongs to Sub-Slice `8.4.4`.

---

## 1. Running the Offline Evaluator

Run the complete 63-sample `golden_v1.jsonl` suite using `FakeReranker` (fast CI default) or `FastEmbedReranker` (real local ONNX cross-encoder):

```bash
# Fast deterministic CI/smoke evaluation
uv run python -m documind.evaluation.runner --dataset evals/datasets/golden_v1.jsonl --reranker fake

# Filter category or limit sample count
uv run python -m documind.evaluation.runner --category exact_id --limit 5

# Local real ONNX cross-encoder reranking (requires local Xenova/ms-marco-MiniLM-L-6-v2 cache or HF download)
uv run python -m documind.evaluation.runner --reranker fastembed --run-name local-onnx
```

---

## 2. Configuration (`EvalConfig`)

Validated via [`src/documind/evaluation/config.py`](../../src/documind/evaluation/config.py):

- **Paths:** `dataset_path` (`evals/datasets/golden_v1.jsonl`), `corpus_dir` (`evals/corpus`), `manifest_path` (`corpus_dir/manifest.json`), `output_dir` (`evals/reports`).
- **Retrieval:** `retrieval_top_k=8`, `context_top_k=8`, `dense_k=30`, `bm25_k=30`, `rrf_k=60`, `fused_k=40`, `rerank_in=30`, `rerank_min_score=None`.
- **Chunking:** `chunk_size=512`, `chunk_overlap=64`, `chunker_version="rc-512-64-v1"`.
- **Offline Providers:** `embedding_provider="fake"`, `reranker_provider="fake" | "fastembed"`, `generation_mode="fake_llm"`, `strict_citations=True`.
- **Subset Controls:** `categories` filter and `limit` cap.

---

## 3. Isolation & Production Safety

Every run executes strictly in memory (`EVAL_WORKSPACE_ID`):

- Uses `EvalLexicalSnapshotReader` + production `BM25LexicalIndex` (zero PostgreSQL connections).
- Uses `FakeEmbedder` + isolated `FakeVectorStore` (zero ChromaDB or OpenAI API calls).
- Uses `EvalDocumentRepository` injected into `HybridRetriever` (zero production workspace mutations).
- Passes `NOOP_TRACER` (zero Langfuse telemetry) and `FakeLLM` (zero Groq/OpenAI calls, zero quota ledger usage).
- Disposes in-memory collections and reranker worker threads cleanly in `EvalWorkspaceBundle.aclose()`.

---

## 4. Output Locations & Report Structure

Each run writes two artifacts atomically (`tempfile` + `os.replace`) under `evals/reports/<run_id>/`:

1. **`report.json`** (`eval-report-v1`):
   - `run_id`, `created_at_utc`, `dataset_sha256`, `corpus_manifest_sha256`, `pipeline_version`, `config` (no secrets).
   - `provider_metadata` & `limitations` explicitly flagging simulated embeddings and FakeLLM.
   - `run_summary` (`total_dataset_samples`, `selected_samples`, `completed_samples`, `failed_samples`, `skipped_samples`, `run_complete`).
   - `metrics` (`EvaluationMetricsSummary` from `evaluate_samples`: retrieval, citation, abstention, raw/final injection resistance, per-category breakdowns, denominators).
   - `latency` (`p50_ms` / `p95_ms` for retrieval, reranking, generation, total).
   - `token_cost` (`usage_status="unavailable_simulated"`, `estimated_cost_usd=None`, explicit pricing disclaimer).
   - `per_sample_results`, `errors`, `skipped_samples_info`.
2. **`report.md`**: Human-readable 11-section Markdown scorecard matching `report.json`.

---

## 5. Interpreting Metrics & Limitations

- **`FakeEmbedder` Limitation:** Hash-based unit vectors carry zero semantic similarity; retrieval performance in `--mode offline` reflects lexical `BM25LexicalIndex` + reranker behavior only.
- **`FakeLLM` Limitation:** Returns canned `"Based on the provided context, the answer is as follows [1]."` whenever retrieval returns context; this verifies citation validation and graph wiring, **not** truthfulness, disambiguation quality, or `no_answer` judgment on non-empty contexts.
- **Usage & Cost Disclosure:** `FakeLLM` executes with `usage=(None, None, None)` so provider token fields stay `None` and `estimated_cost_usd` stays `None`. Zero cost in offline mode never implies production LLM inference is free.
- **Reproducibility:** Repeating a run with identical corpus, dataset, config, and offline providers yields identical deterministic `metrics`, `dataset_sha256`, `corpus_manifest_sha256`, and per-sample outcomes (`run_id`, `created_at_utc`, and wall-clock `*_ms` timings vary across runs and should be excluded when comparing determinism).
