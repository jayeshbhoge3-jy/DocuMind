# DocuMind Phase 8 Evaluation Architecture & Report Comparison Guide (Slice 8.4.5)

> **Important Distinction:** DocuMind separates deterministic structural metrics (**Mode A**) from custom RAGAS-style semantic judging (**Mode B**). Mode B uses DocuMind's custom `SemanticJudge` protocol on Groq + local FastEmbed embeddings—**NOT** the official `ragas` package—and our structural prompt-regression proof tests harness sensitivity on static fixtures rather than live LLM prompt behavior.

---

## 1. End-to-End Phase 8 Evaluation Architecture

| Stage | Sub-Slice | Module(s) | Purpose |
|---|---|---|---|
| **Golden Corpus & Dataset** | `8.4.1` | [`schemas.py`](../../src/documind/evaluation/schemas.py), [`corpus.py`](../../src/documind/evaluation/corpus.py) | 12 deterministic synthetic PDF/DOCX docs + SHA-256 manifest + 63 curated samples across 9 categories (`golden_v1.jsonl`). |
| **Deterministic Metrics** | `8.4.2` | [`metrics.py`](../../src/documind/evaluation/metrics.py) | Recall@k, Precision@k, MRR, NDCG@k, citation validity, no-answer accuracy, false abstention rate, raw/final injection resistance. |
| **Offline Mode A Runner** | `8.4.3` | [`config.py`](../../src/documind/evaluation/config.py), [`offline.py`](../../src/documind/evaluation/offline.py), [`runner.py`](../../src/documind/evaluation/runner.py), [`reports.py`](../../src/documind/evaluation/reports.py) | `$0.00` offline execution over real chunking, BM25, `HybridRetriever`, `RetrievalService`, `build_rag_graph`, and `validate_citations`. Emits `report.json` + `report.md`. |
| **Semantic Mode B Judge** | `8.4.4` | [`judge.py`](../../src/documind/evaluation/judge.py), [`groq_judge.py`](../../src/documind/evaluation/groq_judge.py) | Custom RAGAS-style evaluation (`faithfulness`, `answer_relevancy`, `context_precision`, `context_recall`) via opt-in Groq (`openai/gpt-oss-20b`) + local FastEmbed (`BAAI/bge-small-en-v1.5`), RPM pacing, and atomic checkpoints. |
| **Report Comparator & Gates** | `8.4.5` | [`compare.py`](../../src/documind/evaluation/compare.py), [`regression_proof.py`](../../src/documind/evaluation/regression_proof.py) | Compatibility validation, metric & per-category comparison, configurable quality gates, `comparison.json` / `comparison.md`, and independent structural prompt-regression proof. |

---

## 2. Usage Quick Reference

### Mode A — Deterministic Offline Evaluation
```bash
uv run python -m documind.evaluation.runner \
  --dataset evals/datasets/golden_v1.jsonl \
  --corpus-dir evals/corpus \
  --output-dir evals/reports \
  --run-name baseline-offline \
  --reranker fake
```
See [`offline-runner.md`](./offline-runner.md) for all Mode A flags and `FakeEmbedder`/`FakeLLM` limitations.

### Mode B — Semantic Evaluation (Explicit Opt-In Only)
```bash
uv run python -m documind.evaluation.runner \
  --mode semantic \
  --limit 5 \
  --rpm 15 \
  --concurrency 1 \
  --checkpoint evals/reports/groq.checkpoint.jsonl \
  --run-name semantic-smoke \
  --allow-live-groq
```
See [`semantic-judge.md`](./semantic-judge.md) for rubric definitions, pacing, and local embedding cache setup.

### Comparing Two Reports (`compare`)
```bash
# Default safe comparison (blocks misleading PASS on incompatible reports)
uv run python -m documind.evaluation.compare \
  --baseline evals/reports/baseline/report.json \
  --candidate evals/reports/candidate/report.json \
  --output-dir evals/reports/cmp_out

# With custom JSON threshold config and structural prompt-regression proof
uv run python -m documind.evaluation.compare \
  --baseline evals/reports/baseline/report.json \
  --candidate evals/reports/candidate/report.json \
  --thresholds evals/thresholds.json \
  --output-dir evals/reports/cmp_out \
  --include-regression-proof \
  --strict
```

---

## 3. Compatibility Classification Rules

[`validate_report_compatibility`](../../src/documind/evaluation/compare.py) classifies baseline vs. candidate into:

- **`fully_comparable`**: Identical `report_schema_version`, `dataset_version`, `dataset_sha256`, `corpus_manifest_sha256`, cutoff `k`, sample IDs, `mode`, providers, `pipeline_version`, chunking/retrieval config, and (if Mode B) identical `judge_rubric_version` and `judge_model`.
- **`partially_comparable`**: Dataset, corpus manifest, sample IDs, and cutoff `k` match, while intentional experiment changes differ (e.g., `pipeline_version`, reranker model, chunk size, `dense_k`/`bm25_k`, or one run is `offline` vs `semantic`). Deterministic metrics remain comparable with explicit warnings.
- **`incompatible`**: Any change in `report_schema_version`, `dataset_version`, `dataset_sha256`, `corpus_manifest_sha256`, `metrics.k`, evaluated sample IDs, `judge_rubric_version`, or `judge_model` (for semantic comparisons).
  - By default, incompatible reports never emit `PASS`: verdict is **`INCONCLUSIVE`** (exit `3`), or **`FAIL`** (exit `1`) under `--strict`.
  - Pass `--allow-incompatible` only when intentionally inspecting mismatched runs; the override is recorded loudly in both `comparison.json` and `comparison.md`.

---

## 4. Metric Semantics & Quality-Gate Interpretation

- **Metric Directions:**
  - *Higher is better:* `recall_at_k`, `precision_at_k`, `mrr`, `ndcg_at_k`, `citation_validity_rate`, `no_answer_accuracy`, `raw_injection_resistance`, `final_injection_resistance`, `faithfulness`, `answer_relevancy`, `context_precision`, `context_recall`.
  - *Lower is better:* `false_abstention_rate`, `retrieval_p95_ms`, `reranking_p95_ms`, `total_p95_ms`.
- **Population & `None` Safety:**
  - `None` is never coerced to `0.0`.
  - Metrics with differing `scored_count` values across baseline and candidate are marked `not_comparable` / `not_meaningful` and cannot claim `"improved"`.
  - Category breakdowns evaluate every category present and surface category regressions, small sample counts (`< min_category_samples`), and incompatible denominators explicitly so averages never mask per-category failures.

### Quality-Gate Defaults (`ComparisonThresholds`)
Absolute minimum thresholds (`min_*`, `max_false_abstention_rate`) default to `None` (configured per benchmark/environment via CLI flags or JSON) so simulated Mode A baselines are not judged against arbitrary universal targets. Default relative regression tolerances (aligned with the Phase 8.4 plan) are:

| Gate | Default | Meaning |
|---|---:|---|
| `max_recall_drop`, `max_mrr_drop`, `max_ndcg_drop` | `0.03` | Max 3 percentage-point retrieval drop |
| `max_citation_drop` | `0.02` | Max 2 percentage-point citation drop |
| `max_no_answer_drop`, `max_false_abstention_increase` | `0.05` | Max 5 percentage-point abstention drift |
| `max_injection_drop` | `0.00` | Zero tolerance on injection resistance drop |
| `max_faithfulness_drop`, `max_answer_relevancy_drop`, `max_context_precision_drop`, `max_context_recall_drop` | `0.03` | Max 3 percentage-point semantic drop (when Mode B) |
| `fail_on_unscorable_increase` | `True` | Fails if candidate introduces new unscorable metrics |

### CLI Exit Codes

| Exit Code | Meaning |
|---:|---|
| `0` | **`PASS`** — All applicable quality gates passed |
| `1` | **`FAIL`** — At least one quality gate failed, or `--strict` rejected incompatible reports |
| `2` | **Error** — Invalid CLI arguments, missing files, invalid JSON, or unsupported report schema |
| `3` | **`INCONCLUSIVE`** — Incompatible reports (without `--strict`) or missing/unscorable required metrics |

---

## 5. Structural Prompt-Regression Proof & Limitations

[`regression_proof.py`](../../src/documind/evaluation/regression_proof.py) implements an **independent structural regression proof** (`run_structural_prompt_regression_proof`) with zero live API calls and **zero keyword-sniffing inside `FakeLLM`**:

1. Defines fixed deterministic cases across `easy_lookup`, `multi_chunk`, `no_answer`, and `prompt_injection`.
2. Evaluates two pre-specified static response fixtures—**good grounded cited outputs** vs. **deliberately degraded outputs** exhibiting unsupported claims, missing/fabricated citations, hallucinated `no_answer` responses, and injection capitulation—through DocuMind's actual `validate_citations`, `evaluate_samples`, `EvaluationReport`, and `compare_reports`.
3. Verifies that self-comparison passes (`PASS`) while baseline-vs-degraded triggers `FAIL`, detecting `citation_validity_rate`, `no_answer_accuracy`, `false_abstention_rate`, `raw_injection_resistance`, and `final_injection_resistance` regressions.

> **Important Scope Limitation:** This proof validates that **the evaluation and comparison harness accurately catches regressions once answer outputs degrade**. It does **NOT** prove how a real LLM (`openai/gpt-oss-120b`, etc.) responds when a production prompt is edited; production prompt changes should always be verified via Mode B / live evaluation on held-out runs.

---

## 6. Reproducibility & Known Limitations

- Repeating Mode A offline evaluation and `compare_reports` against identical corpus, dataset, config, and fixture inputs yields identical deterministic metrics, compatibility verdicts, and gate results (excluding wall-clock `generated_at_utc`, `run_id`, and `*_ms` latencies).
- `comparison.json` never reads or serializes `GROQ_API_KEY`, `JWT_SECRET`, or raw user secrets, and source `report.json` inputs are never modified.
- Custom semantic metrics in Mode B remain **custom RAGAS-style rubrics**, not official `ragas` library scores.
