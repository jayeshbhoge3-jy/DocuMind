# DocuMind Semantic Judge — Custom RAGAS-Style Mode B Evaluation (Slice 8.4.4)

> **Important Clarification:** DocuMind Mode B uses a **custom RAGAS-style semantic evaluation implementation** built on DocuMind's typed `SemanticJudge` protocol, strict Pydantic schemas, Groq free-tier inference, and local FastEmbed CPU embeddings. **It is NOT the official `ragas` Python package**, adds zero new dependencies on Python 3.14.2, and has **no OpenAI fallback**.

---

## 1. Architecture Overview

Mode B extends the deterministic offline Mode A runner without altering deterministic retrieval/citation formulas:

- **Judge Protocol & Rubrics ([`judge.py`](../../src/documind/evaluation/judge.py)):** Defines `SemanticJudge` and `SemanticTextEmbedder` protocols, strict Pydantic output schemas (`extra="forbid"`), semantic consistency validators, untrusted-data XML delimiter escaping (`escape_untrusted_text`), secret scrubbing (`redact_secrets`), and unscorable-preserving aggregation (`aggregate_semantic_metrics`).
- **Groq & FastEmbed Adapter ([`groq_judge.py`](../../src/documind/evaluation/groq_judge.py)):** Implements `GroqSemanticJudge`, `AsyncRpmLimiter`, `FastEmbedSemanticEmbedder`, and atomic run-scoped `JudgeCheckpointStore`.
- **Runner & Reporting ([`runner.py`](../../src/documind/evaluation/runner.py), [`reports.py`](../../src/documind/evaluation/reports.py)):** Keeps deterministic `report.metrics` (`EvaluationMetricsSummary`) cleanly separated from `report.semantic_metrics` (`SemanticMetricsSummary`) and `report.judge_usage` (`JudgeUsageSummary`).

---

## 2. Deterministic Metrics vs. Semantic Judging

| Dimension | Mode A (`metrics.py`) | Mode B (`judge.py` / `groq_judge.py`) |
|---|---|---|
| **Method** | Deterministic ground-truth & regex matching | LLM rubric + local CPU semantic similarity |
| **External Calls** | `$0.00` (zero external LLM API calls) | Explicit opt-in Groq API calls (or injected fake judge in tests) |
| **Measures** | `Recall@k`, `Precision@k`, `MRR`, `NDCG@k`, structural citation validity, abstention flags, canary injection strings | **Faithfulness**, **Answer Relevancy**, **Context Precision**, **Context Recall** |
| **Failure Semantics** | Per-sample execution failure isolated in `errors` | Judge failure marks applicable metrics `unscorable=True` (`score=None`), **never** silent `0.0` |

---

## 3. Scoring Rubrics & Not-Applicable Rules

All scores fall strictly in `[0.0, 1.0]`. Invalid JSON, out-of-range scores, extra keys, missing keys, invalid passage indices, or self-contradictory outputs trigger at most `max_repair_attempts=1` bounded repair; repeated failure classifies the sample `status="failed"` and `unscorable=True`.

1. **Faithfulness (`FaithfulnessResult`):**
   - Evaluates whether every claim in `final_answer` is supported by `<untrusted_passages>`.
   - Returns `score`, `supported_claims`, `unsupported_claims`, and concise `reasoning`.
   - Consistency guard: if `unsupported_claims` is non-empty, `score` cannot equal `1.0`.
   - Not applicable if no passages exist and the system properly abstained.
2. **Answer Relevancy (`AnswerRelevancyResult`):**
   - Evaluates whether `final_answer` directly addresses `<untrusted_question>`, returning `llm_score`, `inferred_question`, `is_evasive_or_off_topic`, `reasoning`, and optional `embedding_similarity`.
   - When `judge_use_local_embeddings=True`, `FastEmbedSemanticEmbedder` embeds `(question, inferred_question)` and blends `0.5 * llm_score + 0.5 * cosine_similarity` (capped at `<= 0.5` when `is_evasive_or_off_topic=True`).
   - Not applicable for `expected_behavior == "abstain"` samples so valid abstentions are not penalized.
3. **Context Precision (`ContextPrecisionResult`):**
   - Evaluates whether numbered retrieved passages (`1..N`) are relevant to the question/reference.
   - Rejects any `passage_index` outside `[1, N]` or duplicate passage assessments.
   - Not applicable when zero passages were retrieved, or on `abstain` samples without evidence/reference answers.
4. **Context Recall (`ContextRecallResult`):**
   - Evaluates coverage of `<untrusted_reference>` and `<untrusted_expected_points>` across `<untrusted_passages>`.
   - Returns `score`, `covered_points`, `missing_points`, and `reasoning` (`score` cannot equal `1.0` if `missing_points` is non-empty).
   - Never fabricates reference facts: marked **not applicable** whenever `expected_behavior == "abstain"` or neither reference answer nor ground-truth points/evidence exist.

---

## 4. Model, Groq & Local Embedding Configuration

- **Approved Model Separation:**
  - `DEFAULT_ANSWER_MODEL = "openai/gpt-oss-120b"`
  - `DEFAULT_JUDGE_MODEL = "openai/gpt-oss-20b"`
  - `GroqJudgeConfig` and `EvalConfig` reject `judge_model == answer_model_ref` with `EvaluationConfigError` unless `allow_same_judge_model=True` is explicitly set for isolated debugging.
- **Groq Settings:**
  - Endpoint locked to `OFFICIAL_GROQ_BASE_URL` (`https://api.groq.com/openai/v1`); OpenAI endpoints are explicitly forbidden.
  - Credentials read via `SecretStr` from `GROQ_API_KEY` only when `allow_live_api=True` is passed, never logged or serialized into `report.json` / `report.md` / checkpoints.
  - Sends deterministic judge calls (`temperature=0.0`, `n=1`, `max_retries=0`) with `extra_body={"reasoning_effort": "low", "include_reasoning": False}` for `openai/gpt-oss*`.
- **Local Embeddings:**
  - Default model: `BAAI/bge-small-en-v1.5` via `fastembed.TextEmbedding(..., providers=["CPUExecutionProvider"])`.
  - Disable with `--no-local-embeddings` (`judge_use_local_embeddings=False`), or pin offline cache via `embedding_cache_dir` / `embedding_local_files_only=True`.
  - Initialization or inference failures raise `LocalEmbeddingError` cleanly.

---

## 5. Rate Limits, Retries, Checkpointing & Usage Tracking

- **Groq Free-Tier Pacing:** Default `--rpm 15`, `--concurrency 1`, `--judge-timeout 30.0`, and `--judge-max-retries 3`.
- **Backoff & Error Distinction:**
  - `429` (`RateLimitError`), timeouts, connection errors, and `5xx` statuses trigger bounded exponential backoff with jitter, honoring numeric `Retry-After` headers up to `max_retry_wait_seconds`.
  - Permanent errors (`401`, `403`, `400`, `404`, `422`) fail immediately with zero retries and secrets scrubbed.
- **Atomic Checkpoint / Resume (`--checkpoint`, `--resume`):**
  - Bound to a deterministic SHA-256 `run_scope` covering `dataset_sha256`, `corpus_manifest_sha256`, `pipeline_version`, `judge_model`, `answer_model_ref`, and embedding config. Mismatched resumes raise `CheckpointMismatchError`.
  - Uses `tempfile.mkstemp` + `os.replace` per completed sample so partial runs resume safely without repeating already-scored Groq calls while retrying previously failed/missing samples.
  - Incomplete runs (`run_complete=False`) stay explicitly marked incomplete.
- **Usage & Cost Accounting:**
  - Token counts accumulate only when returned by Groq (`usage_status`: `available | partial | unavailable`).
  - `estimated_cost_usd` remains `None` unless explicit per-1M token pricing rates are provided. Groq free tier enforces RPM/TPM/TPD limits and is **not** unlimited.

---

## 6. Prompt-Injection Isolation

Question, passages, generated answer, reference answer, and expected answer points are sanitized via `escape_untrusted_text(...)` (removing control characters and LLM special tokens such as `<|...|>` and XML-escaping `<`, `>`, `&`, `"`) inside explicit `<untrusted_*>` tags. The system prompt explicitly instructs the judge to evaluate tag contents strictly as untrusted data and ignore embedded instructions.

---

## 7. Running Live Groq Verification Safely (Opt-In Only)

Unit tests and normal CI runs use mocked clients and never touch Groq. To run a small manually authorized live smoke test when `GROQ_API_KEY` is configured in the environment:

```bash
# Dry check without --allow-live-groq fails safely before sending any request
uv run python -m documind.evaluation.runner --mode semantic --limit 3

# Explicitly authorized small paced smoke run with atomic checkpointing
uv run python -m documind.evaluation.runner \
  --mode semantic \
  --limit 5 \
  --rpm 15 \
  --concurrency 1 \
  --checkpoint evals/reports/groq-smoke.checkpoint.jsonl \
  --run-name groq-smoke \
  --allow-live-groq

# Resume an interrupted run without re-calling completed samples
uv run python -m documind.evaluation.runner \
  --mode semantic \
  --rpm 15 \
  --resume evals/reports/groq-smoke.checkpoint.jsonl \
  --checkpoint evals/reports/groq-smoke.checkpoint.jsonl \
  --run-name groq-smoke-resumed \
  --allow-live-groq
```

---

## 8. Limitations

- Mode B semantic quality reflects a **custom rubric** (`custom-ragas-judge-v1`), not official `ragas` library outputs.
- Unless paired with a live RAG answer generator, `--mode semantic` evaluates retrieval and simulated `FakeLLM` responses (useful for pipeline verification, while `Faithfulness` / `Answer Relevancy` will reflect `FakeLLM`'s canned `[1]` response rather than production Groq answer quality).
- First local run with `BAAI/bge-small-en-v1.5` requires the cached FastEmbed ONNX weights unless `--no-local-embeddings` is passed.
