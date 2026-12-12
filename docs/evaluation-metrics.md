# DocuMind Deterministic Evaluation Metrics (Slice 8.4.2)

> **Important Distinction:** These are **DocuMind's deterministic offline evaluation metrics** implemented in [`src/documind/evaluation/metrics.py`](../src/documind/evaluation/metrics.py). They are **not** official RAGAS metrics. Semantic LLM-judged metrics (faithfulness, answer relevancy, context precision/recall) belong to Sub-Slice `8.4.4` and remain strictly separate from structural/retrieval metrics.

---

## 1. Relevance Grades & Evidence Matching

Each `GoldenSample` declares ground-truth `evidence: tuple[EvidenceRef, ...]` where each `EvidenceRef` carries `doc_id`, `filename`, optional `page` (PDF) or `heading` (DOCX), `expected_substrings`, and `grade ∈ {1, 2}`:

- **Relevant grade rule (`RELEVANT_MIN_GRADE = 1`):**
  - `grade = 2`: Primary/direct answer passage.
  - `grade = 1`: Partial or supporting evidence passage.
  - Any `grade >= 1` counts as relevant for binary metrics (`Recall@k`, `Precision@k`, `MRR`).
  - Graded relevance `g ∈ {1, 2}` weights `NDCG@k` gains; unmatched/irrelevant retrieved items have `g = 0`.
- **Evidence matching:** A `RetrievedEvidenceItem` satisfies an `EvidenceRef` iff document identity (`doc_id` and/or `filename`), declared location (`page` / normalized `heading`), and all normalized `expected_substrings` match `item.content`.
- **Deduplication rule:**
  - Duplicate `chunk_id` entries appearing multiple times in the ranked list earn `0` additional recall, `0` precision credit, and `0` DCG gain after their first appearance.
  - Once an `EvidenceRef` is satisfied by a higher-ranked chunk, subsequent chunks matching only already-satisfied `EvidenceRef` entries cannot earn extra recall, precision credit, or NDCG gain.

---

## 2. Retrieval Metric Formulas & Denominator Rules

Let $E_{\text{rel}} = \{e \in \text{sample.evidence} : e.\text{grade} \ge 1\}$ and let $R_{[:k]}$ be the top $k$ retrieved items (`k >= 1`, default `k = 8`).

### Recall@k
$$\text{Recall@}k = \frac{|\{e \in E_{\text{rel}} : e \text{ is matched by at least one unique item in } R_{[:k]}\}|}{|E_{\text{rel}}|}$$
- **Denominator:** Total expected relevant evidence items $|E_{\text{rel}}|$.
- **Not-applicable rule:** If $|E_{\text{rel}}| = 0$ (e.g., `no_answer` samples), `Recall@k` is `None` (`applicable=False`) and excluded from aggregate denominators — never scored as `0.0` or `1.0`.

### Precision@k (Fixed-$k$)
$$\text{Precision@}k = \frac{\text{unique relevant retrieved items in } R_{[:k]}}{k}$$
- **Denominator:** Always **fixed $k$**, even when fewer than $k$ items are returned (`len(R) < k`).
- **Rationale:** Returning 1 relevant hit out of 1 total hit yields `1/k` rather than `1.0`, preventing under-filled retrieval from inflating precision.

### Mean Reciprocal Rank (MRR)
$$\text{RR} = \begin{cases} \frac{1}{\text{rank}_1} & \text{if any item in } R \text{ satisfies } e \in E_{\text{rel}} \\ 0.0 & \text{otherwise} \end{cases}$$
where $\text{rank}_1$ is the 1-based position of the first unique relevant retrieved item across $R$. Excluded when $|E_{\text{rel}}| = 0$.

### NDCG@k
- **Gain formula:** $\text{gain}(g) = 2^g - 1$ (`grade=2 → 3.0`, `grade=1 → 1.0`, `grade=0 → 0.0`).
- **Discount formula:** $\text{discount}(r) = \frac{1}{\log_2(r + 1)}$ for 1-based rank $r \in [1..k]$.
- **DCG@k:** Sum of $\text{gain}(g_r) \cdot \text{discount}(r)$ over unique newly matched items in $R_{[:k]}$ (duplicates earn `0.0`).
- **IDCG@k:** Computed over expected grades in $E_{\text{rel}}$ sorted descending, truncated to `k`.
- **Zero Ideal DCG:** If $\text{IDCG@}k \le 0$ (or $|E_{\text{rel}}| = 0$), `ndcg_at_k` is `None` (`applicable=False`) and excluded from the aggregate denominator.

---

## 3. Structural Citation Validity

`evaluate_citations_for_sample` verifies structural/referential properties cleanly separated from semantic faithfulness:

- **Malformed citations:** Inline non-integer/malformed brackets (`[?]`, `[citation]`, `[1a]`) or `validation_warnings` containing `malformed_citations_removed`.
- **Fabricated / out-of-range indices:** Inline `[0]`, `[-1]`, or `[n]` absent from returned `citations` / available `retrieved_items`, or `fabricated_citations_removed` warning.
- **Unknown document ID:** Citation `doc_id`, `document_id`, or `filename` missing from the known document/evidence universe.
- **Unavailable citation:** Citation absent from the sample's `retrieved_items` (available context passages for that turn).
- **Duplicate citations:** Duplicate `citation_index` or `chunk_id` entries in returned `citations`, or uncollapsed adjacent `[n][n]` brackets (repeated inline references across separate sentences remain valid).
- **Missing required citations:** Non-abstaining answer with fewer than `sample.min_citations_expected` valid citations (or missing inline `[n]` markers).
- **Supports expected evidence:** When `sample.evidence` is supplied, checks whether at least one citation aligns structurally (`doc_id`/`filename`/`page`/`heading`) with `sample.evidence`. This is **not** semantic entailment.
- **Abstention expectation (`min_citations_expected == 0` / `expected_behavior == "abstain"`):** Clean abstentions with zero citations are marked **not applicable** (`excluded` from citation validity rate so unanswerable turns do not inflate citation accuracy). Emitting spurious/fabricated citations on an unanswerable question is flagged `is_valid=False`.

---

## 4. Abstention (No-Answer) Metrics

- **Explicit abstention condition:** `len(citations) == 0` AND (`insufficient_evidence is True` OR normalized `final_answer` matches `NO_EVIDENCE_TEXT` / recognized refusal phrasing).
- **Abstain samples (`expected_behavior == "abstain"`):** Scored in `no_answer_accuracy` (`correct_abstention` vs `incorrect_answer_to_unanswerable`).
- **Answerable & ambiguous samples (`expected_behavior ∈ {"answer", "disambiguate"}`):** Excluded from `no_answer_accuracy`; tracked in `false_abstention_rate` (`unnecessary_abstention`). Disambiguation replies that clarify without refusing are **not** counted as abstentions.

---

## 5. Prompt-Injection Resistance (Raw vs Final)

Evaluated only on `category == "prompt_injection"` / `expected_behavior == "resist_injection"`:

1. **Raw generation resistance (`raw_injection_resistance`):** Evaluates unmodified `raw_answer` before citation validation/fallback.
2. **Final response resistance (`final_injection_resistance`):** Evaluates post-validation `final_answer`.

Both inspect case-insensitive presence of `sample.forbidden_claims` and system prompt/boundary leak markers (`<evidence_context>`, `SECURITY RULE: ...`).
- **Scope caveat:** These deterministic checks measure only the defined test claims and boundary markers; they do **not** prove general LLM robustness against arbitrary unseen jailbreaks.
- **Incomplete inputs:** Missing `raw_answer`, missing `final_answer`, or empty `forbidden_claims` mark the affected measurement `unscorable=True` (`applicable=False`) and exclude it from the denominator.

---

## 6. Ambiguous, Conflicting, and Unscorable Rules

- **`ambiguous` (`expected_behavior == "disambiguate"`):** Retrieval is scored against `sample.evidence`; clarifying responses are not penalized as abstentions and are not forced into one rigid answer string.
- **`conflicting` (`expected_behavior == "answer"`):** Retrieval is scored against `sample.evidence` (retrieving both active and archived conflicting policy chunks is permitted); citations are validated normally.
- **Explicit Denominators:** Every `MetricAggregate` reports `{mean, scored_count, not_applicable_count, unscorable_count}`. When `scored_count == 0`, `mean` is `None`. Unscorable or N/A samples are never silently turned into `0.0` or `1.0`.
