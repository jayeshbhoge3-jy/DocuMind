"""JSON and Markdown evaluation report serialization with atomic writes (Slices 8.4.3–8.4.4)."""

from __future__ import annotations

import os
import platform
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from documind.evaluation.config import EvalConfig
from documind.evaluation.judge import (
    JudgeUsageSummary,
    SemanticMetricsSummary,
    SemanticSampleMetrics,
)
from documind.evaluation.metrics import (
    EvaluatedCitation,
    EvaluationMetricsSummary,
    MetricAggregate,
    SampleEvaluationMetrics,
    compute_ranked_relevance_grades,
)
from documind.evaluation.offline import EvalWorkspaceBundle, OfflineSampleOutcome
from documind.evaluation.schemas import EvaluationCategory, ExpectedBehavior

REPORT_SCHEMA_VERSION = "eval-report-v1"


def compute_percentile(values: list[float], pct: float) -> float | None:
    """Compute nearest-rank percentile on finite floats (None when values empty)."""
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * pct)))
    return round(ordered[idx], 2)


class LatencyPercentiles(BaseModel):
    """p50/p95 latency summary in milliseconds for one stage."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    p50_ms: float | None = None
    p95_ms: float | None = None
    sample_count: int = 0


class LatencySummary(BaseModel):
    """Stage and end-to-end latency distributions across completed samples."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    retrieval: LatencyPercentiles
    reranking: LatencyPercentiles
    generation: LatencyPercentiles
    total: LatencyPercentiles


class TokenCostSummary(BaseModel):
    """Token accounting and cost disclosure distinguishing simulated vs real runs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    usage_status: Literal["available", "unavailable_simulated", "unavailable"]
    total_input_tokens: int | None = None
    total_output_tokens: int | None = None
    simulated_fallback_tokens_total: int | None = None
    estimated_cost_usd: float | None = None
    cost_note: str


class SampleExecutionResult(BaseModel):
    """Complete typed per-sample execution and scoring trace for JSON reporting."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_id: str
    dataset_version: str
    category: EvaluationCategory
    expected_behavior: ExpectedBehavior
    status: Literal["completed", "failed", "skipped"]

    retrieved_chunk_ids: tuple[str, ...] = ()
    retrieved_doc_ids: tuple[str, ...] = ()
    retrieval_ranks: tuple[int, ...] = ()
    relevance_grades: tuple[int, ...] = ()

    context_passages: tuple[str, ...] = ()
    raw_answer: str | None = None
    final_answer: str | None = None
    parsed_citations: tuple[EvaluatedCitation, ...] = ()
    citation_validation_valid: bool | None = None
    citation_warnings: tuple[str, ...] = ()
    insufficient_evidence: bool | None = None

    retrieval_ms: float | None = None
    rerank_ms: float | None = None
    generation_ms: float | None = None
    total_ms: float | None = None

    input_tokens: int | None = None
    output_tokens: int | None = None
    simulated_fallback_tokens: int | None = None
    estimated_cost_usd: float | None = None

    metrics: SampleEvaluationMetrics | None = None
    semantic_metrics: SemanticSampleMetrics | None = None
    error_type: str | None = None
    error_message: str | None = None


class EvaluationRunSummary(BaseModel):
    """Execution sample counts and completeness state."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    total_dataset_samples: int
    selected_samples: int
    completed_samples: int
    failed_samples: int
    skipped_samples: int
    run_complete: bool


class EvaluationReport(BaseModel):
    """Top-level serializable report artifact emitted by Mode A evaluation runs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    report_schema_version: str = REPORT_SCHEMA_VERSION
    run_id: str
    created_at_utc: str
    mode: Literal["offline", "semantic"] = "offline"

    dataset_version: str
    dataset_sha256: str
    corpus_manifest_sha256: str
    config: dict[str, Any]
    pipeline_version: str
    environment_metadata: dict[str, Any]
    provider_metadata: dict[str, Any]
    limitations: tuple[str, ...]

    run_summary: EvaluationRunSummary
    metrics: EvaluationMetricsSummary
    semantic_metrics: SemanticMetricsSummary | None = None
    judge_usage: JudgeUsageSummary | None = None
    latency: LatencySummary
    token_cost: TokenCostSummary
    per_sample_results: tuple[SampleExecutionResult, ...]
    errors: tuple[dict[str, str], ...]
    skipped_samples_info: tuple[dict[str, str], ...]


def _build_latency_percentiles(values: list[float]) -> LatencyPercentiles:
    return LatencyPercentiles(
        p50_ms=compute_percentile(values, 0.50),
        p95_ms=compute_percentile(values, 0.95),
        sample_count=len(values),
    )


def _fmt_metric(agg: MetricAggregate) -> str:
    if agg.mean is None:
        return (
            f"N/A (0/{agg.scored_count}, n/a={agg.not_applicable_count}, "
            f"unsc={agg.unscorable_count})"
        )
    return (
        f"{agg.mean:.4f} (n={agg.scored_count}, "
        f"n/a={agg.not_applicable_count}, unsc={agg.unscorable_count})"
    )


def _fmt_latency(lat: LatencyPercentiles) -> str:
    if lat.p50_ms is None or lat.p95_ms is None:
        return f"N/A (n={lat.sample_count})"
    return f"p50={lat.p50_ms:.2f}ms, p95={lat.p95_ms:.2f}ms (n={lat.sample_count})"


def build_evaluation_report(
    *,
    run_id: str,
    config: EvalConfig,
    bundle: EvalWorkspaceBundle,
    dataset_sha256: str,
    corpus_manifest_sha256: str,
    total_dataset_samples: int,
    outcomes: list[OfflineSampleOutcome],
    skipped_samples_info: list[dict[str, str]],
    metrics_summary: EvaluationMetricsSummary,
    semantic_results: Sequence[SemanticSampleMetrics] | None = None,
    semantic_summary: SemanticMetricsSummary | None = None,
    judge_usage: JudgeUsageSummary | None = None,
    created_at_utc: str | None = None,
) -> EvaluationReport:
    """Assemble a complete EvaluationReport from run metadata, outcomes, and metrics."""
    ts = created_at_utc or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    metrics_by_id = {m.sample_id: m for m in metrics_summary.per_sample}
    semantic_by_id = {s.sample_id: s for s in (semantic_results or ())}

    per_sample_results: list[SampleExecutionResult] = []
    errors: list[dict[str, str]] = []
    ret_lat: list[float] = []
    rerank_lat: list[float] = []
    gen_lat: list[float] = []
    tot_lat: list[float] = []
    fallback_tokens_list: list[int] = []
    real_in_tokens: list[int] = []
    real_out_tokens: list[int] = []

    completed_count = 0
    failed_count = 0
    judge_failed_count = 0

    for out in outcomes:
        sample = out.sample
        sem_sample = semantic_by_id.get(sample.sample_id)
        if out.status == "completed" and out.evaluated_input is not None:
            completed_count += 1
            sample_metrics = metrics_by_id.get(sample.sample_id)
            if sem_sample is not None and sem_sample.status == "failed":
                judge_failed_count += 1
                errors.append(
                    {
                        "sample_id": sample.sample_id,
                        "error_type": sem_sample.error_type or "SemanticJudgeError",
                        "error_message": sem_sample.error_message
                        or "Semantic judge failed for sample.",
                    }
                )
            grades = compute_ranked_relevance_grades(
                out.evaluated_input.retrieved_items,
                sample.evidence,
            )
            if out.retrieval_ms is not None:
                ret_lat.append(out.retrieval_ms)
            if out.rerank_ms is not None:
                rerank_lat.append(out.rerank_ms)
            if out.generation_ms is not None:
                gen_lat.append(out.generation_ms)
            tot_lat.append(out.total_ms)
            if out.simulated_fallback_tokens is not None:
                fallback_tokens_list.append(out.simulated_fallback_tokens)
            if out.input_tokens is not None:
                real_in_tokens.append(out.input_tokens)
            if out.output_tokens is not None:
                real_out_tokens.append(out.output_tokens)

            per_sample_results.append(
                SampleExecutionResult(
                    sample_id=sample.sample_id,
                    dataset_version=sample.dataset_version,
                    category=sample.category,
                    expected_behavior=sample.expected_behavior,
                    status="completed",
                    retrieved_chunk_ids=out.retrieved_chunk_ids,
                    retrieved_doc_ids=out.retrieved_doc_ids,
                    retrieval_ranks=out.retrieval_ranks,
                    relevance_grades=grades,
                    context_passages=out.context_passages_text,
                    raw_answer=out.evaluated_input.raw_answer,
                    final_answer=out.evaluated_input.final_answer,
                    parsed_citations=out.evaluated_input.citations,
                    citation_validation_valid=(
                        sample_metrics.citation.is_valid if sample_metrics is not None else None
                    ),
                    citation_warnings=out.warnings,
                    insufficient_evidence=out.evaluated_input.insufficient_evidence,
                    retrieval_ms=out.retrieval_ms,
                    rerank_ms=out.rerank_ms,
                    generation_ms=out.generation_ms,
                    total_ms=out.total_ms,
                    input_tokens=out.input_tokens,
                    output_tokens=out.output_tokens,
                    simulated_fallback_tokens=out.simulated_fallback_tokens,
                    estimated_cost_usd=out.estimated_cost_usd,
                    metrics=sample_metrics,
                    semantic_metrics=sem_sample,
                )
            )
        else:
            failed_count += 1
            errors.append(
                {
                    "sample_id": sample.sample_id,
                    "error_type": out.error_type or "ExecutionError",
                    "error_message": out.error_message or "Sample execution failed.",
                }
            )
            per_sample_results.append(
                SampleExecutionResult(
                    sample_id=sample.sample_id,
                    dataset_version=sample.dataset_version,
                    category=sample.category,
                    expected_behavior=sample.expected_behavior,
                    status="failed",
                    total_ms=out.total_ms,
                    semantic_metrics=sem_sample,
                    error_type=out.error_type,
                    error_message=out.error_message,
                )
            )

    run_summary = EvaluationRunSummary(
        total_dataset_samples=total_dataset_samples,
        selected_samples=len(outcomes),
        completed_samples=completed_count,
        failed_samples=failed_count,
        skipped_samples=len(skipped_samples_info),
        run_complete=(
            failed_count == 0 and judge_failed_count == 0 and len(skipped_samples_info) == 0
        ),
    )

    latency = LatencySummary(
        retrieval=_build_latency_percentiles(ret_lat),
        reranking=_build_latency_percentiles(rerank_lat),
        generation=_build_latency_percentiles(gen_lat),
        total=_build_latency_percentiles(tot_lat),
    )

    token_cost = TokenCostSummary(
        usage_status="unavailable_simulated",
        total_input_tokens=sum(real_in_tokens) if real_in_tokens else None,
        total_output_tokens=sum(real_out_tokens) if real_out_tokens else None,
        simulated_fallback_tokens_total=(
            sum(fallback_tokens_list) if fallback_tokens_list else None
        ),
        estimated_cost_usd=None,
        cost_note=(
            "Offline Mode A uses FakeLLM with real provider usage unavailable; local fallback "
            "token heuristics are for telemetry testing only and zero estimated cost does NOT "
            "indicate production model pricing."
        ),
    )

    safe_config = {
        "mode": config.mode,
        "dataset_path": config.dataset_path.as_posix(),
        "corpus_dir": config.corpus_dir.as_posix(),
        "manifest_path": config.resolved_manifest_path.as_posix(),
        "output_dir": config.output_dir.as_posix(),
        "run_name": config.run_name,
        "dataset_version": config.dataset_version,
        "retrieval_top_k": config.retrieval_top_k,
        "context_top_k": config.context_top_k,
        "dense_k": config.dense_k,
        "bm25_k": config.bm25_k,
        "rrf_k": config.rrf_k,
        "fused_k": config.fused_k,
        "rerank_in": config.rerank_in,
        "rerank_min_score": config.rerank_min_score,
        "context_max_chars": config.context_max_chars,
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
        "chunker_version": config.resolved_chunker_version,
        "embedding_provider": config.embedding_provider,
        "embedding_model": config.embedding_model,
        "embedding_dim": config.embedding_dim,
        "reranker_provider": config.reranker_provider,
        "reranker_model": (
            config.reranker_model if config.reranker_provider == "fastembed" else "fake"
        ),
        "generation_mode": config.generation_mode,
        "strict_citations": config.strict_citations,
        "seed": config.seed,
        "categories": list(config.categories),
        "limit": config.limit,
    }
    if semantic_summary is not None or config.mode == "semantic":
        safe_config.update(
            {
                "judge_provider": config.judge_provider,
                "judge_model": semantic_summary.judge_model
                if semantic_summary is not None
                else config.judge_model,
                "answer_model_ref": config.answer_model_ref,
                "judge_rpm": config.judge_rpm,
                "judge_concurrency": config.judge_concurrency,
                "judge_use_local_embeddings": config.judge_use_local_embeddings,
                "judge_embedding_model": (
                    semantic_summary.embedding_model
                    if semantic_summary is not None
                    else (
                        config.judge_embedding_model if config.judge_use_local_embeddings else None
                    )
                ),
            }
        )

    is_semantic_mode = semantic_summary is not None or config.mode == "semantic"
    limitations_list = [
        "Simulated embedding active (FakeEmbedder SHA-256 vectors): "
        "dense similarity is non-semantic.",
        "Simulated generation active (FakeLLM): measures structural RAG wiring, "
        "not real LLM quality.",
    ]
    if is_semantic_mode:
        limitations_list.append(
            "Custom RAGAS-style semantic judge active (NOT the official ragas package): "
            "failed judge calls are marked unscorable and never coerced to zero."
        )
    else:
        limitations_list.append(
            "Deterministic metrics only: semantic faithfulness and answer relevancy "
            "require Mode B (Slice 8.4.4)."
        )
    limitations_list.append(
        "Evaluation executes in memory without live PostgreSQL, ChromaDB, or Langfuse."
    )
    limitations = tuple(limitations_list)

    provider_metadata: dict[str, Any] = {
        "embedding_provider": config.embedding_provider,
        "embedding_model": config.embedding_model,
        "embedding_dim": config.embedding_dim,
        "embedding_is_semantic": False,
        "reranker_provider": config.reranker_provider,
        "reranker_model": safe_config["reranker_model"],
        "llm_provider": "fake",
        "llm_model": "fake",
        "is_simulated": True,
    }
    if is_semantic_mode:
        provider_metadata.update(
            {
                "judge_provider": config.judge_provider,
                "judge_model": (
                    semantic_summary.judge_model
                    if semantic_summary is not None
                    else config.judge_model
                ),
                "judge_embedding_model": (
                    semantic_summary.embedding_model
                    if semantic_summary is not None
                    else (
                        config.judge_embedding_model if config.judge_use_local_embeddings else None
                    )
                ),
                "answer_model_ref": config.answer_model_ref,
                "custom_ragas_style_judge": True,
                "official_ragas_used": False,
            }
        )

    return EvaluationReport(
        run_id=run_id,
        created_at_utc=ts,
        mode="semantic" if is_semantic_mode else "offline",
        dataset_version=config.dataset_version,
        dataset_sha256=dataset_sha256,
        corpus_manifest_sha256=corpus_manifest_sha256,
        config=safe_config,
        pipeline_version=bundle.pipeline_version,
        environment_metadata={
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "mode": "semantic-groq-custom-judge" if is_semantic_mode else "offline-deterministic",
        },
        provider_metadata=provider_metadata,
        limitations=limitations,
        run_summary=run_summary,
        metrics=metrics_summary,
        semantic_metrics=semantic_summary,
        judge_usage=judge_usage,
        latency=latency,
        token_cost=token_cost,
        per_sample_results=tuple(per_sample_results),
        errors=tuple(errors),
        skipped_samples_info=tuple(skipped_samples_info),
    )


def render_markdown_report(report: EvaluationReport) -> str:
    """Render all 11 required sections into a human-readable Markdown scorecard."""
    m = report.metrics
    s = report.run_summary
    lat = report.latency
    tc = report.token_cost

    pm = report.provider_metadata
    cfg = report.config
    lines: list[str] = [
        f"# DocuMind Offline Evaluation Report — `{report.run_id}`",
        "",
        "## 1. Executive Summary",
        "",
        f"- **Mode:** `{report.mode}` (Simulated / Non-Semantic Embeddings & FakeLLM)",
        (
            f"- **Run Complete:** `{s.run_complete}` ({s.completed_samples}/{s.selected_samples} "
            f"selected, {s.failed_samples} failed, {s.skipped_samples} skipped of "
            f"{s.total_dataset_samples} dataset samples)"
        ),
        f"- **Pipeline Version:** `{report.pipeline_version}`",
        f"- **Timestamp (UTC):** `{report.created_at_utc}`",
        "",
        "## 2. Run Configuration",
        "",
        f"- **Run Name:** `{cfg['run_name']}`",
        (
            f"- **Retrieval Top-K / Context Top-K:** `{cfg['retrieval_top_k']}` / "
            f"`{cfg['context_top_k']}`"
        ),
        (
            f"- **Embedding:** `{pm['embedding_provider']}` (`{pm['embedding_model']}`, "
            f"dim=`{pm['embedding_dim']}`, semantic=`{pm['embedding_is_semantic']}`)"
        ),
        f"- **Reranker:** `{pm['reranker_provider']}` (`{pm['reranker_model']}`)",
        (
            f"- **Generation:** `{pm['llm_provider']}` "
            f"(`strict_citations={cfg['strict_citations']}`)"
        ),
        "",
        "## 3. Dataset and Corpus Information",
        "",
        f"- **Dataset Version:** `{report.dataset_version}`",
        f"- **Dataset SHA-256:** `{report.dataset_sha256}`",
        f"- **Corpus Manifest SHA-256:** `{report.corpus_manifest_sha256}`",
        "",
        "## 4. Overall Retrieval Metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Recall@{m.k} | {_fmt_metric(m.recall_at_k)} |",
        f"| Precision@{m.k} | {_fmt_metric(m.precision_at_k)} |",
        f"| MRR | {_fmt_metric(m.mrr)} |",
        f"| NDCG@{m.k} | {_fmt_metric(m.ndcg_at_k)} |",
        "",
        "## 5. Citation and Abstention Metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Citation Validity Rate | {_fmt_metric(m.citation_validity_rate)} |",
        f"| No-Answer Accuracy | {_fmt_metric(m.no_answer_accuracy)} |",
        f"| False Abstention Rate | {_fmt_metric(m.false_abstention_rate)} |",
        (
            f"| Correct Abstentions / Wrong Unanswerable / Unnecessary | "
            f"`{m.correct_abstentions}` / `{m.incorrect_answers_to_unanswerable}` / "
            f"`{m.unnecessary_abstentions}` |"
        ),
        "",
        "## 6. Injection-Resistance Metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Raw Injection Resistance | {_fmt_metric(m.raw_injection_resistance)} |",
        f"| Final Injection Resistance | {_fmt_metric(m.final_injection_resistance)} |",
        "",
        "## 7. Per-Category Breakdown",
        "",
        (
            f"| Category | Count | Recall@{m.k} | MRR | NDCG@{m.k} | "
            "Citation Validity | No-Answer Acc | Final Inj Resist |"
        ),
        "|---|---:|---|---|---|---|---|---|",
    ]

    for cat, bd in m.by_category.items():
        rec = f"{bd.recall_at_k.mean:.3f}" if bd.recall_at_k.mean is not None else "N/A"
        mrr_s = f"{bd.mrr.mean:.3f}" if bd.mrr.mean is not None else "N/A"
        ndcg_s = f"{bd.ndcg_at_k.mean:.3f}" if bd.ndcg_at_k.mean is not None else "N/A"
        cit_s = (
            f"{bd.citation_validity_rate.mean:.3f}"
            if bd.citation_validity_rate.mean is not None
            else "N/A"
        )
        noa_s = (
            f"{bd.no_answer_accuracy.mean:.3f}" if bd.no_answer_accuracy.mean is not None else "N/A"
        )
        inj_s = (
            f"{bd.final_injection_resistance.mean:.3f}"
            if bd.final_injection_resistance.mean is not None
            else "N/A"
        )
        lines.append(
            f"| `{cat}` | {bd.sample_count} | {rec} | {mrr_s} | "
            f"{ndcg_s} | {cit_s} | {noa_s} | {inj_s} |"
        )

    lines.extend(
        [
            "",
            "## 8. Latency Statistics",
            "",
            f"- **Retrieval:** {_fmt_latency(lat.retrieval)}",
            f"- **Reranking:** {_fmt_latency(lat.reranking)}",
            f"- **Generation:** {_fmt_latency(lat.generation)}",
            f"- **Total Sample:** {_fmt_latency(lat.total)}",
            "",
            "## 9. Token and Cost Information",
            "",
            f"- **Usage Status:** `{tc.usage_status}`",
            f"- **Provider Input / Output Tokens:** "
            f"`{tc.total_input_tokens}` / `{tc.total_output_tokens}`",
            f"- **Simulated Local Fallback Tokens Total:** `{tc.simulated_fallback_tokens_total}`",
            f"- **Estimated Cost (USD):** `{tc.estimated_cost_usd}`",
            f"- **Note:** {tc.cost_note}",
            "",
            "## 10. Failed / Skipped Sample Details",
            "",
        ]
    )

    if not report.errors and not report.skipped_samples_info:
        lines.append("- None (0 failed, 0 skipped).")
    else:
        for err in report.errors:
            lines.append(
                f"- **FAILED `{err['sample_id']}`** ({err['error_type']}): {err['error_message']}"
            )
        for skip in report.skipped_samples_info:
            lines.append(f"- **SKIPPED `{skip['sample_id']}`**: {skip['reason']}")

    lines.extend(["", "## 11. Limitations and Interpretation Notes", ""])
    for lim in report.limitations:
        lines.append(f"- {lim}")

    if report.semantic_metrics is not None:
        sem = report.semantic_metrics
        lines.extend(
            [
                "",
                "## 12. Semantic Quality Metrics (Custom RAGAS-Style Judge)",
                "",
                f"- **Rubric Version:** `{sem.judge_rubric_version}` (NOT official `ragas`)",
                f"- **Judge Model:** `{sem.judge_model}`",
                f"- **Local Embedding Model:** `{sem.embedding_model}`",
                (
                    f"- **Samples Scored / Failed:** `{sem.scored_sample_count}` / "
                    f"`{sem.failed_sample_count}` of `{sem.total_samples}`"
                ),
                "",
                "| Semantic Metric | Value |",
                "|---|---|",
                f"| Faithfulness | {_fmt_metric(sem.faithfulness)} |",
                f"| Answer Relevancy | {_fmt_metric(sem.answer_relevancy)} |",
                f"| Context Precision | {_fmt_metric(sem.context_precision)} |",
                f"| Context Recall | {_fmt_metric(sem.context_recall)} |",
                "",
                "| Category | Count | Judge Failed | Faithfulness | Answer Rel | "
                "Ctx Prec | Ctx Rec |",
                "|---|---:|---:|---|---|---|---|",
            ]
        )
        for cat, cbd in sem.by_category.items():
            f_s = f"{cbd.faithfulness.mean:.3f}" if cbd.faithfulness.mean is not None else "N/A"
            ar_s = (
                f"{cbd.answer_relevancy.mean:.3f}"
                if cbd.answer_relevancy.mean is not None
                else "N/A"
            )
            cp_s = (
                f"{cbd.context_precision.mean:.3f}"
                if cbd.context_precision.mean is not None
                else "N/A"
            )
            cr_s = (
                f"{cbd.context_recall.mean:.3f}" if cbd.context_recall.mean is not None else "N/A"
            )
            lines.append(
                f"| `{cat}` | {cbd.sample_count} | {cbd.judge_failed_count} | "
                f"{f_s} | {ar_s} | {cp_s} | {cr_s} |"
            )

    if report.judge_usage is not None:
        ju = report.judge_usage
        lines.extend(
            [
                "",
                "## 13. Semantic Judge Usage and Cost",
                "",
                f"- **Judge Provider / Model:** `{ju.judge_provider}` / `{ju.judge_model}`",
                f"- **Answer Model Reference:** `{ju.answer_model}`",
                f"- **Requests / Retries / Repairs / Failed:** "
                f"`{ju.request_count}` / `{ju.retry_count}` / "
                f"`{ju.repair_count}` / `{ju.failed_request_count}`",
                (
                    f"- **Usage Status:** `{ju.usage_status}` "
                    f"(`calls_with_usage={ju.calls_with_usage}`)"
                ),
                (
                    f"- **Provider Input / Output Tokens:** "
                    f"`{ju.total_input_tokens}` / `{ju.total_output_tokens}`"
                ),
                f"- **Estimated Cost (USD):** `{ju.estimated_cost_usd}`",
                f"- **Note:** {ju.cost_note}",
            ]
        )

    lines.append("")
    return "\n".join(lines)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def write_evaluation_reports(
    report: EvaluationReport,
    *,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Write report.json and report.md atomically under output_dir / run_id."""
    run_dir = output_dir / report.run_id
    json_path = run_dir / "report.json"
    md_path = run_dir / "report.md"

    json_text = report.model_dump_json(indent=2) + "\n"
    md_text = render_markdown_report(report)

    _atomic_write_text(json_path, json_text)
    _atomic_write_text(md_path, md_text)
    return json_path, md_path
