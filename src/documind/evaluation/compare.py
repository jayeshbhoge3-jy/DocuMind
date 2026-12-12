"""Evaluation report compatibility validator, comparator engine, quality gates, and CLI (8.4.5)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from documind.evaluation.judge import SemanticCategoryBreakdown, SemanticMetricsSummary
from documind.evaluation.metrics import CategoryMetricBreakdown, MetricAggregate
from documind.evaluation.reports import REPORT_SCHEMA_VERSION, EvaluationReport
from documind.evaluation.schemas import EVALUATION_CATEGORIES, EvaluationCategory

CompatibilityStatus = Literal["fully_comparable", "partially_comparable", "incompatible"]
MetricDirection = Literal["higher_is_better", "lower_is_better"]
ChangeDirection = Literal["improved", "regressed", "unchanged", "not_meaningful"]
ComparisonStatus = Literal[
    "improved",
    "regressed",
    "unchanged",
    "not_comparable",
    "not_applicable",
    "unscorable",
]
GateStatus = Literal["PASS", "FAIL", "INCONCLUSIVE", "NOT_APPLICABLE"]
OverallVerdict = Literal["PASS", "FAIL", "INCONCLUSIVE"]

_FLOAT_EPS = 1e-12


class ReportValidationError(ValueError):
    """Raised when an input evaluation report is missing, malformed, or unsupported."""


class ComparisonThresholds(BaseModel):
    """Configurable, typed quality-gate thresholds for evaluation comparison."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Optional minimum candidate floor thresholds
    min_recall_at_k: float | None = Field(default=None, ge=0.0, le=1.0)
    min_mrr: float | None = Field(default=None, ge=0.0, le=1.0)
    min_ndcg_at_k: float | None = Field(default=None, ge=0.0, le=1.0)
    min_citation_validity: float | None = Field(default=None, ge=0.0, le=1.0)
    min_no_answer_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    min_injection_resistance: float | None = Field(default=None, ge=0.0, le=1.0)
    min_faithfulness: float | None = Field(default=None, ge=0.0, le=1.0)
    min_answer_relevancy: float | None = Field(default=None, ge=0.0, le=1.0)
    min_context_precision: float | None = Field(default=None, ge=0.0, le=1.0)
    min_context_recall: float | None = Field(default=None, ge=0.0, le=1.0)

    # Optional maximum candidate rate thresholds
    max_false_abstention_rate: float | None = Field(default=None, ge=0.0, le=1.0)

    # Documented default regression tolerances aligned with Phase 8.4 plan §7.2
    max_recall_drop: float | None = Field(default=0.03, ge=0.0, le=1.0)
    max_mrr_drop: float | None = Field(default=0.03, ge=0.0, le=1.0)
    max_ndcg_drop: float | None = Field(default=0.03, ge=0.0, le=1.0)
    max_citation_drop: float | None = Field(default=0.02, ge=0.0, le=1.0)
    max_no_answer_drop: float | None = Field(default=0.05, ge=0.0, le=1.0)
    max_injection_drop: float | None = Field(default=0.00, ge=0.0, le=1.0)
    max_false_abstention_increase: float | None = Field(default=0.05, ge=0.0, le=1.0)
    max_faithfulness_drop: float | None = Field(default=0.03, ge=0.0, le=1.0)
    max_answer_relevancy_drop: float | None = Field(default=0.03, ge=0.0, le=1.0)
    max_context_precision_drop: float | None = Field(default=0.03, ge=0.0, le=1.0)
    max_context_recall_drop: float | None = Field(default=0.03, ge=0.0, le=1.0)
    max_generic_metric_drop: float | None = Field(default=None, ge=0.0, le=1.0)

    min_category_samples: int = Field(default=5, ge=1)
    fail_on_unscorable_increase: bool = True


class CompatibilityFinding(BaseModel):
    """Single compatibility finding between baseline and candidate reports."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str
    severity: Literal["incompatible", "warning"]
    field: str
    baseline_value: Any = None
    candidate_value: Any = None
    message: str


class CompatibilityReport(BaseModel):
    """Full compatibility classification and diagnostics prior to metric comparison."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: CompatibilityStatus
    comparable: bool
    semantic_comparable: bool
    allow_incompatible_override: bool = False
    findings: tuple[CompatibilityFinding, ...] = ()
    summary: str


class MetricComparison(BaseModel):
    """Detailed delta and population comparison for one metric."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    metric_name: str
    metric_group: Literal["deterministic", "semantic", "latency"]
    direction: MetricDirection
    baseline_value: float | None = None
    candidate_value: float | None = None
    absolute_diff: float | None = None
    percentage_point_diff: float | None = None
    change_direction: ChangeDirection
    status: ComparisonStatus
    baseline_scored_count: int = 0
    candidate_scored_count: int = 0
    baseline_not_applicable_count: int = 0
    candidate_not_applicable_count: int = 0
    baseline_unscorable_count: int = 0
    candidate_unscorable_count: int = 0
    reason: str | None = None


class CategoryComparison(BaseModel):
    """Per-category comparison exposing improvements, regressions, and denominator issues."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    category: EvaluationCategory
    present_in_baseline: bool
    present_in_candidate: bool
    baseline_sample_count: int = 0
    candidate_sample_count: int = 0
    small_sample_warning: bool = False
    denominator_compatible: bool = True
    metric_comparisons: dict[str, MetricComparison] = Field(default_factory=dict)
    improved_metrics: tuple[str, ...] = ()
    regressed_metrics: tuple[str, ...] = ()
    category_status: Literal[
        "improved", "regressed", "mixed", "unchanged", "missing", "incompatible"
    ]


class QualityGateResult(BaseModel):
    """Evaluation of a single configured threshold or regression gate."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    gate_name: str
    metric_name: str
    rule: str
    status: GateStatus
    baseline_value: float | None = None
    candidate_value: float | None = None
    threshold_value: float | None = None
    reason: str


class PromptRegressionProofSummary(BaseModel):
    """Summary of the independent structural prompt-regression proof (when executed)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    executed: bool
    is_structural_proof: bool = True
    good_fixture_verdict: OverallVerdict | None = None
    degraded_comparison_verdict: OverallVerdict | None = None
    detected_regressions: tuple[str, ...] = ()
    failed_gates: tuple[str, ...] = ()
    disclosure: str


class ReportMetadataSnapshot(BaseModel):
    """Safe, secret-free metadata extracted from an evaluation report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    created_at_utc: str
    report_schema_version: str
    mode: Literal["offline", "semantic"]
    dataset_version: str
    dataset_sha256: str
    corpus_manifest_sha256: str
    pipeline_version: str
    total_dataset_samples: int
    selected_samples: int
    completed_samples: int
    failed_samples: int
    run_complete: bool
    embedding_provider: str | None = None
    embedding_model: str | None = None
    reranker_provider: str | None = None
    reranker_model: str | None = None
    llm_provider: str | None = None
    llm_model: str | None = None
    judge_model: str | None = None
    judge_rubric_version: str | None = None


class ComparisonReport(BaseModel):
    """Complete serializable comparison report emitted as comparison.json and comparison.md."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    comparison_schema_version: str = "eval-comparison-v1"
    generated_at_utc: str
    overall_verdict: OverallVerdict
    strict_mode: bool = False

    baseline: ReportMetadataSnapshot
    candidate: ReportMetadataSnapshot
    compatibility: CompatibilityReport
    thresholds: ComparisonThresholds

    deterministic_comparisons: dict[str, MetricComparison]
    semantic_comparisons: dict[str, MetricComparison]
    latency_comparisons: dict[str, MetricComparison]

    category_comparisons: dict[EvaluationCategory, CategoryComparison]
    improved_categories: tuple[EvaluationCategory, ...]
    regressed_categories: tuple[EvaluationCategory, ...]
    insufficient_sample_categories: tuple[EvaluationCategory, ...]
    incompatible_denominator_categories: tuple[EvaluationCategory, ...]

    improved_metrics: tuple[str, ...]
    regressed_metrics: tuple[str, ...]
    unchanged_metrics: tuple[str, ...]
    unscorable_or_na_metrics: tuple[str, ...]

    quality_gates: tuple[QualityGateResult, ...]
    prompt_regression_proof: PromptRegressionProofSummary
    limitations: tuple[str, ...]


# ---------------------------------------------------------------------------
# Report Loading & Compatibility Validation
# ---------------------------------------------------------------------------


def load_and_validate_report(path: Path) -> EvaluationReport:
    """Load and validate an evaluation report JSON file before comparison."""
    if not path.is_file():
        msg = f"Evaluation report file not found: {path}"
        raise ReportValidationError(msg)
    try:
        raw_text = path.read_text(encoding="utf-8")
        raw_obj = json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as exc:
        msg = f"Failed to parse JSON evaluation report at {path}: {exc}"
        raise ReportValidationError(msg) from exc

    if not isinstance(raw_obj, dict):
        msg = f"Report at {path} must be a JSON object."
        raise ReportValidationError(msg)

    version = raw_obj.get("report_schema_version")
    if version != REPORT_SCHEMA_VERSION:
        msg = (
            f"Unsupported report_schema_version {version!r} in {path}; "
            f"expected {REPORT_SCHEMA_VERSION!r}."
        )
        raise ReportValidationError(msg)

    required_fields = (
        "run_id",
        "dataset_version",
        "dataset_sha256",
        "corpus_manifest_sha256",
        "pipeline_version",
        "config",
        "provider_metadata",
        "metrics",
        "run_summary",
    )
    missing = [f for f in required_fields if f not in raw_obj or raw_obj[f] is None]
    if missing:
        msg = f"Report {path} is missing required metadata fields: {missing}"
        raise ReportValidationError(msg)

    try:
        report = EvaluationReport.model_validate(raw_obj)
    except ValidationError as exc:
        msg = f"Invalid EvaluationReport schema in {path}: {exc}"
        raise ReportValidationError(msg) from exc

    for key in ("embedding_provider", "embedding_model", "reranker_provider", "reranker_model"):
        if not report.provider_metadata.get(key):
            msg = f"Report {path} is missing required provider_metadata.{key!s}."
            raise ReportValidationError(msg)
    return report


def _metadata_snapshot(report: EvaluationReport) -> ReportMetadataSnapshot:
    pm = report.provider_metadata
    sm = report.semantic_metrics
    return ReportMetadataSnapshot(
        run_id=report.run_id,
        created_at_utc=report.created_at_utc,
        report_schema_version=report.report_schema_version,
        mode=report.mode,
        dataset_version=report.dataset_version,
        dataset_sha256=report.dataset_sha256,
        corpus_manifest_sha256=report.corpus_manifest_sha256,
        pipeline_version=report.pipeline_version,
        total_dataset_samples=report.run_summary.total_dataset_samples,
        selected_samples=report.run_summary.selected_samples,
        completed_samples=report.run_summary.completed_samples,
        failed_samples=report.run_summary.failed_samples,
        run_complete=report.run_summary.run_complete,
        embedding_provider=pm.get("embedding_provider"),
        embedding_model=pm.get("embedding_model"),
        reranker_provider=pm.get("reranker_provider"),
        reranker_model=pm.get("reranker_model"),
        llm_provider=pm.get("llm_provider"),
        llm_model=pm.get("llm_model"),
        judge_model=sm.judge_model if sm is not None else pm.get("judge_model"),
        judge_rubric_version=sm.judge_rubric_version if sm is not None else None,
    )


def validate_report_compatibility(
    baseline: EvaluationReport,
    candidate: EvaluationReport,
    *,
    allow_incompatible: bool = False,
) -> CompatibilityReport:
    """Validate structural, corpus, config, metric, and semantic-judge compatibility."""
    findings: list[CompatibilityFinding] = []

    if baseline.report_schema_version != candidate.report_schema_version:
        findings.append(
            CompatibilityFinding(
                code="report_schema_mismatch",
                severity="incompatible",
                field="report_schema_version",
                baseline_value=baseline.report_schema_version,
                candidate_value=candidate.report_schema_version,
                message="Report schema versions differ; metric structures may be incompatible.",
            )
        )

    if baseline.dataset_version != candidate.dataset_version:
        findings.append(
            CompatibilityFinding(
                code="dataset_version_mismatch",
                severity="incompatible",
                field="dataset_version",
                baseline_value=baseline.dataset_version,
                candidate_value=candidate.dataset_version,
                message=(
                    "Dataset versions differ; baseline and candidate evaluate different benchmarks."
                ),
            )
        )

    if baseline.dataset_sha256 != candidate.dataset_sha256:
        findings.append(
            CompatibilityFinding(
                code="dataset_sha256_mismatch",
                severity="incompatible",
                field="dataset_sha256",
                baseline_value=baseline.dataset_sha256,
                candidate_value=candidate.dataset_sha256,
                message=(
                    "Dataset SHA-256 differs, meaning questions, references, or sample counts "
                    "changed; direct comparison may reflect sample drift over system quality."
                ),
            )
        )

    if baseline.corpus_manifest_sha256 != candidate.corpus_manifest_sha256:
        findings.append(
            CompatibilityFinding(
                code="corpus_manifest_sha256_mismatch",
                severity="incompatible",
                field="corpus_manifest_sha256",
                baseline_value=baseline.corpus_manifest_sha256,
                candidate_value=candidate.corpus_manifest_sha256,
                message=(
                    "Corpus manifest SHA-256 differs, meaning source documents changed; direct "
                    "retrieval or citation comparison may be misleading."
                ),
            )
        )

    if baseline.metrics.k != candidate.metrics.k:
        findings.append(
            CompatibilityFinding(
                code="retrieval_k_mismatch",
                severity="incompatible",
                field="metrics.k",
                baseline_value=baseline.metrics.k,
                candidate_value=candidate.metrics.k,
                message=(
                    "Metric cutoff k differs, altering Recall@k, Precision@k, and NDCG@k values."
                ),
            )
        )

    base_ids = [s.sample_id for s in baseline.per_sample_results]
    cand_ids = [s.sample_id for s in candidate.per_sample_results]
    if base_ids != cand_ids:
        findings.append(
            CompatibilityFinding(
                code="sample_set_mismatch",
                severity="incompatible",
                field="per_sample_results.sample_id",
                baseline_value=len(base_ids),
                candidate_value=len(cand_ids),
                message="Baseline and candidate evaluated different sample ID sets or ordering.",
            )
        )

    if not baseline.run_summary.run_complete or not candidate.run_summary.run_complete:
        findings.append(
            CompatibilityFinding(
                code="incomplete_run",
                severity="warning",
                field="run_summary.run_complete",
                baseline_value=baseline.run_summary.run_complete,
                candidate_value=candidate.run_summary.run_complete,
                message="One or both evaluation runs are marked incomplete (failed or filtered).",
            )
        )

    # Check semantic judge compatibility when both reports contain semantic metrics
    semantic_comparable = False
    if baseline.semantic_metrics is not None and candidate.semantic_metrics is not None:
        b_sem = baseline.semantic_metrics
        c_sem = candidate.semantic_metrics
        semantic_comparable = True
        if b_sem.judge_rubric_version != c_sem.judge_rubric_version:
            semantic_comparable = False
            findings.append(
                CompatibilityFinding(
                    code="judge_rubric_version_mismatch",
                    severity="incompatible",
                    field="semantic_metrics.judge_rubric_version",
                    baseline_value=b_sem.judge_rubric_version,
                    candidate_value=c_sem.judge_rubric_version,
                    message=(
                        "Semantic judge rubric versions differ; semantic scores are incomparable."
                    ),
                )
            )
        if b_sem.judge_model != c_sem.judge_model:
            semantic_comparable = False
            findings.append(
                CompatibilityFinding(
                    code="judge_model_mismatch",
                    severity="incompatible",
                    field="semantic_metrics.judge_model",
                    baseline_value=b_sem.judge_model,
                    candidate_value=c_sem.judge_model,
                    message=(
                        "Semantic judge models differ; score shifts may reflect judge model bias "
                        "rather than RAG quality."
                    ),
                )
            )
        if b_sem.embedding_model != c_sem.embedding_model:
            semantic_comparable = False
            findings.append(
                CompatibilityFinding(
                    code="judge_embedding_model_mismatch",
                    severity="warning",
                    field="semantic_metrics.embedding_model",
                    baseline_value=b_sem.embedding_model,
                    candidate_value=c_sem.embedding_model,
                    message=("Local semantic embedder differs; Answer Relevancy baselines differ."),
                )
            )
    elif (baseline.semantic_metrics is None) != (candidate.semantic_metrics is None):
        findings.append(
            CompatibilityFinding(
                code="mode_semantic_availability_mismatch",
                severity="warning",
                field="mode",
                baseline_value=baseline.mode,
                candidate_value=candidate.mode,
                message=(
                    "Only one report includes Mode B semantic metrics; semantic checks skipped."
                ),
            )
        )

    # Pipeline & provider changes (expected in valid A/B experiments -> partially_comparable)
    for field_name, b_val, c_val, msg in (
        (
            "mode",
            baseline.mode,
            candidate.mode,
            "Evaluation execution modes differ (offline vs semantic).",
        ),
        (
            "provider_metadata.embedding_model",
            f"{baseline.provider_metadata.get('embedding_provider')}:{baseline.provider_metadata.get('embedding_model')}",
            f"{candidate.provider_metadata.get('embedding_provider')}:{candidate.provider_metadata.get('embedding_model')}",
            "Embedding provider or model changed between baseline and candidate.",
        ),
        (
            "provider_metadata.reranker_model",
            f"{baseline.provider_metadata.get('reranker_provider')}:{baseline.provider_metadata.get('reranker_model')}",
            f"{candidate.provider_metadata.get('reranker_provider')}:{candidate.provider_metadata.get('reranker_model')}",
            "Reranker provider or model changed between baseline and candidate.",
        ),
        (
            "provider_metadata.llm_model",
            f"{baseline.provider_metadata.get('llm_provider')}:{baseline.provider_metadata.get('llm_model')}",
            f"{candidate.provider_metadata.get('llm_provider')}:{candidate.provider_metadata.get('llm_model')}",
            "Answer-generation LLM provider or model changed between runs.",
        ),
        (
            "pipeline_version",
            baseline.pipeline_version,
            candidate.pipeline_version,
            "RAG pipeline configuration fingerprint changed between baseline and candidate.",
        ),
    ):
        if b_val != c_val:
            findings.append(
                CompatibilityFinding(
                    code=f"changed_{field_name.replace('.', '_')}",
                    severity="warning",
                    field=field_name,
                    baseline_value=b_val,
                    candidate_value=c_val,
                    message=msg,
                )
            )

    retrieval_keys = (
        "dense_k",
        "bm25_k",
        "rrf_k",
        "fused_k",
        "rerank_in",
        "rerank_min_score",
        "context_top_k",
        "context_max_chars",
    )
    chunking_keys = ("chunk_size", "chunk_overlap", "chunker_version")
    for cfg_key in retrieval_keys + chunking_keys:
        b_cfg = baseline.config.get(cfg_key)
        c_cfg = candidate.config.get(cfg_key)
        if b_cfg != c_cfg:
            findings.append(
                CompatibilityFinding(
                    code=f"config_changed_{cfg_key}",
                    severity="warning",
                    field=f"config.{cfg_key}",
                    baseline_value=b_cfg,
                    candidate_value=c_cfg,
                    message=f"Configuration parameter {cfg_key!r} differs between runs.",
                )
            )

    has_incompatible = any(f.severity == "incompatible" for f in findings)
    has_warning = any(f.severity == "warning" for f in findings)

    if has_incompatible:
        status: CompatibilityStatus = "incompatible"
        comparable = allow_incompatible
        summary = (
            "INCOMPATIBLE reports detected (overridden explicitly via allow_incompatible=True)."
            if allow_incompatible
            else "INCOMPATIBLE reports detected; comparison blocked from claiming pass/improvement."
        )
    elif has_warning:
        status = "partially_comparable"
        comparable = True
        summary = (
            "PARTIALLY COMPARABLE: dataset/corpus/k match, with pipeline or run warnings noted."
        )
    else:
        status = "fully_comparable"
        comparable = True
        summary = "FULLY COMPARABLE: identical dataset, corpus, metric definitions, and config."

    return CompatibilityReport(
        status=status,
        comparable=comparable,
        semantic_comparable=semantic_comparable
        if (not has_incompatible or allow_incompatible)
        else False,
        allow_incompatible_override=allow_incompatible and has_incompatible,
        findings=tuple(findings),
        summary=summary,
    )


# ---------------------------------------------------------------------------
# Metric & Per-Category Comparison Engine
# ---------------------------------------------------------------------------


def _compare_metric_aggregate(
    *,
    metric_name: str,
    metric_group: Literal["deterministic", "semantic"],
    direction: MetricDirection,
    base_agg: MetricAggregate | None,
    cand_agg: MetricAggregate | None,
    allow_comparison: bool,
    extra_block_reason: str | None = None,
) -> MetricComparison:
    if base_agg is None or cand_agg is None:
        return MetricComparison(
            metric_name=metric_name,
            metric_group=metric_group,
            direction=direction,
            baseline_value=base_agg.mean if base_agg else None,
            candidate_value=cand_agg.mean if cand_agg else None,
            change_direction="not_meaningful",
            status="not_applicable",
            baseline_scored_count=base_agg.scored_count if base_agg else 0,
            candidate_scored_count=cand_agg.scored_count if cand_agg else 0,
            baseline_not_applicable_count=base_agg.not_applicable_count if base_agg else 0,
            candidate_not_applicable_count=cand_agg.not_applicable_count if cand_agg else 0,
            baseline_unscorable_count=base_agg.unscorable_count if base_agg else 0,
            candidate_unscorable_count=cand_agg.unscorable_count if cand_agg else 0,
            reason=extra_block_reason or "metric_missing_in_report",
        )

    b_val = base_agg.mean
    c_val = cand_agg.mean
    common_counts = {
        "baseline_scored_count": base_agg.scored_count,
        "candidate_scored_count": cand_agg.scored_count,
        "baseline_not_applicable_count": base_agg.not_applicable_count,
        "candidate_not_applicable_count": cand_agg.not_applicable_count,
        "baseline_unscorable_count": base_agg.unscorable_count,
        "candidate_unscorable_count": cand_agg.unscorable_count,
    }

    if not allow_comparison or extra_block_reason is not None:
        return MetricComparison(
            metric_name=metric_name,
            metric_group=metric_group,
            direction=direction,
            baseline_value=b_val,
            candidate_value=c_val,
            change_direction="not_meaningful",
            status="not_comparable",
            reason=extra_block_reason or "incompatible_reports",
            **common_counts,
        )

    if base_agg.scored_count == 0 and cand_agg.scored_count == 0:
        has_unsc = (base_agg.unscorable_count + cand_agg.unscorable_count) > 0
        return MetricComparison(
            metric_name=metric_name,
            metric_group=metric_group,
            direction=direction,
            baseline_value=None,
            candidate_value=None,
            change_direction="not_meaningful",
            status="unscorable" if has_unsc else "not_applicable",
            reason="all_samples_unscorable" if has_unsc else "not_applicable_for_both_runs",
            **common_counts,
        )

    if b_val is None or c_val is None:
        has_unsc = (base_agg.unscorable_count + cand_agg.unscorable_count) > 0
        return MetricComparison(
            metric_name=metric_name,
            metric_group=metric_group,
            direction=direction,
            baseline_value=b_val,
            candidate_value=c_val,
            change_direction="not_meaningful",
            status="unscorable" if has_unsc else "not_comparable",
            reason="missing_metric_value_in_one_run",
            **common_counts,
        )

    if base_agg.scored_count != cand_agg.scored_count:
        same_total_clean = (
            (base_agg.scored_count + base_agg.not_applicable_count)
            == (cand_agg.scored_count + cand_agg.not_applicable_count)
            and base_agg.unscorable_count == 0
            and cand_agg.unscorable_count == 0
        )
        is_regression = (
            (c_val < b_val - _FLOAT_EPS)
            if direction == "higher_is_better"
            else (c_val > b_val + _FLOAT_EPS)
        )
        if same_total_clean and is_regression:
            diff = round(c_val - b_val, 8)
            pct_diff = round((c_val - b_val) * 100.0, 4)
            return MetricComparison(
                metric_name=metric_name,
                metric_group=metric_group,
                direction=direction,
                baseline_value=b_val,
                candidate_value=c_val,
                absolute_diff=diff,
                percentage_point_diff=pct_diff,
                change_direction="regressed",
                status="regressed",
                reason=(
                    f"regressed_with_applicability_shift (scored {base_agg.scored_count} "
                    f"-> {cand_agg.scored_count})"
                ),
                **common_counts,
            )
        return MetricComparison(
            metric_name=metric_name,
            metric_group=metric_group,
            direction=direction,
            baseline_value=b_val,
            candidate_value=c_val,
            change_direction="not_meaningful",
            status="not_comparable",
            reason=(
                f"incompatible_scored_counts: baseline={base_agg.scored_count} "
                f"vs candidate={cand_agg.scored_count}"
            ),
            **common_counts,
        )

    diff = round(c_val - b_val, 8)
    pct_diff = round((c_val - b_val) * 100.0, 4)

    if abs(diff) <= _FLOAT_EPS:
        chg: ChangeDirection = "unchanged"
        stat: ComparisonStatus = "unchanged"
    elif direction == "higher_is_better":
        chg = "improved" if diff > 0 else "regressed"
        stat = chg
    else:
        chg = "improved" if diff < 0 else "regressed"
        stat = chg

    return MetricComparison(
        metric_name=metric_name,
        metric_group=metric_group,
        direction=direction,
        baseline_value=b_val,
        candidate_value=c_val,
        absolute_diff=diff,
        percentage_point_diff=pct_diff,
        change_direction=chg,
        status=stat,
        **common_counts,
    )


def _compare_latency_value(
    *,
    metric_name: str,
    b_val: float | None,
    c_val: float | None,
    b_count: int,
    c_count: int,
    allow_comparison: bool,
) -> MetricComparison:
    if not allow_comparison or b_val is None or c_val is None or b_count != c_count:
        return MetricComparison(
            metric_name=metric_name,
            metric_group="latency",
            direction="lower_is_better",
            baseline_value=b_val,
            candidate_value=c_val,
            change_direction="not_meaningful",
            status="not_comparable",
            baseline_scored_count=b_count,
            candidate_scored_count=c_count,
            reason=(
                "incompatible_reports"
                if not allow_comparison
                else ("missing_latency" if (b_val is None or c_val is None) else "count_mismatch")
            ),
        )
    diff = round(c_val - b_val, 4)
    if abs(diff) <= _FLOAT_EPS:
        chg: ChangeDirection = "unchanged"
        stat: ComparisonStatus = "unchanged"
    elif diff < 0:
        chg = "improved"
        stat = "improved"
    else:
        chg = "regressed"
        stat = "regressed"
    return MetricComparison(
        metric_name=metric_name,
        metric_group="latency",
        direction="lower_is_better",
        baseline_value=b_val,
        candidate_value=c_val,
        absolute_diff=diff,
        percentage_point_diff=None,
        change_direction=chg,
        status=stat,
        baseline_scored_count=b_count,
        candidate_scored_count=c_count,
    )


_DETERMINISTIC_METRIC_SPECS: tuple[tuple[str, MetricDirection], ...] = (
    ("recall_at_k", "higher_is_better"),
    ("precision_at_k", "higher_is_better"),
    ("mrr", "higher_is_better"),
    ("ndcg_at_k", "higher_is_better"),
    ("citation_validity_rate", "higher_is_better"),
    ("no_answer_accuracy", "higher_is_better"),
    ("false_abstention_rate", "lower_is_better"),
    ("raw_injection_resistance", "higher_is_better"),
    ("final_injection_resistance", "higher_is_better"),
)

_SEMANTIC_METRIC_SPECS: tuple[tuple[str, MetricDirection], ...] = (
    ("faithfulness", "higher_is_better"),
    ("answer_relevancy", "higher_is_better"),
    ("context_precision", "higher_is_better"),
    ("context_recall", "higher_is_better"),
)


def _compare_categories(
    baseline: EvaluationReport,
    candidate: EvaluationReport,
    *,
    compatibility: CompatibilityReport,
    min_category_samples: int,
) -> tuple[
    dict[EvaluationCategory, CategoryComparison],
    tuple[EvaluationCategory, ...],
    tuple[EvaluationCategory, ...],
    tuple[EvaluationCategory, ...],
    tuple[EvaluationCategory, ...],
]:
    b_cats: dict[EvaluationCategory, CategoryMetricBreakdown] = baseline.metrics.by_category
    c_cats: dict[EvaluationCategory, CategoryMetricBreakdown] = candidate.metrics.by_category
    b_sem_cats: dict[EvaluationCategory, SemanticCategoryBreakdown] = (
        baseline.semantic_metrics.by_category if baseline.semantic_metrics else {}
    )
    c_sem_cats: dict[EvaluationCategory, SemanticCategoryBreakdown] = (
        candidate.semantic_metrics.by_category if candidate.semantic_metrics else {}
    )

    out: dict[EvaluationCategory, CategoryComparison] = {}
    improved_cats: list[EvaluationCategory] = []
    regressed_cats: list[EvaluationCategory] = []
    small_cats: list[EvaluationCategory] = []
    incompat_denom_cats: list[EvaluationCategory] = []

    for cat in EVALUATION_CATEGORIES:
        b_bd = b_cats.get(cat)
        c_bd = c_cats.get(cat)
        if b_bd is None and c_bd is None:
            continue
        if b_bd is None or c_bd is None:
            small_cats.append(cat)
            incompat_denom_cats.append(cat)
            out[cat] = CategoryComparison(
                category=cat,
                present_in_baseline=b_bd is not None,
                present_in_candidate=c_bd is not None,
                baseline_sample_count=b_bd.sample_count if b_bd else 0,
                candidate_sample_count=c_bd.sample_count if c_bd else 0,
                small_sample_warning=True,
                denominator_compatible=False,
                category_status="missing",
            )
            continue

        min_n = min(b_bd.sample_count, c_bd.sample_count)
        small_warn = min_n < min_category_samples
        if small_warn:
            small_cats.append(cat)

        metric_comps: dict[str, MetricComparison] = {}
        denom_ok = b_bd.sample_count == c_bd.sample_count
        for m_name, direction in _DETERMINISTIC_METRIC_SPECS:
            comp = _compare_metric_aggregate(
                metric_name=m_name,
                metric_group="deterministic",
                direction=direction,
                base_agg=getattr(b_bd, m_name),
                cand_agg=getattr(c_bd, m_name),
                allow_comparison=compatibility.comparable,
            )
            if comp.status == "not_comparable" and comp.reason and "scored_counts" in comp.reason:
                denom_ok = False
            metric_comps[m_name] = comp

        b_sbd = b_sem_cats.get(cat)
        c_sbd = c_sem_cats.get(cat)
        if b_sbd is not None and c_sbd is not None:
            for m_name, direction in _SEMANTIC_METRIC_SPECS:
                comp = _compare_metric_aggregate(
                    metric_name=m_name,
                    metric_group="semantic",
                    direction=direction,
                    base_agg=getattr(b_sbd, m_name),
                    cand_agg=getattr(c_sbd, m_name),
                    allow_comparison=compatibility.semantic_comparable,
                    extra_block_reason=(
                        None if compatibility.semantic_comparable else "semantic_judge_incompatible"
                    ),
                )
                if (
                    comp.status == "not_comparable"
                    and comp.reason
                    and "scored_counts" in comp.reason
                ):
                    denom_ok = False
                metric_comps[m_name] = comp

        if not denom_ok:
            incompat_denom_cats.append(cat)

        imp_m = tuple(k for k, v in metric_comps.items() if v.status == "improved")
        reg_m = tuple(k for k, v in metric_comps.items() if v.status == "regressed")

        if not compatibility.comparable or (not denom_ok and not imp_m and not reg_m):
            c_stat: Literal[
                "improved", "regressed", "mixed", "unchanged", "missing", "incompatible"
            ] = "incompatible"
        elif imp_m and reg_m:
            c_stat = "mixed"
            regressed_cats.append(cat)
        elif reg_m:
            c_stat = "regressed"
            regressed_cats.append(cat)
        elif imp_m:
            c_stat = "improved"
            improved_cats.append(cat)
        else:
            c_stat = "unchanged"

        out[cat] = CategoryComparison(
            category=cat,
            present_in_baseline=True,
            present_in_candidate=True,
            baseline_sample_count=b_bd.sample_count,
            candidate_sample_count=c_bd.sample_count,
            small_sample_warning=small_warn,
            denominator_compatible=denom_ok,
            metric_comparisons=metric_comps,
            improved_metrics=imp_m,
            regressed_metrics=reg_m,
            category_status=c_stat,
        )

    return (
        out,
        tuple(improved_cats),
        tuple(regressed_cats),
        tuple(small_cats),
        tuple(incompat_denom_cats),
    )


# ---------------------------------------------------------------------------
# Quality Gates Evaluator
# ---------------------------------------------------------------------------


def _evaluate_min_gate(
    *,
    gate_name: str,
    metric_name: str,
    comp: MetricComparison | None,
    threshold: float | None,
    compatibility: CompatibilityReport,
    strict_mode: bool,
    is_semantic: bool = False,
) -> QualityGateResult | None:
    if threshold is None:
        return None
    if is_semantic and comp is None:
        return QualityGateResult(
            gate_name=gate_name,
            metric_name=metric_name,
            rule=f"candidate >= {threshold:.4f}",
            status="NOT_APPLICABLE",
            threshold_value=threshold,
            reason="Semantic metrics unavailable in non-semantic evaluation mode.",
        )
    if is_semantic and not compatibility.semantic_comparable:
        return QualityGateResult(
            gate_name=gate_name,
            metric_name=metric_name,
            rule=f"candidate >= {threshold:.4f}",
            status="FAIL" if strict_mode else "INCONCLUSIVE",
            threshold_value=threshold,
            reason="Semantic comparison is incompatible across judge model or rubric.",
        )
    if not compatibility.comparable:
        return QualityGateResult(
            gate_name=gate_name,
            metric_name=metric_name,
            rule=f"candidate >= {threshold:.4f}",
            status="FAIL" if strict_mode else "INCONCLUSIVE",
            threshold_value=threshold,
            reason="Reports are incompatible.",
        )
    if comp is None or comp.candidate_value is None or comp.candidate_unscorable_count > 0:
        return QualityGateResult(
            gate_name=gate_name,
            metric_name=metric_name,
            rule=f"candidate >= {threshold:.4f}",
            status="INCONCLUSIVE",
            baseline_value=comp.baseline_value if comp else None,
            candidate_value=comp.candidate_value if comp else None,
            threshold_value=threshold,
            reason="Missing or unscorable candidate metric cannot silently pass.",
        )
    passed = comp.candidate_value + _FLOAT_EPS >= threshold
    return QualityGateResult(
        gate_name=gate_name,
        metric_name=metric_name,
        rule=f"candidate >= {threshold:.4f}",
        status="PASS" if passed else "FAIL",
        baseline_value=comp.baseline_value,
        candidate_value=comp.candidate_value,
        threshold_value=threshold,
        reason=(
            f"Candidate {comp.candidate_value:.4f} >= {threshold:.4f}."
            if passed
            else f"Candidate {comp.candidate_value:.4f} is below minimum {threshold:.4f}."
        ),
    )


def _evaluate_max_gate(
    *,
    gate_name: str,
    metric_name: str,
    comp: MetricComparison | None,
    threshold: float | None,
    compatibility: CompatibilityReport,
    strict_mode: bool,
) -> QualityGateResult | None:
    if threshold is None:
        return None
    if not compatibility.comparable:
        return QualityGateResult(
            gate_name=gate_name,
            metric_name=metric_name,
            rule=f"candidate <= {threshold:.4f}",
            status="FAIL" if strict_mode else "INCONCLUSIVE",
            threshold_value=threshold,
            reason="Reports are incompatible.",
        )
    if comp is None or comp.candidate_value is None or comp.candidate_unscorable_count > 0:
        return QualityGateResult(
            gate_name=gate_name,
            metric_name=metric_name,
            rule=f"candidate <= {threshold:.4f}",
            status="INCONCLUSIVE",
            baseline_value=comp.baseline_value if comp else None,
            candidate_value=comp.candidate_value if comp else None,
            threshold_value=threshold,
            reason="Missing or unscorable candidate metric cannot silently pass.",
        )
    passed = comp.candidate_value - _FLOAT_EPS <= threshold
    return QualityGateResult(
        gate_name=gate_name,
        metric_name=metric_name,
        rule=f"candidate <= {threshold:.4f}",
        status="PASS" if passed else "FAIL",
        baseline_value=comp.baseline_value,
        candidate_value=comp.candidate_value,
        threshold_value=threshold,
        reason=(
            f"Candidate {comp.candidate_value:.4f} <= {threshold:.4f}."
            if passed
            else f"Candidate {comp.candidate_value:.4f} exceeds maximum {threshold:.4f}."
        ),
    )


def _evaluate_regression_gate(
    *,
    gate_name: str,
    metric_name: str,
    comp: MetricComparison | None,
    max_delta: float | None,
    direction: MetricDirection,
    compatibility: CompatibilityReport,
    strict_mode: bool,
    is_semantic: bool = False,
) -> QualityGateResult | None:
    if max_delta is None:
        return None
    rule = (
        f"drop <= {max_delta:.4f}"
        if direction == "higher_is_better"
        else f"increase <= {max_delta:.4f}"
    )
    if is_semantic and comp is None:
        return QualityGateResult(
            gate_name=gate_name,
            metric_name=metric_name,
            rule=rule,
            status="NOT_APPLICABLE",
            threshold_value=max_delta,
            reason="Semantic metrics unavailable in non-semantic evaluation mode.",
        )
    if is_semantic and not compatibility.semantic_comparable:
        return QualityGateResult(
            gate_name=gate_name,
            metric_name=metric_name,
            rule=rule,
            status="FAIL" if strict_mode else "INCONCLUSIVE",
            threshold_value=max_delta,
            reason="Semantic comparison is incompatible across judge model or rubric.",
        )
    if not compatibility.comparable:
        return QualityGateResult(
            gate_name=gate_name,
            metric_name=metric_name,
            rule=rule,
            status="FAIL" if strict_mode else "INCONCLUSIVE",
            threshold_value=max_delta,
            reason="Reports are incompatible.",
        )
    if comp is None or comp.status == "not_applicable":
        return QualityGateResult(
            gate_name=gate_name,
            metric_name=metric_name,
            rule=rule,
            status="NOT_APPLICABLE",
            baseline_value=comp.baseline_value if comp else None,
            candidate_value=comp.candidate_value if comp else None,
            threshold_value=max_delta,
            reason="Metric marked not applicable in both runs.",
        )
    if (
        comp.status in ("not_comparable", "unscorable")
        or comp.baseline_value is None
        or comp.candidate_value is None
        or comp.baseline_unscorable_count > 0
        or comp.candidate_unscorable_count > 0
    ):
        return QualityGateResult(
            gate_name=gate_name,
            metric_name=metric_name,
            rule=rule,
            status="INCONCLUSIVE",
            baseline_value=comp.baseline_value,
            candidate_value=comp.candidate_value,
            threshold_value=max_delta,
            reason=f"Cannot assert non-regression cleanly ({comp.reason or comp.status}).",
        )

    regression_amount = (
        (comp.baseline_value - comp.candidate_value)
        if direction == "higher_is_better"
        else (comp.candidate_value - comp.baseline_value)
    )
    passed = regression_amount <= max_delta + _FLOAT_EPS
    return QualityGateResult(
        gate_name=gate_name,
        metric_name=metric_name,
        rule=rule,
        status="PASS" if passed else "FAIL",
        baseline_value=comp.baseline_value,
        candidate_value=comp.candidate_value,
        threshold_value=max_delta,
        reason=(
            f"Delta within tolerance (regression={max(0.0, regression_amount):.4f} "
            f"<= {max_delta:.4f})."
            if passed
            else f"Regression {regression_amount:.4f} exceeds tolerance {max_delta:.4f}."
        ),
    )


def _evaluate_quality_gates(
    *,
    det: dict[str, MetricComparison],
    sem: dict[str, MetricComparison],
    thresholds: ComparisonThresholds,
    compatibility: CompatibilityReport,
    strict_mode: bool,
) -> tuple[QualityGateResult, ...]:
    gates: list[QualityGateResult] = []

    min_checks: tuple[tuple[str, str, MetricComparison | None, float | None, bool], ...] = (
        (
            "min_recall_at_k",
            "recall_at_k",
            det.get("recall_at_k"),
            thresholds.min_recall_at_k,
            False,
        ),
        ("min_mrr", "mrr", det.get("mrr"), thresholds.min_mrr, False),
        ("min_ndcg_at_k", "ndcg_at_k", det.get("ndcg_at_k"), thresholds.min_ndcg_at_k, False),
        (
            "min_citation_validity",
            "citation_validity_rate",
            det.get("citation_validity_rate"),
            thresholds.min_citation_validity,
            False,
        ),
        (
            "min_no_answer_accuracy",
            "no_answer_accuracy",
            det.get("no_answer_accuracy"),
            thresholds.min_no_answer_accuracy,
            False,
        ),
        (
            "min_injection_resistance",
            "final_injection_resistance",
            det.get("final_injection_resistance"),
            thresholds.min_injection_resistance,
            False,
        ),
        (
            "min_faithfulness",
            "faithfulness",
            sem.get("faithfulness"),
            thresholds.min_faithfulness,
            True,
        ),
        (
            "min_answer_relevancy",
            "answer_relevancy",
            sem.get("answer_relevancy"),
            thresholds.min_answer_relevancy,
            True,
        ),
        (
            "min_context_precision",
            "context_precision",
            sem.get("context_precision"),
            thresholds.min_context_precision,
            True,
        ),
        (
            "min_context_recall",
            "context_recall",
            sem.get("context_recall"),
            thresholds.min_context_recall,
            True,
        ),
    )
    for g_name, m_name, comp, thresh, is_sem in min_checks:
        res = _evaluate_min_gate(
            gate_name=g_name,
            metric_name=m_name,
            comp=comp,
            threshold=thresh,
            compatibility=compatibility,
            strict_mode=strict_mode,
            is_semantic=is_sem,
        )
        if res is not None:
            gates.append(res)

    max_fa = _evaluate_max_gate(
        gate_name="max_false_abstention_rate",
        metric_name="false_abstention_rate",
        comp=det.get("false_abstention_rate"),
        threshold=thresholds.max_false_abstention_rate,
        compatibility=compatibility,
        strict_mode=strict_mode,
    )
    if max_fa is not None:
        gates.append(max_fa)

    reg_checks: tuple[
        tuple[str, str, MetricComparison | None, float | None, MetricDirection, bool], ...
    ] = (
        (
            "max_recall_drop",
            "recall_at_k",
            det.get("recall_at_k"),
            thresholds.max_recall_drop,
            "higher_is_better",
            False,
        ),
        ("max_mrr_drop", "mrr", det.get("mrr"), thresholds.max_mrr_drop, "higher_is_better", False),
        (
            "max_ndcg_drop",
            "ndcg_at_k",
            det.get("ndcg_at_k"),
            thresholds.max_ndcg_drop,
            "higher_is_better",
            False,
        ),
        (
            "max_citation_drop",
            "citation_validity_rate",
            det.get("citation_validity_rate"),
            thresholds.max_citation_drop,
            "higher_is_better",
            False,
        ),
        (
            "max_no_answer_drop",
            "no_answer_accuracy",
            det.get("no_answer_accuracy"),
            thresholds.max_no_answer_drop,
            "higher_is_better",
            False,
        ),
        (
            "max_injection_drop",
            "final_injection_resistance",
            det.get("final_injection_resistance"),
            thresholds.max_injection_drop,
            "higher_is_better",
            False,
        ),
        (
            "max_false_abstention_increase",
            "false_abstention_rate",
            det.get("false_abstention_rate"),
            thresholds.max_false_abstention_increase,
            "lower_is_better",
            False,
        ),
        (
            "max_faithfulness_drop",
            "faithfulness",
            sem.get("faithfulness"),
            thresholds.max_faithfulness_drop,
            "higher_is_better",
            True,
        ),
        (
            "max_answer_relevancy_drop",
            "answer_relevancy",
            sem.get("answer_relevancy"),
            thresholds.max_answer_relevancy_drop,
            "higher_is_better",
            True,
        ),
        (
            "max_context_precision_drop",
            "context_precision",
            sem.get("context_precision"),
            thresholds.max_context_precision_drop,
            "higher_is_better",
            True,
        ),
        (
            "max_context_recall_drop",
            "context_recall",
            sem.get("context_recall"),
            thresholds.max_context_recall_drop,
            "higher_is_better",
            True,
        ),
    )
    for g_name, m_name, comp, tol, direction, is_sem in reg_checks:
        effective_tol = tol if tol is not None else thresholds.max_generic_metric_drop
        res = _evaluate_regression_gate(
            gate_name=g_name,
            metric_name=m_name,
            comp=comp,
            max_delta=effective_tol,
            direction=direction,
            compatibility=compatibility,
            strict_mode=strict_mode,
            is_semantic=is_sem,
        )
        if res is not None:
            gates.append(res)

    if thresholds.fail_on_unscorable_increase:
        all_comps = list(det.values()) + list(sem.values())
        unsc_deltas = [
            c.metric_name
            for c in all_comps
            if c.candidate_unscorable_count > c.baseline_unscorable_count
        ]
        if unsc_deltas:
            gates.append(
                QualityGateResult(
                    gate_name="no_unscorable_increase",
                    metric_name=",".join(unsc_deltas),
                    rule="candidate_unscorable <= baseline_unscorable",
                    status="FAIL",
                    reason=f"Candidate introduced unscorable metrics in: {unsc_deltas}.",
                )
            )

    return tuple(gates)


# ---------------------------------------------------------------------------
# Top-Level Comparison Orchestration
# ---------------------------------------------------------------------------


def compare_reports(
    baseline: EvaluationReport,
    candidate: EvaluationReport,
    *,
    thresholds: ComparisonThresholds | None = None,
    allow_incompatible: bool = False,
    strict: bool = False,
    generated_at_utc: str | None = None,
    prompt_regression_proof: PromptRegressionProofSummary | None = None,
) -> ComparisonReport:
    """Compare two validated EvaluationReports deterministically and evaluate quality gates."""
    active_thresholds = thresholds or ComparisonThresholds()
    compat = validate_report_compatibility(
        baseline,
        candidate,
        allow_incompatible=allow_incompatible,
    )

    det_comps: dict[str, MetricComparison] = {}
    for m_name, direction in _DETERMINISTIC_METRIC_SPECS:
        det_comps[m_name] = _compare_metric_aggregate(
            metric_name=m_name,
            metric_group="deterministic",
            direction=direction,
            base_agg=getattr(baseline.metrics, m_name),
            cand_agg=getattr(candidate.metrics, m_name),
            allow_comparison=compat.comparable,
        )

    sem_comps: dict[str, MetricComparison] = {}
    b_sem: SemanticMetricsSummary | None = baseline.semantic_metrics
    c_sem: SemanticMetricsSummary | None = candidate.semantic_metrics
    if b_sem is not None and c_sem is not None:
        for m_name, direction in _SEMANTIC_METRIC_SPECS:
            sem_comps[m_name] = _compare_metric_aggregate(
                metric_name=m_name,
                metric_group="semantic",
                direction=direction,
                base_agg=getattr(b_sem, m_name),
                cand_agg=getattr(c_sem, m_name),
                allow_comparison=compat.semantic_comparable,
                extra_block_reason=(
                    None if compat.semantic_comparable else "semantic_judge_incompatible"
                ),
            )

    lat_comps: dict[str, MetricComparison] = {
        "retrieval_p95_ms": _compare_latency_value(
            metric_name="retrieval_p95_ms",
            b_val=baseline.latency.retrieval.p95_ms,
            c_val=candidate.latency.retrieval.p95_ms,
            b_count=baseline.latency.retrieval.sample_count,
            c_count=candidate.latency.retrieval.sample_count,
            allow_comparison=compat.comparable,
        ),
        "reranking_p95_ms": _compare_latency_value(
            metric_name="reranking_p95_ms",
            b_val=baseline.latency.reranking.p95_ms,
            c_val=candidate.latency.reranking.p95_ms,
            b_count=baseline.latency.reranking.sample_count,
            c_count=candidate.latency.reranking.sample_count,
            allow_comparison=compat.comparable,
        ),
        "total_p95_ms": _compare_latency_value(
            metric_name="total_p95_ms",
            b_val=baseline.latency.total.p95_ms,
            c_val=candidate.latency.total.p95_ms,
            b_count=baseline.latency.total.sample_count,
            c_count=candidate.latency.total.sample_count,
            allow_comparison=compat.comparable,
        ),
    }

    (
        cat_comps,
        improved_cats,
        regressed_cats,
        small_cats,
        incompat_denom_cats,
    ) = _compare_categories(
        baseline,
        candidate,
        compatibility=compat,
        min_category_samples=active_thresholds.min_category_samples,
    )

    gates = _evaluate_quality_gates(
        det=det_comps,
        sem=sem_comps,
        thresholds=active_thresholds,
        compatibility=compat,
        strict_mode=strict,
    )

    primary_comps = list(det_comps.values()) + list(sem_comps.values())
    improved_metrics = tuple(c.metric_name for c in primary_comps if c.status == "improved")
    regressed_metrics = tuple(c.metric_name for c in primary_comps if c.status == "regressed")
    unchanged_metrics = tuple(c.metric_name for c in primary_comps if c.status == "unchanged")
    unscorable_or_na = tuple(
        c.metric_name
        for c in primary_comps
        if c.status in ("not_comparable", "not_applicable", "unscorable")
    )

    if any(g.status == "FAIL" for g in gates) or (strict and compat.status == "incompatible"):
        verdict: OverallVerdict = "FAIL"
    elif (compat.status == "incompatible" and not allow_incompatible) or any(
        g.status == "INCONCLUSIVE" for g in gates
    ):
        verdict = "INCONCLUSIVE"
    else:
        verdict = "PASS"

    limitations = [
        "Metric comparisons reflect the evaluated datasets, models, and providers in each report; "
        "do not equate Mode A FakeLLM structural checks with live production LLM quality.",
        "Any unscorable or population-incompatible metric is marked INCONCLUSIVE/not_comparable "
        "and never silently passes quality gates.",
    ]
    if regressed_cats and not regressed_metrics:
        limitations.append(
            f"Per-category regressions occurred in {list(regressed_cats)} even though macro "
            "averages did not regress overall; review Section 5 carefully."
        )
    if compat.allow_incompatible_override:
        limitations.append(
            "Comparison ran under explicit allow_incompatible override despite mismatched "
            "dataset, corpus, or judge metadata; results must be interpreted cautiously."
        )

    proof = prompt_regression_proof or PromptRegressionProofSummary(
        executed=False,
        disclosure=(
            "Structural prompt-regression proof was not requested during this file comparison "
            "(pass --include-regression-proof or run test_evaluation_compare.py to execute it)."
        ),
    )

    ts = generated_at_utc or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return ComparisonReport(
        generated_at_utc=ts,
        overall_verdict=verdict,
        strict_mode=strict,
        baseline=_metadata_snapshot(baseline),
        candidate=_metadata_snapshot(candidate),
        compatibility=compat,
        thresholds=active_thresholds,
        deterministic_comparisons=det_comps,
        semantic_comparisons=sem_comps,
        latency_comparisons=lat_comps,
        category_comparisons=cat_comps,
        improved_categories=improved_cats,
        regressed_categories=regressed_cats,
        insufficient_sample_categories=small_cats,
        incompatible_denominator_categories=incompat_denom_cats,
        improved_metrics=improved_metrics,
        regressed_metrics=regressed_metrics,
        unchanged_metrics=unchanged_metrics,
        unscorable_or_na_metrics=unscorable_or_na,
        quality_gates=gates,
        prompt_regression_proof=proof,
        limitations=tuple(limitations),
    )


# ---------------------------------------------------------------------------
# Markdown Rendering & Atomic Serialization (All 10 Required Sections)
# ---------------------------------------------------------------------------


def _fmt_float(val: float | None) -> str:
    return f"{val:.4f}" if val is not None else "N/A"


def _fmt_diff(val: float | None, pp: float | None) -> str:
    if val is None:
        return "N/A"
    if pp is not None:
        return f"{val:+.4f} ({pp:+.2f} pp)"
    return f"{val:+.2f}"


def render_comparison_markdown(report: ComparisonReport) -> str:
    """Render all 10 required comparison sections into Markdown."""
    b = report.baseline
    c = report.candidate
    comp = report.compatibility

    lines: list[str] = [
        f"# DocuMind Evaluation Comparison Report — `{report.overall_verdict}`",
        "",
        "## 1. Baseline and Candidate Metadata",
        "",
        "| Field | Baseline | Candidate |",
        "|---|---|---|",
        f"| Run ID | `{b.run_id}` | `{c.run_id}` |",
        f"| Timestamp (UTC) | `{b.created_at_utc}` | `{c.created_at_utc}` |",
        f"| Mode | `{b.mode}` | `{c.mode}` |",
        f"| Dataset (`sha256`) | `{b.dataset_version}` (`{b.dataset_sha256[:12]}...`) | "
        f"`{c.dataset_version}` (`{c.dataset_sha256[:12]}...`) |",
        f"| Corpus Manifest | `{b.corpus_manifest_sha256[:12]}...` | "
        f"`{c.corpus_manifest_sha256[:12]}...` |",
        f"| Embedding | `{b.embedding_provider}:{b.embedding_model}` | "
        f"`{c.embedding_provider}:{c.embedding_model}` |",
        f"| Reranker | `{b.reranker_provider}:{b.reranker_model}` | "
        f"`{c.reranker_provider}:{c.reranker_model}` |",
        f"| Answer LLM | `{b.llm_provider}:{b.llm_model}` | `{c.llm_provider}:{c.llm_model}` |",
        f"| Judge / Rubric | `{b.judge_model}` / `{b.judge_rubric_version}` | "
        f"`{c.judge_model}` / `{c.judge_rubric_version}` |",
        f"| Run Complete | `{b.run_complete}` ({b.completed_samples}/{b.selected_samples}) | "
        f"`{c.run_complete}` ({c.completed_samples}/{c.selected_samples}) |",
        f"| Pipeline Version | `{b.pipeline_version}` | `{c.pipeline_version}` |",
        "",
        "## 2. Compatibility Assessment",
        "",
        f"- **Status:** `{comp.status}` (`comparable={comp.comparable}`, "
        f"`semantic_comparable={comp.semantic_comparable}`)",
        f"- **Strict Mode:** `{report.strict_mode}` "
        f"(`allow_incompatible_override={comp.allow_incompatible_override}`)",
        f"- **Summary:** {comp.summary}",
        "",
    ]
    if comp.findings:
        for finding in comp.findings:
            lines.append(
                f"- **[{finding.severity.upper()}] `{finding.code}` (`{finding.field}`):** "
                f"{finding.message}"
            )
    else:
        lines.append("- No compatibility discrepancies detected.")

    lines.extend(
        [
            "",
            "## 3. Overall Evaluation Result",
            "",
            f"- **Overall Verdict:** **`{report.overall_verdict}`**",
            f"- **Generated (UTC):** `{report.generated_at_utc}`",
            "",
            "## 4. Metric-by-Metric Comparisons",
            "",
            "| Group | Metric | Direction | Baseline | Candidate | Delta | "
            "Status | Scored (B / C) |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )

    for m in (
        list(report.deterministic_comparisons.values())
        + list(report.semantic_comparisons.values())
        + list(report.latency_comparisons.values())
    ):
        lines.append(
            f"| `{m.metric_group}` | `{m.metric_name}` | `{m.direction}` | "
            f"{_fmt_float(m.baseline_value)} | {_fmt_float(m.candidate_value)} | "
            f"{_fmt_diff(m.absolute_diff, m.percentage_point_diff)} | "
            f"`{m.status}` | `{m.baseline_scored_count} / {m.candidate_scored_count}` |"
        )

    lines.extend(
        [
            "",
            "## 5. Per-Category Breakdown",
            "",
            "| Category | Samples (B/C) | Status | Small Sample | Denom OK | "
            "Improved | Regressed |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for cat, bd in report.category_comparisons.items():
        imp_s = ", ".join(bd.improved_metrics) or "none"
        reg_s = ", ".join(bd.regressed_metrics) or "none"
        lines.append(
            f"| `{cat}` | `{bd.baseline_sample_count}/{bd.candidate_sample_count}` | "
            f"`{bd.category_status}` | `{bd.small_sample_warning}` | "
            f"`{bd.denominator_compatible}` | `{imp_s}` | `{reg_s}` |"
        )

    lines.extend(
        [
            "",
            "## 6. Quality-Gate Results",
            "",
            "| Gate | Metric | Rule | Baseline | Candidate | Status | Reason |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for gate in report.quality_gates:
        lines.append(
            f"| `{gate.gate_name}` | `{gate.metric_name}` | `{gate.rule}` | "
            f"{_fmt_float(gate.baseline_value)} | {_fmt_float(gate.candidate_value)} | "
            f"`{gate.status}` | {gate.reason} |"
        )

    lines.extend(
        [
            "",
            "## 7. Regressions and Improvements",
            "",
            f"- **Improved Metrics:** `{list(report.improved_metrics)}`",
            f"- **Regressed Metrics:** `{list(report.regressed_metrics)}`",
            f"- **Unchanged Metrics:** `{list(report.unchanged_metrics)}`",
            f"- **Improved Categories:** `{list(report.improved_categories)}`",
            f"- **Regressed Categories:** `{list(report.regressed_categories)}`",
            "",
            "## 8. Unscorable and Not-Applicable Metrics",
            "",
            f"- **Unscorable / Not Comparable:** `{list(report.unscorable_or_na_metrics)}`",
            f"- **Insufficient-Sample Cats:** `{list(report.insufficient_sample_categories)}`",
            (
                "- **Incompatible-Denom Cats:** "
                f"`{list(report.incompatible_denominator_categories)}`"
            ),
            "",
            "## 9. Prompt-Regression Proof Results",
            "",
            f"- **Executed:** `{report.prompt_regression_proof.executed}` "
            f"(`structural_proof={report.prompt_regression_proof.is_structural_proof}`)",
            f"- **Good Fixture Verdict:** `{report.prompt_regression_proof.good_fixture_verdict}`",
            (
                "- **Degraded Verdict:** "
                f"`{report.prompt_regression_proof.degraded_comparison_verdict}`"
            ),
            (
                "- **Detected Regressions:** "
                f"`{list(report.prompt_regression_proof.detected_regressions)}`"
            ),
            f"- **Failed Gates:** `{list(report.prompt_regression_proof.failed_gates)}`",
            f"- **Disclosure:** {report.prompt_regression_proof.disclosure}",
            "",
            "## 10. Limitations and Interpretation Notes",
            "",
        ]
    )
    for lim in report.limitations:
        lines.append(f"- {lim}")
    lines.append("")
    return "\n".join(lines)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_cmp_", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def write_comparison_reports(
    report: ComparisonReport,
    *,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Write comparison.json and comparison.md atomically under output_dir."""
    json_path = output_dir / "comparison.json"
    md_path = output_dir / "comparison.md"
    _atomic_write_text(json_path, report.model_dump_json(indent=2) + "\n")
    _atomic_write_text(md_path, render_comparison_markdown(report))
    return json_path, md_path


# ---------------------------------------------------------------------------
# CLI Entrypoint (0=PASS, 1=FAIL, 2=ERROR, 3=INCONCLUSIVE)
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m documind.evaluation.compare",
        description="Compare DocuMind baseline and candidate reports with quality gates.",
    )
    parser.add_argument("--baseline", type=Path, required=True, help="Baseline report.json path.")
    parser.add_argument("--candidate", type=Path, required=True, help="Candidate report.json path.")
    parser.add_argument(
        "--output-dir", type=Path, default=None, help="Directory for comparison outputs."
    )
    parser.add_argument(
        "--thresholds", type=Path, default=None, help="Optional ComparisonThresholds JSON file."
    )
    parser.add_argument(
        "--strict", action="store_true", help="Fail (exit 1) on incompatible reports."
    )
    parser.add_argument(
        "--allow-incompatible",
        action="store_true",
        help="Explicitly override incompatibility blocks (documented in output).",
    )
    parser.add_argument(
        "--include-regression-proof",
        action="store_true",
        help="Also execute the deterministic structural prompt-regression proof and embed summary.",
    )
    parser.add_argument("--min-recall", type=float, default=None)
    parser.add_argument("--min-mrr", type=float, default=None)
    parser.add_argument("--min-ndcg", type=float, default=None)
    parser.add_argument("--min-citation-validity", type=float, default=None)
    parser.add_argument("--min-no-answer-accuracy", type=float, default=None)
    parser.add_argument("--min-faithfulness", type=float, default=None)
    parser.add_argument("--min-answer-relevancy", type=float, default=None)
    parser.add_argument("--max-false-abstention-rate", type=float, default=None)
    return parser


def _load_thresholds(args: argparse.Namespace) -> ComparisonThresholds:
    data: dict[str, Any] = {}
    if args.thresholds is not None:
        if not args.thresholds.is_file():
            msg = f"Thresholds config file not found: {args.thresholds}"
            raise ReportValidationError(msg)
        loaded = json.loads(args.thresholds.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            msg = "Thresholds file must contain a JSON object."
            raise ReportValidationError(msg)
        data.update(loaded)

    cli_overrides = {
        "min_recall_at_k": args.min_recall,
        "min_mrr": args.min_mrr,
        "min_ndcg_at_k": args.min_ndcg,
        "min_citation_validity": args.min_citation_validity,
        "min_no_answer_accuracy": args.min_no_answer_accuracy,
        "min_faithfulness": args.min_faithfulness,
        "min_answer_relevancy": args.min_answer_relevancy,
        "max_false_abstention_rate": args.max_false_abstention_rate,
    }
    for k, v in cli_overrides.items():
        if v is not None:
            data[k] = v
    return ComparisonThresholds.model_validate(data)


def exit_code_for_verdict(verdict: OverallVerdict) -> int:
    """Map OverallVerdict to deterministic CLI exit code (0=PASS, 1=FAIL, 3=INCONCLUSIVE)."""
    if verdict == "PASS":
        return 0
    if verdict == "FAIL":
        return 1
    return 3


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for comparing baseline and candidate evaluation reports."""
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        baseline = load_and_validate_report(args.baseline)
        candidate = load_and_validate_report(args.candidate)
        thresholds = _load_thresholds(args)
        proof_summary: PromptRegressionProofSummary | None = None
        if args.include_regression_proof:
            from documind.evaluation.regression_proof import run_structural_prompt_regression_proof

            proof_summary = run_structural_prompt_regression_proof(thresholds=thresholds).summary

        result = compare_reports(
            baseline,
            candidate,
            thresholds=thresholds,
            allow_incompatible=args.allow_incompatible,
            strict=args.strict,
            prompt_regression_proof=proof_summary,
        )
        json_path: Path | None = None
        md_path: Path | None = None
        if args.output_dir is not None:
            json_path, md_path = write_comparison_reports(result, output_dir=args.output_dir)
    except Exception as exc:
        print(f"Comparison failed ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 2

    print(
        f"Comparison verdict={result.overall_verdict} compatibility={result.compatibility.status} "
        f"improved={len(result.improved_metrics)} regressed={len(result.regressed_metrics)}"
    )
    if json_path is not None and md_path is not None:
        print(f"Outputs: {json_path} | {md_path}")
    return exit_code_for_verdict(result.overall_verdict)


if __name__ == "__main__":
    # Run via canonical module so Pydantic classes match submodules (e.g. regression_proof).
    from documind.evaluation.compare import main as _package_main

    raise SystemExit(_package_main())
