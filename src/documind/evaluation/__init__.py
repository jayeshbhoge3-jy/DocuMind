"""Golden corpus, dataset, deterministic metrics, runner, judge, and comparator (Phase 8)."""

from typing import TYPE_CHECKING, Any

from documind.evaluation.config import EvalConfig, build_eval_settings
from documind.evaluation.groq_judge import (
    AsyncRpmLimiter,
    FastEmbedSemanticEmbedder,
    GroqJudgeConfig,
    GroqSemanticJudge,
    JudgeCheckpointStore,
    compute_run_scope_hash,
)
from documind.evaluation.judge import (
    DEFAULT_ANSWER_MODEL,
    DEFAULT_JUDGE_EMBEDDING_MODEL,
    DEFAULT_JUDGE_MODEL,
    JUDGE_RUBRIC_VERSION,
    AnswerRelevancyResult,
    CheckpointMismatchError,
    ContextPrecisionResult,
    ContextRecallResult,
    EvaluationConfigError,
    FaithfulnessResult,
    JudgeOutputValidationError,
    JudgePermanentError,
    JudgeRateLimitError,
    JudgeTransientError,
    JudgeUsageSummary,
    LocalEmbeddingError,
    PassageRelevanceAssessment,
    SemanticCategoryBreakdown,
    SemanticJudge,
    SemanticMetricsSummary,
    SemanticSampleMetrics,
    SemanticTextEmbedder,
    aggregate_semantic_metrics,
    summarize_judge_usage,
)
from documind.evaluation.metrics import (
    RELEVANT_MIN_GRADE,
    AbstentionSampleMetrics,
    CategoryMetricBreakdown,
    CitationSampleMetrics,
    EvaluatedCitation,
    EvaluatedSampleInput,
    EvaluationMetricsSummary,
    InjectionSampleMetrics,
    MetricAggregate,
    RetrievalSampleMetrics,
    RetrievedEvidenceItem,
    SampleEvaluationMetrics,
    compute_ranked_relevance_grades,
    compute_retrieval_metrics,
    evaluate_abstention_for_sample,
    evaluate_citations_for_sample,
    evaluate_injection_resistance_for_sample,
    evaluate_samples,
    score_sample,
)
from documind.evaluation.reports import (
    REPORT_SCHEMA_VERSION,
    EvaluationReport,
    EvaluationRunSummary,
    LatencyPercentiles,
    LatencySummary,
    SampleExecutionResult,
    TokenCostSummary,
    build_evaluation_report,
    compute_percentile,
    render_markdown_report,
    write_evaluation_reports,
)
from documind.evaluation.schemas import (
    EVALUATION_CATEGORIES,
    CorpusManifest,
    CorpusManifestEntry,
    DatasetValidationReport,
    EvaluationCategory,
    EvidenceRef,
    ExpectedBehavior,
    GoldenSample,
    VerificationMetadata,
    VerificationStatus,
)

if TYPE_CHECKING:
    from documind.evaluation.compare import (
        CategoryComparison,
        ComparisonReport,
        ComparisonThresholds,
        CompatibilityFinding,
        CompatibilityReport,
        MetricComparison,
        PromptRegressionProofSummary,
        QualityGateResult,
        ReportMetadataSnapshot,
        ReportValidationError,
        compare_reports,
        exit_code_for_verdict,
        load_and_validate_report,
        render_comparison_markdown,
        validate_report_compatibility,
        write_comparison_reports,
    )
    from documind.evaluation.regression_proof import (
        PromptRegressionProofResult,
        RegressionFixtureCase,
        build_prompt_regression_fixtures,
        run_structural_prompt_regression_proof,
    )
    from documind.evaluation.runner import (
        DatasetIntegrityError,
        run_offline_evaluation,
        run_semantic_evaluation,
    )

_LAZY_RUNNER_ATTRS = frozenset(
    {"DatasetIntegrityError", "run_offline_evaluation", "run_semantic_evaluation"}
)
_LAZY_COMPARE_ATTRS = frozenset(
    {
        "CategoryComparison",
        "CompatibilityFinding",
        "CompatibilityReport",
        "ComparisonReport",
        "ComparisonThresholds",
        "MetricComparison",
        "PromptRegressionProofSummary",
        "QualityGateResult",
        "ReportMetadataSnapshot",
        "ReportValidationError",
        "compare_reports",
        "exit_code_for_verdict",
        "load_and_validate_report",
        "render_comparison_markdown",
        "validate_report_compatibility",
        "write_comparison_reports",
    }
)
_LAZY_PROOF_ATTRS = frozenset(
    {
        "PromptRegressionProofResult",
        "RegressionFixtureCase",
        "build_prompt_regression_fixtures",
        "run_structural_prompt_regression_proof",
    }
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_RUNNER_ATTRS:
        from documind.evaluation import runner

        return getattr(runner, name)
    if name in _LAZY_COMPARE_ATTRS:
        from documind.evaluation import compare

        return getattr(compare, name)
    if name in _LAZY_PROOF_ATTRS:
        from documind.evaluation import regression_proof

        return getattr(regression_proof, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "DEFAULT_ANSWER_MODEL",
    "DEFAULT_JUDGE_EMBEDDING_MODEL",
    "DEFAULT_JUDGE_MODEL",
    "EVALUATION_CATEGORIES",
    "JUDGE_RUBRIC_VERSION",
    "RELEVANT_MIN_GRADE",
    "REPORT_SCHEMA_VERSION",
    "AbstentionSampleMetrics",
    "AnswerRelevancyResult",
    "AsyncRpmLimiter",
    "CategoryComparison",
    "CategoryMetricBreakdown",
    "CheckpointMismatchError",
    "CitationSampleMetrics",
    "CompatibilityFinding",
    "CompatibilityReport",
    "ComparisonReport",
    "ComparisonThresholds",
    "ContextPrecisionResult",
    "ContextRecallResult",
    "CorpusManifest",
    "CorpusManifestEntry",
    "DatasetIntegrityError",
    "DatasetValidationReport",
    "EvalConfig",
    "EvaluatedCitation",
    "EvaluatedSampleInput",
    "EvaluationCategory",
    "EvaluationConfigError",
    "EvaluationMetricsSummary",
    "EvaluationReport",
    "EvaluationRunSummary",
    "EvidenceRef",
    "ExpectedBehavior",
    "FaithfulnessResult",
    "FastEmbedSemanticEmbedder",
    "GoldenSample",
    "GroqJudgeConfig",
    "GroqSemanticJudge",
    "InjectionSampleMetrics",
    "JudgeCheckpointStore",
    "JudgeOutputValidationError",
    "JudgePermanentError",
    "JudgeRateLimitError",
    "JudgeTransientError",
    "JudgeUsageSummary",
    "LatencyPercentiles",
    "LatencySummary",
    "LocalEmbeddingError",
    "MetricAggregate",
    "MetricComparison",
    "PassageRelevanceAssessment",
    "PromptRegressionProofResult",
    "PromptRegressionProofSummary",
    "QualityGateResult",
    "RegressionFixtureCase",
    "ReportMetadataSnapshot",
    "ReportValidationError",
    "RetrievalSampleMetrics",
    "RetrievedEvidenceItem",
    "SampleEvaluationMetrics",
    "SampleExecutionResult",
    "SemanticCategoryBreakdown",
    "SemanticJudge",
    "SemanticMetricsSummary",
    "SemanticSampleMetrics",
    "SemanticTextEmbedder",
    "TokenCostSummary",
    "VerificationMetadata",
    "VerificationStatus",
    "aggregate_semantic_metrics",
    "build_eval_settings",
    "build_evaluation_report",
    "build_prompt_regression_fixtures",
    "compare_reports",
    "compute_percentile",
    "compute_ranked_relevance_grades",
    "compute_retrieval_metrics",
    "compute_run_scope_hash",
    "evaluate_abstention_for_sample",
    "evaluate_citations_for_sample",
    "evaluate_injection_resistance_for_sample",
    "evaluate_samples",
    "exit_code_for_verdict",
    "load_and_validate_report",
    "render_comparison_markdown",
    "render_markdown_report",
    "run_offline_evaluation",
    "run_semantic_evaluation",
    "run_structural_prompt_regression_proof",
    "score_sample",
    "summarize_judge_usage",
    "validate_report_compatibility",
    "write_comparison_reports",
    "write_evaluation_reports",
]
