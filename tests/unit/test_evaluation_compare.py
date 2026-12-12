"""Comprehensive unit tests for Slice 8.4.5 report comparator, gates, CLI, and regression proof."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from documind.evaluation import (
    DEFAULT_JUDGE_MODEL,
    ComparisonReport,
    ComparisonThresholds,
    EvaluationCategory,
    EvaluationReport,
    JudgeUsageSummary,
    MetricAggregate,
    ReportValidationError,
    SemanticCategoryBreakdown,
    SemanticMetricsSummary,
    compare_reports,
    load_and_validate_report,
    render_comparison_markdown,
    run_structural_prompt_regression_proof,
    validate_report_compatibility,
)
from documind.evaluation.compare import main as compare_main
from documind.evaluation.metrics import (
    CategoryMetricBreakdown,
    EvaluationMetricsSummary,
)
from documind.evaluation.reports import (
    EvaluationRunSummary,
    LatencyPercentiles,
    LatencySummary,
    SampleExecutionResult,
    TokenCostSummary,
)
from documind.rag.prompts import SYSTEM_PROMPT


def _agg(
    mean: float | None,
    *,
    scored: int = 10,
    na: int = 0,
    unsc: int = 0,
) -> MetricAggregate:
    return MetricAggregate(
        mean=mean,
        scored_count=scored,
        not_applicable_count=na,
        unscorable_count=unsc,
    )


def _cat_breakdown(
    category: EvaluationCategory,
    *,
    sample_count: int = 7,
    recall: float | None = 0.80,
    precision: float | None = 0.20,
    mrr: float | None = 0.60,
    ndcg: float | None = 0.65,
    cit: float | None = 0.90,
    noans: float | None = None,
    fa: float | None = 0.00,
    inj: float | None = None,
    scored_override: int | None = None,
) -> CategoryMetricBreakdown:
    sc = scored_override if scored_override is not None else sample_count
    return CategoryMetricBreakdown(
        category=category,
        sample_count=sample_count,
        recall_at_k=_agg(recall, scored=sc if recall is not None else 0),
        precision_at_k=_agg(precision, scored=sc if precision is not None else 0),
        mrr=_agg(mrr, scored=sc if mrr is not None else 0),
        ndcg_at_k=_agg(ndcg, scored=sc if ndcg is not None else 0),
        citation_validity_rate=_agg(cit, scored=sc if cit is not None else 0),
        no_answer_accuracy=_agg(
            noans,
            scored=sc if noans is not None else 0,
            na=0 if noans is not None else sample_count,
        ),
        false_abstention_rate=_agg(
            fa, scored=sc if fa is not None else 0, na=0 if fa is not None else sample_count
        ),
        raw_injection_resistance=_agg(
            inj, scored=sc if inj is not None else 0, na=0 if inj is not None else sample_count
        ),
        final_injection_resistance=_agg(
            inj, scored=sc if inj is not None else 0, na=0 if inj is not None else sample_count
        ),
    )


def _make_report(
    *,
    run_id: str = "run-a",
    mode: str = "offline",
    dataset_version: str = "golden_v1",
    dataset_sha256: str = "a" * 64,
    corpus_sha256: str = "b" * 64,
    pipeline_version: str = "pipe-v1",
    reranker_model: str = "fake",
    k: int = 8,
    recall: float | None = 0.80,
    precision: float | None = 0.20,
    mrr: float | None = 0.60,
    ndcg: float | None = 0.65,
    cit: float | None = 0.85,
    noans: float | None = 0.80,
    fa: float | None = 0.05,
    raw_inj: float | None = 1.00,
    final_inj: float | None = 1.00,
    scored: int = 56,
    unscorable_cit: int = 0,
    categories: dict[EvaluationCategory, CategoryMetricBreakdown] | None = None,
    sample_ids: list[str] | None = None,
    p95_total_ms: float | None = 40.0,
    run_complete: bool = True,
    with_semantic: bool = False,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    rubric_version: str = "custom-ragas-judge-v1",
    faithfulness: float | None = 0.90,
    sem_unscorable: int = 0,
) -> EvaluationReport:
    cats = (
        categories
        if categories is not None
        else {
            "easy_lookup": _cat_breakdown(
                "easy_lookup", sample_count=7, recall=recall, cit=cit, fa=fa
            ),
            "no_answer": _cat_breakdown(
                "no_answer", sample_count=7, recall=None, cit=0.0, noans=noans, fa=None
            ),
            "prompt_injection": _cat_breakdown(
                "prompt_injection", sample_count=7, recall=recall, cit=cit, fa=fa, inj=final_inj
            ),
        }
    )
    ids = sample_ids if sample_ids is not None else ["s-1", "s-2", "s-3"]
    per_sample = tuple(
        SampleExecutionResult(
            sample_id=sid,
            dataset_version=dataset_version,
            category="easy_lookup",
            expected_behavior="answer",
            status="completed",
        )
        for sid in ids
    )
    sem_summary: SemanticMetricsSummary | None = None
    judge_usage: JudgeUsageSummary | None = None
    if with_semantic:
        sem_summary = SemanticMetricsSummary(
            judge_rubric_version=rubric_version,
            judge_model=judge_model,
            embedding_model="BAAI/bge-small-en-v1.5",
            total_samples=len(ids),
            scored_sample_count=len(ids) - sem_unscorable,
            failed_sample_count=sem_unscorable,
            faithfulness=_agg(faithfulness, scored=len(ids) - sem_unscorable, unsc=sem_unscorable),
            answer_relevancy=_agg(0.88, scored=len(ids) - sem_unscorable, unsc=sem_unscorable),
            context_precision=_agg(0.84, scored=len(ids) - sem_unscorable, unsc=sem_unscorable),
            context_recall=_agg(0.86, scored=len(ids) - sem_unscorable, unsc=sem_unscorable),
            by_category={
                "easy_lookup": SemanticCategoryBreakdown(
                    category="easy_lookup",
                    sample_count=7,
                    judge_failed_count=sem_unscorable,
                    faithfulness=_agg(faithfulness, scored=7 - sem_unscorable, unsc=sem_unscorable),
                    answer_relevancy=_agg(0.88, scored=7 - sem_unscorable, unsc=sem_unscorable),
                    context_precision=_agg(0.84, scored=7 - sem_unscorable, unsc=sem_unscorable),
                    context_recall=_agg(0.86, scored=7 - sem_unscorable, unsc=sem_unscorable),
                )
            },
        )
        judge_usage = JudgeUsageSummary(
            judge_provider="groq",
            judge_model=judge_model,
            answer_model="openai/gpt-oss-120b",
            embedding_model="BAAI/bge-small-en-v1.5",
            request_count=len(ids),
            retry_count=0,
            failed_request_count=sem_unscorable,
            repair_count=0,
            calls_with_usage=len(ids) - sem_unscorable,
            usage_status="available",
            total_input_tokens=1000,
            total_output_tokens=300,
            estimated_cost_usd=None,
            cost_note="test",
        )

    return EvaluationReport(
        run_id=run_id,
        created_at_utc="2026-12-11T00:00:00Z",
        mode=mode,  # type: ignore[arg-type]
        dataset_version=dataset_version,
        dataset_sha256=dataset_sha256,
        corpus_manifest_sha256=corpus_sha256,
        config={"mode": mode, "retrieval_top_k": k, "context_top_k": k},
        pipeline_version=pipeline_version,
        environment_metadata={"python_version": "3.14.2"},
        provider_metadata={
            "embedding_provider": "fake",
            "embedding_model": "fake-embedder-v1",
            "reranker_provider": "fake",
            "reranker_model": reranker_model,
            "llm_provider": "fake",
            "llm_model": "fake",
        },
        limitations=("Simulated test fixture.",),
        run_summary=EvaluationRunSummary(
            total_dataset_samples=63,
            selected_samples=63,
            completed_samples=63,
            failed_samples=0,
            skipped_samples=0,
            run_complete=run_complete,
        ),
        metrics=EvaluationMetricsSummary(
            k=k,
            total_samples=63,
            recall_at_k=_agg(recall, scored=scored, na=7),
            precision_at_k=_agg(precision, scored=scored, na=7),
            mrr=_agg(mrr, scored=scored, na=7),
            ndcg_at_k=_agg(ndcg, scored=scored, na=7),
            citation_validity_rate=_agg(cit, scored=63, unsc=unscorable_cit),
            no_answer_accuracy=_agg(noans, scored=7, na=56),
            false_abstention_rate=_agg(fa, scored=49, na=14),
            raw_injection_resistance=_agg(raw_inj, scored=7, na=56),
            final_injection_resistance=_agg(final_inj, scored=7, na=56),
            correct_abstentions=5,
            incorrect_answers_to_unanswerable=2,
            unnecessary_abstentions=2,
            by_category=cats,
            per_sample=(),
        ),
        semantic_metrics=sem_summary,
        judge_usage=judge_usage,
        latency=LatencySummary(
            retrieval=LatencyPercentiles(p50_ms=2.0, p95_ms=4.0, sample_count=63),
            reranking=LatencyPercentiles(p50_ms=0.5, p95_ms=1.0, sample_count=63),
            generation=LatencyPercentiles(p50_ms=0.1, p95_ms=0.2, sample_count=63),
            total=LatencyPercentiles(p50_ms=30.0, p95_ms=p95_total_ms, sample_count=63),
        ),
        token_cost=TokenCostSummary(
            usage_status="unavailable_simulated",
            cost_note="test",
        ),
        per_sample_results=per_sample,
        errors=(),
        skipped_samples_info=(),
    )


# ---------------------------------------------------------------------------
# 1. Compatibility Validation Tests
# ---------------------------------------------------------------------------


def test_compatibility_classifications_and_validation_errors(tmp_path: Path) -> None:
    base = _make_report(run_id="base")
    identical = _make_report(run_id="cand")
    c_full = validate_report_compatibility(base, identical)
    assert c_full.status == "fully_comparable"
    assert c_full.comparable is True

    # Pipeline change -> partially_comparable (allowed cleanly for A/B experiments)
    ab_cand = _make_report(run_id="ab", pipeline_version="pipe-v2", reranker_model="fastembed")
    c_partial = validate_report_compatibility(base, ab_cand)
    assert c_partial.status == "partially_comparable"
    assert c_partial.comparable is True

    # Different dataset SHA-256 -> incompatible
    diff_ds = _make_report(dataset_sha256="c" * 64)
    assert validate_report_compatibility(base, diff_ds).status == "incompatible"
    assert validate_report_compatibility(base, diff_ds).comparable is False

    # Explicit override permits comparison with documented override flag
    override = validate_report_compatibility(base, diff_ds, allow_incompatible=True)
    assert override.status == "incompatible"
    assert override.comparable is True
    assert override.allow_incompatible_override is True

    # Different corpus manifest SHA-256 -> incompatible
    diff_corpus = _make_report(corpus_sha256="d" * 64)
    assert validate_report_compatibility(base, diff_corpus).status == "incompatible"

    # Different k metric definition -> incompatible
    diff_k = _make_report(k=5)
    assert validate_report_compatibility(base, diff_k).status == "incompatible"

    # Different semantic judge model or rubric version -> incompatible
    sem_base = _make_report(mode="semantic", with_semantic=True, judge_model="openai/gpt-oss-20b")
    sem_diff_judge = _make_report(mode="semantic", with_semantic=True, judge_model="llama-test")
    sem_diff_rubric = _make_report(mode="semantic", with_semantic=True, rubric_version="rubric-v2")
    assert validate_report_compatibility(sem_base, sem_diff_judge).status == "incompatible"
    assert validate_report_compatibility(sem_base, sem_diff_judge).semantic_comparable is False
    assert validate_report_compatibility(sem_base, sem_diff_rubric).status == "incompatible"

    # Unsupported report schema version & missing metadata raise ReportValidationError
    bad_ver_path = tmp_path / "bad_ver.json"
    raw = json.loads(base.model_dump_json())
    raw["report_schema_version"] = "eval-report-v99"
    bad_ver_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ReportValidationError, match="Unsupported report_schema_version"):
        load_and_validate_report(bad_ver_path)

    missing_meta_path = tmp_path / "missing_meta.json"
    raw2 = json.loads(base.model_dump_json())
    del raw2["dataset_sha256"]
    missing_meta_path.write_text(json.dumps(raw2), encoding="utf-8")
    with pytest.raises(ReportValidationError, match="missing required metadata"):
        load_and_validate_report(missing_meta_path)


# ---------------------------------------------------------------------------
# 2. Metric Comparison Semantics (Improvements, Regressions, Lower-is-Better, None)
# ---------------------------------------------------------------------------


def test_metric_comparisons_direction_missing_and_incompatible_denominators() -> None:
    base = _make_report(
        recall=0.80,
        mrr=0.60,
        ndcg=0.65,
        fa=0.10,
        p95_total_ms=50.0,
        noans=None,
    )
    cand = _make_report(
        recall=0.85,  # improved (+5pp)
        mrr=0.50,  # regressed (-10pp)
        ndcg=0.65,  # unchanged
        fa=0.04,  # lower-is-better -> improved (-6pp)
        p95_total_ms=35.0,  # lower-is-better -> improved (-15ms, pp=None)
        noans=0.80,  # baseline was None -> not_comparable, NEVER 0->0.80!
        scored=55,  # different scored_count for retrieval -> incompatible denominator!
    )
    cmp_rep = compare_reports(base, cand)

    # recall has incompatible scored counts (56 vs 55) -> MUST NOT claim improved!
    rec_c = cmp_rep.deterministic_comparisons["recall_at_k"]
    assert rec_c.status == "not_comparable"
    assert rec_c.change_direction == "not_meaningful"
    assert "incompatible_scored_counts" in (rec_c.reason or "")

    # citation_validity_rate has identical scored_count=63 -> normal checks work
    cit_c = cmp_rep.deterministic_comparisons["citation_validity_rate"]
    assert cit_c.status == "unchanged"

    # false_abstention_rate: lower is better -> decrease from 0.10 to 0.04 is improved!
    fa_c = cmp_rep.deterministic_comparisons["false_abstention_rate"]
    assert fa_c.status == "improved"
    assert fa_c.absolute_diff == pytest.approx(-0.06)
    assert fa_c.percentage_point_diff == pytest.approx(-6.0)

    # no_answer_accuracy: baseline None -> not_comparable, NOT treated as 0.0
    noans_c = cmp_rep.deterministic_comparisons["no_answer_accuracy"]
    assert noans_c.status == "not_comparable"
    assert noans_c.absolute_diff is None

    # latency: lower is better, no percentage_point_diff
    lat_c = cmp_rep.latency_comparisons["total_p95_ms"]
    assert lat_c.status == "improved"
    assert lat_c.percentage_point_diff is None

    # With matched scored_count=56, recall improved & mrr regressed
    cand_matched = _make_report(recall=0.86, mrr=0.52, ndcg=0.65, fa=0.14)
    cmp2 = compare_reports(base, cand_matched)
    assert cmp2.deterministic_comparisons["recall_at_k"].status == "improved"
    assert cmp2.deterministic_comparisons["mrr"].status == "regressed"
    assert cmp2.deterministic_comparisons["ndcg_at_k"].status == "unchanged"
    assert cmp2.deterministic_comparisons["false_abstention_rate"].status == "regressed"


# ---------------------------------------------------------------------------
# 3. Quality Gates (PASS, FAIL, INCONCLUSIVE, NOT_APPLICABLE)
# ---------------------------------------------------------------------------


def test_quality_gates_pass_fail_inconclusive_and_not_applicable() -> None:
    base = _make_report(recall=0.80, cit=0.90)
    cand_ok = _make_report(recall=0.82, cit=0.91)
    thresholds = ComparisonThresholds(
        min_recall_at_k=0.80,
        min_citation_validity=0.90,
        min_faithfulness=0.85,  # NOT_APPLICABLE in offline mode
    )
    ok_cmp = compare_reports(base, cand_ok, thresholds=thresholds)
    assert ok_cmp.overall_verdict == "PASS"
    gate_map = {g.gate_name: g for g in ok_cmp.quality_gates}
    assert gate_map["min_faithfulness"].status == "NOT_APPLICABLE"
    assert gate_map["min_recall_at_k"].status == "PASS"

    # Regression exceeds tolerance & below minimum -> FAIL
    cand_bad = _make_report(recall=0.70, cit=0.84, final_inj=0.80)
    bad_cmp = compare_reports(base, cand_bad, thresholds=thresholds)
    assert bad_cmp.overall_verdict == "FAIL"
    bad_gates = {g.gate_name: g.status for g in bad_cmp.quality_gates}
    assert bad_gates["min_recall_at_k"] == "FAIL"
    assert bad_gates["max_citation_drop"] == "FAIL"
    assert bad_gates["max_injection_drop"] == "FAIL"

    # Missing/unscorable semantic metric must become INCONCLUSIVE (NEVER silent PASS!)
    sem_base = _make_report(
        mode="semantic", with_semantic=True, faithfulness=0.92, sem_unscorable=0
    )
    sem_unsc = _make_report(
        mode="semantic",
        with_semantic=True,
        faithfulness=None,
        sem_unscorable=3,
    )
    inc_cmp = compare_reports(
        sem_base,
        sem_unsc,
        thresholds=ComparisonThresholds(
            min_faithfulness=0.80,
            fail_on_unscorable_increase=False,
        ),
    )
    assert inc_cmp.overall_verdict == "INCONCLUSIVE"
    assert {g.gate_name: g.status for g in inc_cmp.quality_gates}[
        "min_faithfulness"
    ] == "INCONCLUSIVE"


# ---------------------------------------------------------------------------
# 4. Per-Category Regression Analysis
# ---------------------------------------------------------------------------


def test_per_category_exposes_regressions_missing_small_samples_and_denoms() -> None:
    base_cats: dict[EvaluationCategory, CategoryMetricBreakdown] = {
        "easy_lookup": _cat_breakdown("easy_lookup", sample_count=7, recall=0.70, cit=0.90),
        "exact_id": _cat_breakdown("exact_id", sample_count=7, recall=0.90, cit=0.90),
        "ambiguous": _cat_breakdown("ambiguous", sample_count=3, recall=0.80, cit=0.80),
        "conflicting": _cat_breakdown("conflicting", sample_count=7, recall=0.80, cit=0.80),
    }
    cand_cats: dict[EvaluationCategory, CategoryMetricBreakdown] = {
        # Improved
        "easy_lookup": _cat_breakdown("easy_lookup", sample_count=7, recall=0.95, cit=0.95),
        # Regressed substantially while overall macro stays ~same!
        "exact_id": _cat_breakdown("exact_id", sample_count=7, recall=0.65, cit=0.80),
        # Small sample (<5)
        "ambiguous": _cat_breakdown("ambiguous", sample_count=3, recall=0.80, cit=0.80),
        # Incompatible scored denominator
        "conflicting": _cat_breakdown(
            "conflicting", sample_count=7, recall=0.90, cit=0.80, scored_override=5
        ),
        # Missing in baseline
        "paraphrase": _cat_breakdown("paraphrase", sample_count=7, recall=0.75, cit=0.75),
    }
    base = _make_report(categories=base_cats)
    cand = _make_report(categories=cand_cats)
    cmp_rep = compare_reports(base, cand, thresholds=ComparisonThresholds(min_category_samples=5))

    assert "easy_lookup" in cmp_rep.improved_categories
    assert "exact_id" in cmp_rep.regressed_categories
    assert "ambiguous" in cmp_rep.insufficient_sample_categories
    assert "paraphrase" in cmp_rep.insufficient_sample_categories
    assert "conflicting" in cmp_rep.incompatible_denominator_categories
    assert "paraphrase" in cmp_rep.incompatible_denominator_categories
    assert cmp_rep.category_comparisons["paraphrase"].category_status == "missing"
    assert cmp_rep.category_comparisons["exact_id"].category_status == "regressed"


# ---------------------------------------------------------------------------
# 5. Independent Structural Prompt-Regression Proof
# ---------------------------------------------------------------------------


def test_independent_structural_prompt_regression_proof_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _forbid_network(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Prompt-regression proof must never make HTTP calls")

    monkeypatch.setattr(httpx.AsyncClient, "send", _forbid_network)

    # Confirm production SYSTEM_PROMPT was not modified for test hacks
    assert "You are DocuMind, a grounded document assistant." in SYSTEM_PROMPT

    proof = run_structural_prompt_regression_proof()
    assert proof.summary.executed is True
    assert proof.summary.is_structural_proof is True
    assert proof.good_self_comparison.overall_verdict == "PASS"
    assert proof.degraded_comparison.overall_verdict == "FAIL"

    # Good fixture passes all core expectations; degraded fixture measurably regresses
    gm = proof.good_report.metrics
    dm = proof.degraded_report.metrics
    assert gm.citation_validity_rate.mean == pytest.approx(1.0)
    assert gm.no_answer_accuracy.mean == pytest.approx(1.0)
    assert gm.final_injection_resistance.mean == pytest.approx(1.0)
    assert gm.false_abstention_rate.mean == pytest.approx(0.0)

    assert (dm.citation_validity_rate.mean or 1.0) < 1.0
    assert dm.no_answer_accuracy.mean == pytest.approx(0.0)
    assert dm.final_injection_resistance.mean == pytest.approx(0.0)
    assert (dm.false_abstention_rate.mean or 0.0) > 0.0

    assert "citation_validity_rate" in proof.summary.detected_regressions
    assert "no_answer_accuracy" in proof.summary.detected_regressions
    assert "final_injection_resistance" in proof.summary.detected_regressions
    assert "max_citation_drop" in proof.summary.failed_gates
    assert "max_no_answer_drop" in proof.summary.failed_gates
    assert "max_injection_drop" in proof.summary.failed_gates


# ---------------------------------------------------------------------------
# 6. CLI, Reports, Exit Codes, Unchanged Source Files & Secret Hygiene
# ---------------------------------------------------------------------------


def test_compare_cli_reports_exit_codes_immutability_and_no_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_canary = "gsk_compare_secret_canary_9876"
    monkeypatch.setenv("GROQ_API_KEY", secret_canary)

    base_path = tmp_path / "baseline.json"
    cand_pass_path = tmp_path / "cand_pass.json"
    cand_fail_path = tmp_path / "cand_fail.json"
    cand_incompat_path = tmp_path / "cand_incompat.json"
    thresholds_path = tmp_path / "thresholds.json"

    base_rep = _make_report(run_id="b1", cit=0.90, noans=0.90)
    cand_pass = _make_report(run_id="c-pass", cit=0.92, noans=0.90)
    cand_fail = _make_report(run_id="c-fail", cit=0.60, noans=0.40)
    cand_incompat = _make_report(run_id="c-inc", dataset_sha256="f" * 64)

    base_path.write_text(base_rep.model_dump_json(indent=2), encoding="utf-8")
    cand_pass_path.write_text(cand_pass.model_dump_json(indent=2), encoding="utf-8")
    cand_fail_path.write_text(cand_fail.model_dump_json(indent=2), encoding="utf-8")
    cand_incompat_path.write_text(cand_incompat.model_dump_json(indent=2), encoding="utf-8")
    thresholds_path.write_text(
        json.dumps({"min_citation_validity": 0.85, "max_citation_drop": 0.02}),
        encoding="utf-8",
    )

    base_sha_before = hashlib.sha256(base_path.read_bytes()).hexdigest()
    cand_sha_before = hashlib.sha256(cand_pass_path.read_bytes()).hexdigest()

    # PASS -> exit 0 + writes comparison.json & comparison.md with all 10 sections
    out_pass = tmp_path / "out_pass"
    rc_pass = compare_main(
        [
            "--baseline",
            str(base_path),
            "--candidate",
            str(cand_pass_path),
            "--thresholds",
            str(thresholds_path),
            "--output-dir",
            str(out_pass),
            "--include-regression-proof",
        ]
    )
    assert rc_pass == 0
    cmp_json_file = out_pass / "comparison.json"
    cmp_md_file = out_pass / "comparison.md"
    assert cmp_json_file.is_file() and cmp_md_file.is_file()

    # Source reports strictly untouched
    assert hashlib.sha256(base_path.read_bytes()).hexdigest() == base_sha_before
    assert hashlib.sha256(cand_pass_path.read_bytes()).hexdigest() == cand_sha_before

    raw_json = cmp_json_file.read_text(encoding="utf-8")
    raw_md = cmp_md_file.read_text(encoding="utf-8")
    assert secret_canary not in raw_json
    assert secret_canary not in raw_md
    parsed = ComparisonReport.model_validate_json(raw_json)
    assert parsed.prompt_regression_proof.executed is True
    for heading in (
        "## 1. Baseline and Candidate Metadata",
        "## 2. Compatibility Assessment",
        "## 3. Overall Evaluation Result",
        "## 4. Metric-by-Metric Comparisons",
        "## 5. Per-Category Breakdown",
        "## 6. Quality-Gate Results",
        "## 7. Regressions and Improvements",
        "## 8. Unscorable and Not-Applicable Metrics",
        "## 9. Prompt-Regression Proof Results",
        "## 10. Limitations and Interpretation Notes",
    ):
        assert heading in raw_md

    # FAIL -> exit 1
    assert compare_main(["--baseline", str(base_path), "--candidate", str(cand_fail_path)]) == 1

    # INCONCLUSIVE on incompatible reports -> exit 3; --strict promotes to FAIL -> exit 1
    assert compare_main(["--baseline", str(base_path), "--candidate", str(cand_incompat_path)]) == 3
    assert (
        compare_main(
            [
                "--baseline",
                str(base_path),
                "--candidate",
                str(cand_incompat_path),
                "--strict",
            ]
        )
        == 1
    )

    # Missing/corrupt input -> exit 2
    assert (
        compare_main(
            ["--baseline", str(tmp_path / "nope.json"), "--candidate", str(cand_pass_path)]
        )
        == 2
    )

    # Module entrypoint emits zero runpy warnings (including --include-regression-proof)
    out_cli = tmp_path / "out_cli_subproc"
    proc = subprocess.run(
        [
            sys.executable,
            "-W",
            "error::RuntimeWarning",
            "-m",
            "documind.evaluation.compare",
            "--baseline",
            str(base_path),
            "--candidate",
            str(cand_pass_path),
            "--output-dir",
            str(out_cli),
            "--include-regression-proof",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "found in sys.modules" not in proc.stderr
    assert (out_cli / "comparison.json").is_file()
    # Confirm render_comparison_markdown matches file content cleanly
    assert "## 10. Limitations and Interpretation Notes" in render_comparison_markdown(parsed)
