"""Offline Mode A & Semantic Mode B evaluation runner orchestration and CLI (Slices 8.4.3–8.4.4)."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import os
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, get_args

from pydantic import SecretStr

from documind.core.logging import get_logger
from documind.core.settings import Settings
from documind.evaluation.config import (
    EvalConfig,
    EvaluationMode,
    OfflineRerankerProvider,
)
from documind.evaluation.corpus import load_dataset, load_manifest, validate_dataset
from documind.evaluation.groq_judge import (
    GroqJudgeConfig,
    GroqSemanticJudge,
    JudgeCheckpointStore,
    compute_run_scope_hash,
)
from documind.evaluation.judge import (
    DEFAULT_ANSWER_MODEL,
    DEFAULT_JUDGE_EMBEDDING_MODEL,
    DEFAULT_JUDGE_MODEL,
    EvaluationConfigError,
    JudgeUsageSummary,
    SemanticJudge,
    SemanticMetricsSummary,
    SemanticSampleMetrics,
    aggregate_semantic_metrics,
    build_failed_sample_metrics,
    determine_applicability,
    normalize_passages,
    summarize_judge_usage,
)
from documind.evaluation.metrics import EvaluatedSampleInput, evaluate_samples
from documind.evaluation.offline import (
    OfflineSampleOutcome,
    execute_offline_sample,
    prepare_offline_workspace,
)
from documind.evaluation.reports import (
    EvaluationReport,
    build_evaluation_report,
    write_evaluation_reports,
)
from documind.evaluation.schemas import EvaluationCategory, GoldenSample

logger = get_logger(__name__)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file cleanly in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


class DatasetIntegrityError(ValueError):
    """Raised when dataset schemas, corpus files, or SHA-256 checksums fail validation."""


def _select_samples(
    samples: list[GoldenSample],
    config: EvalConfig,
) -> tuple[list[GoldenSample], list[dict[str, str]]]:
    selected: list[GoldenSample] = []
    skipped_info: list[dict[str, str]] = []
    allowed_cats = set(config.categories)

    for sample in samples:
        if allowed_cats and sample.category not in allowed_cats:
            skipped_info.append({"sample_id": sample.sample_id, "reason": "filtered_by_category"})
            continue
        if config.limit is not None and len(selected) >= config.limit:
            skipped_info.append({"sample_id": sample.sample_id, "reason": "excluded_by_limit"})
            continue
        selected.append(sample)

    return selected, skipped_info


async def run_offline_evaluation(
    config: EvalConfig,
    *,
    llm_factory: Any | None = None,
    write_reports: bool = True,
    run_id: str | None = None,
    created_at_utc: str | None = None,
) -> tuple[EvaluationReport, Path | None, Path | None]:
    """Execute deterministic Mode A offline evaluation and emit JSON/Markdown reports."""
    if config.mode != "offline":
        msg = (
            "run_offline_evaluation requires config.mode == 'offline'; use run_semantic_evaluation."
        )
        raise EvaluationConfigError(msg)
    return await _execute_evaluation_run(
        config,
        judge=None,
        llm_factory=llm_factory,
        write_reports=write_reports,
        run_id=run_id,
        created_at_utc=created_at_utc,
    )


def _resolve_groq_api_key(explicit_key: str | None) -> SecretStr | None:
    if explicit_key is not None and explicit_key.strip():
        return SecretStr(explicit_key.strip())
    env_key = os.environ.get("GROQ_API_KEY", "").strip()
    if env_key:
        return SecretStr(env_key)
    with contextlib.suppress(Exception):
        settings_key = Settings().groq_api_key.strip()
        if settings_key:
            return SecretStr(settings_key)
    return None


async def run_semantic_evaluation(
    config: EvalConfig,
    *,
    judge: SemanticJudge | None = None,
    groq_api_key: str | None = None,
    allow_live_groq: bool = False,
    llm_factory: Any | None = None,
    write_reports: bool = True,
    run_id: str | None = None,
    created_at_utc: str | None = None,
) -> tuple[EvaluationReport, Path | None, Path | None]:
    """Execute Mode B semantic evaluation using an injected judge or explicit opt-in Groq."""
    semantic_cfg = (
        config
        if config.mode == "semantic"
        else config.model_copy(
            update={
                "mode": "semantic",
                "judge_provider": "groq"
                if config.judge_provider == "none"
                else config.judge_provider,
            }
        )
    )
    owns_judge = False
    active_judge = judge
    if active_judge is None:
        secret_key = _resolve_groq_api_key(groq_api_key) if allow_live_groq else None
        judge_cfg = GroqJudgeConfig(
            judge_model=semantic_cfg.judge_model,
            answer_model_ref=semantic_cfg.answer_model_ref,
            allow_same_judge_model=semantic_cfg.allow_same_judge_model,
            groq_api_key=secret_key,
            allow_live_api=allow_live_groq,
            timeout_seconds=semantic_cfg.judge_timeout_seconds,
            rpm=semantic_cfg.judge_rpm,
            concurrency=semantic_cfg.judge_concurrency,
            max_retries=semantic_cfg.judge_max_retries,
            use_local_embeddings=semantic_cfg.judge_use_local_embeddings,
            embedding_model=semantic_cfg.judge_embedding_model,
            embedding_local_files_only=semantic_cfg.judge_embedding_local_files_only,
        )
        active_judge = GroqSemanticJudge(judge_cfg)
        owns_judge = True

    try:
        return await _execute_evaluation_run(
            semantic_cfg,
            judge=active_judge,
            llm_factory=llm_factory,
            write_reports=write_reports,
            run_id=run_id,
            created_at_utc=created_at_utc,
        )
    finally:
        if owns_judge:
            await active_judge.aclose()


async def _score_semantic_outcomes(
    outcomes: Sequence[OfflineSampleOutcome],
    *,
    config: EvalConfig,
    judge: SemanticJudge,
    dataset_sha256: str,
    corpus_manifest_sha256: str,
    pipeline_version: str,
) -> tuple[list[SemanticSampleMetrics], SemanticMetricsSummary, JudgeUsageSummary]:
    run_scope = compute_run_scope_hash(
        dataset_sha256=dataset_sha256,
        corpus_manifest_sha256=corpus_manifest_sha256,
        pipeline_version=pipeline_version,
        judge_model=judge.judge_model,
        answer_model_ref=config.answer_model_ref,
        use_local_embeddings=config.judge_use_local_embeddings,
        embedding_model=judge.embedding_model,
    )

    read_ckpt: JudgeCheckpointStore | None = None
    if config.resume_checkpoint_path is not None:
        read_ckpt = JudgeCheckpointStore(path=config.resume_checkpoint_path, run_scope=run_scope)
        read_ckpt.load()

    write_path = config.checkpoint_path or config.resume_checkpoint_path
    write_ckpt: JudgeCheckpointStore | None = None
    if write_path is not None:
        write_ckpt = JudgeCheckpointStore(path=write_path, run_scope=run_scope)
        if read_ckpt is not None:
            write_ckpt.seed_completed(read_ckpt.load())
        elif write_path.exists():
            write_ckpt.load()

    results: list[SemanticSampleMetrics] = []
    seen_sample_ids: set[str] = set()

    for out in outcomes:
        sample = out.sample
        if sample.sample_id in seen_sample_ids:
            continue
        seen_sample_ids.add(sample.sample_id)

        if out.status != "completed" or out.evaluated_input is None:
            app = determine_applicability(
                sample,
                final_answer=None,
                passages=(),
                insufficient_evidence=None,
            )
            results.append(
                build_failed_sample_metrics(
                    sample,
                    judge_model=judge.judge_model,
                    applicability=app,
                    error_type=out.error_type or "ExecutionError",
                    error_message=out.error_message
                    or "RAG sample execution failed prior to judge.",
                )
            )
            continue

        cached_res = read_ckpt.get_completed(sample.sample_id) if read_ckpt is not None else None
        if cached_res is None and write_ckpt is not None:
            cached_res = write_ckpt.get_completed(sample.sample_id)
        if cached_res is not None:
            results.append(cached_res)
            continue

        ev_in = out.evaluated_input
        passages = normalize_passages(ev_in.retrieved_items)
        sem_res = await judge.judge_sample(
            sample,
            final_answer=ev_in.final_answer,
            passages=ev_in.retrieved_items,
            insufficient_evidence=ev_in.insufficient_evidence,
        )
        _ = passages
        results.append(sem_res)
        if write_ckpt is not None and sem_res.status == "completed":
            write_ckpt.save_completed(sem_res)

    sem_summary = aggregate_semantic_metrics(
        results,
        judge_model=judge.judge_model,
        embedding_model=judge.embedding_model,
    )
    usage_summary = summarize_judge_usage(
        results,
        judge_provider=config.judge_provider if config.judge_provider != "none" else "groq",
        judge_model=judge.judge_model,
        answer_model=config.answer_model_ref,
        embedding_model=judge.embedding_model,
        input_cost_per_1m=config.judge_input_cost_per_1m_tokens,
        output_cost_per_1m=config.judge_output_cost_per_1m_tokens,
    )
    return results, sem_summary, usage_summary


async def _execute_evaluation_run(
    config: EvalConfig,
    *,
    judge: SemanticJudge | None,
    llm_factory: Any | None = None,
    write_reports: bool = True,
    run_id: str | None = None,
    created_at_utc: str | None = None,
) -> tuple[EvaluationReport, Path | None, Path | None]:
    if not config.dataset_path.is_file():
        msg = f"Evaluation dataset not found: {config.dataset_path}"
        raise FileNotFoundError(msg)
    manifest_path = config.resolved_manifest_path
    if not manifest_path.is_file():
        msg = f"Corpus manifest not found: {manifest_path}"
        raise FileNotFoundError(msg)

    is_golden = config.dataset_path.name == "golden_v1.jsonl"
    validation = validate_dataset(
        config.dataset_path,
        config.corpus_dir,
        min_samples=60 if is_golden else 1,
        require_all_categories=is_golden,
    )
    if not validation.is_valid:
        joined = "; ".join(validation.errors[:10])
        msg = f"Dataset/corpus validation failed: {joined}"
        raise DatasetIntegrityError(msg)

    manifest = load_manifest(config.corpus_dir)
    all_samples = load_dataset(config.dataset_path)
    dataset_sha256 = sha256_file(config.dataset_path)
    manifest_sha256 = sha256_file(manifest_path)

    selected_samples, skipped_info = _select_samples(all_samples, config)
    now_dt = datetime.now(UTC)
    effective_ts = created_at_utc or now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    effective_run_id = run_id or f"{config.run_name}-{now_dt.strftime('%Y%m%dT%H%M%SZ')}"

    bundle = await prepare_offline_workspace(manifest, config)
    outcomes: list[OfflineSampleOutcome] = []
    sem_results: list[SemanticSampleMetrics] | None = None
    sem_summary: SemanticMetricsSummary | None = None
    judge_usage: JudgeUsageSummary | None = None
    try:
        for sample in selected_samples:
            outcome = await execute_offline_sample(
                sample,
                bundle=bundle,
                llm_factory=llm_factory,
            )
            outcomes.append(outcome)

        evaluated_inputs: list[EvaluatedSampleInput] = [
            out.evaluated_input
            for out in outcomes
            if out.status == "completed" and out.evaluated_input is not None
        ]
        metrics_summary = evaluate_samples(evaluated_inputs, k=config.retrieval_top_k)

        if judge is not None:
            sem_results, sem_summary, judge_usage = await _score_semantic_outcomes(
                outcomes,
                config=config,
                judge=judge,
                dataset_sha256=dataset_sha256,
                corpus_manifest_sha256=manifest_sha256,
                pipeline_version=bundle.pipeline_version,
            )

        report = build_evaluation_report(
            run_id=effective_run_id,
            config=config,
            bundle=bundle,
            dataset_sha256=dataset_sha256,
            corpus_manifest_sha256=manifest_sha256,
            total_dataset_samples=len(all_samples),
            outcomes=outcomes,
            skipped_samples_info=skipped_info,
            metrics_summary=metrics_summary,
            semantic_results=sem_results,
            semantic_summary=sem_summary,
            judge_usage=judge_usage,
            created_at_utc=effective_ts,
        )
    finally:
        await bundle.aclose()

    json_path: Path | None = None
    md_path: Path | None = None
    if write_reports:
        json_path, md_path = write_evaluation_reports(report, output_dir=config.output_dir)

    logger.info(
        "evaluation_run_completed",
        run_id=effective_run_id,
        mode=config.mode,
        dataset_version=config.dataset_version,
        selected_samples=report.run_summary.selected_samples,
        completed_samples=report.run_summary.completed_samples,
        failed_samples=report.run_summary.failed_samples,
        skipped_samples=report.run_summary.skipped_samples,
        reranker_provider=config.reranker_provider,
    )
    return report, json_path, md_path


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m documind.evaluation.runner",
        description="Run DocuMind Mode A (offline) or Mode B (semantic) RAG evaluation.",
    )
    parser.add_argument(
        "--mode",
        choices=list(get_args(EvaluationMode)),
        default="offline",
    )
    parser.add_argument("--dataset", type=Path, default=Path("evals/datasets/golden_v1.jsonl"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("evals/corpus"))
    parser.add_argument("--output-dir", type=Path, default=Path("evals/reports"))
    parser.add_argument("--run-name", type=str, default="offline-eval")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--context-k", type=int, default=8)
    parser.add_argument(
        "--reranker",
        choices=list(get_args(OfflineRerankerProvider)),
        default="fake",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--category",
        action="append",
        dest="categories",
        default=[],
        choices=list(get_args(EvaluationCategory)),
        help="Optional category filter (repeatable).",
    )
    parser.add_argument("--judge-model", type=str, default=DEFAULT_JUDGE_MODEL)
    parser.add_argument("--answer-model-ref", type=str, default=DEFAULT_ANSWER_MODEL)
    parser.add_argument("--allow-same-judge-model", action="store_true")
    parser.add_argument("--rpm", type=int, default=15)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--judge-timeout", type=float, default=30.0)
    parser.add_argument("--judge-max-retries", type=int, default=3)
    parser.add_argument("--embedding-model", type=str, default=DEFAULT_JUDGE_EMBEDDING_MODEL)
    parser.add_argument("--no-local-embeddings", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument(
        "--allow-live-groq",
        action="store_true",
        help="Explicit opt-in required before making live Groq API requests in semantic mode.",
    )
    parser.add_argument(
        "--fail-on-sample-error",
        action="store_true",
        help="Exit non-zero if any individual sample raises an execution or judge error.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Mode A offline and Mode B semantic evaluation."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    try:
        config = EvalConfig(
            mode=args.mode,
            dataset_path=args.dataset,
            corpus_dir=args.corpus_dir,
            output_dir=args.output_dir,
            run_name=args.run_name,
            retrieval_top_k=args.top_k,
            context_top_k=args.context_k,
            reranker_provider=args.reranker,
            limit=args.limit,
            categories=tuple(args.categories),
            judge_provider="groq" if args.mode == "semantic" else "none",
            judge_model=args.judge_model,
            answer_model_ref=args.answer_model_ref,
            allow_same_judge_model=args.allow_same_judge_model,
            judge_rpm=args.rpm,
            judge_concurrency=args.concurrency,
            judge_timeout_seconds=args.judge_timeout,
            judge_max_retries=args.judge_max_retries,
            judge_use_local_embeddings=not args.no_local_embeddings,
            judge_embedding_model=args.embedding_model,
            checkpoint_path=args.checkpoint,
            resume_checkpoint_path=args.resume,
        )
        if config.mode == "semantic":
            report, json_path, md_path = asyncio.run(
                run_semantic_evaluation(config, allow_live_groq=args.allow_live_groq)
            )
        else:
            report, json_path, md_path = asyncio.run(run_offline_evaluation(config))
    except Exception as exc:
        print(f"Evaluation failed ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 2

    m = report.metrics
    print(
        f"Run {report.run_id} completed: "
        f"{report.run_summary.completed_samples}/{report.run_summary.selected_samples} samples, "
        f"failed={report.run_summary.failed_samples}, skipped={report.run_summary.skipped_samples}"
    )
    print(
        f"Recall@{m.k}={m.recall_at_k.mean} MRR={m.mrr.mean} NDCG@{m.k}={m.ndcg_at_k.mean} "
        f"CitationValidity={m.citation_validity_rate.mean} NoAnswer={m.no_answer_accuracy.mean}"
    )
    if report.semantic_metrics is not None:
        sm = report.semantic_metrics
        print(
            f"Semantic ({sm.judge_model}): Faithfulness={sm.faithfulness.mean} "
            f"AnswerRel={sm.answer_relevancy.mean} CtxPrec={sm.context_precision.mean} "
            f"CtxRec={sm.context_recall.mean} JudgeFailed={sm.failed_sample_count}"
        )
    if json_path is not None and md_path is not None:
        print(f"Reports: {json_path} | {md_path}")

    if args.fail_on_sample_error and (
        report.run_summary.failed_samples > 0
        or (report.semantic_metrics is not None and report.semantic_metrics.failed_sample_count > 0)
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
