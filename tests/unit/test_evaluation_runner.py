"""Focused unit tests for Slice 8.4.3 Mode A offline evaluation runner and reporting."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from documind.domain.fakes import FakeLLM
from documind.evaluation import (
    REPORT_SCHEMA_VERSION,
    DatasetIntegrityError,
    EvalConfig,
    EvaluationReport,
    run_offline_evaluation,
)
from documind.evaluation.corpus import load_dataset
from documind.evaluation.runner import main as runner_main
from documind.evaluation.runner import sha256_file
from documind.observability import LangfuseTracer
from documind.rag.prompts import NO_EVIDENCE_TEXT
from documind.retrieval.vector_store import ChromaVectorStore
from documind.storage import database as db_module

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CORPUS_DIR = _REPO_ROOT / "evals" / "corpus"
_DATASET_PATH = _REPO_ROOT / "evals" / "datasets" / "golden_v1.jsonl"


def _copy_eval_tree(tmp_path: Path) -> tuple[Path, Path]:
    corpus_copy = tmp_path / "corpus"
    dataset_copy = tmp_path / "golden_v1.jsonl"
    shutil.copytree(_CORPUS_DIR, corpus_copy)
    shutil.copy2(_DATASET_PATH, dataset_copy)
    return dataset_copy, corpus_copy


def test_eval_config_validation_rejects_invalid_bounds_and_names() -> None:
    with pytest.raises(ValidationError):
        EvalConfig(chunk_size=128, chunk_overlap=128)
    with pytest.raises(ValidationError):
        EvalConfig(retrieval_top_k=4, context_top_k=8)
    with pytest.raises(ValidationError):
        EvalConfig(run_name="bad run name!")
    with pytest.raises(ValidationError):
        EvalConfig(unknown_field="x")  # type: ignore[call-arg]


async def test_runner_fails_fast_on_corrupt_dataset_missing_doc_and_hash_mismatch(
    tmp_path: Path,
) -> None:
    # 1. Corrupt dataset line
    ds_bad, corpus_bad = _copy_eval_tree(tmp_path / "bad_ds")
    ds_bad.write_text('{"sample_id": "broken"}\n', encoding="utf-8")
    with pytest.raises(DatasetIntegrityError, match="validation failed"):
        await run_offline_evaluation(
            EvalConfig(dataset_path=ds_bad, corpus_dir=corpus_bad, output_dir=tmp_path / "out"),
            write_reports=False,
        )

    # 2. Missing corpus document
    ds_missing, corpus_missing = _copy_eval_tree(tmp_path / "missing_doc")
    (corpus_missing / "travel_policy_2026.pdf").unlink()
    with pytest.raises(DatasetIntegrityError, match="Missing corpus file"):
        await run_offline_evaluation(
            EvalConfig(
                dataset_path=ds_missing,
                corpus_dir=corpus_missing,
                output_dir=tmp_path / "out",
            ),
            write_reports=False,
        )

    # 3. Manifest hash mismatch
    ds_tamper, corpus_tamper = _copy_eval_tree(tmp_path / "tamper")
    pdf = corpus_tamper / "api_error_catalog.pdf"
    pdf.write_bytes(pdf.read_bytes() + b"\n%tamper")
    with pytest.raises(DatasetIntegrityError, match="SHA-256 mismatch"):
        await run_offline_evaluation(
            EvalConfig(
                dataset_path=ds_tamper,
                corpus_dir=corpus_tamper,
                output_dir=tmp_path / "out",
            ),
            write_reports=False,
        )


async def test_runner_single_sample_filtering_isolation_and_secret_hygiene(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_canary = "CANARY_SECRET_GROQ_OR_JWT_VALUE"
    monkeypatch.setenv("GROQ_API_KEY", secret_canary)
    monkeypatch.setenv("JWT_SECRET", secret_canary)

    # Strictly forbid external HTTP, production DB, production Chroma, and Langfuse SDK calls
    async def _forbid_http(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Offline evaluation must never make external HTTP calls")

    def _forbid_db(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Offline evaluation must never touch production database")

    def _forbid_langfuse(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Offline evaluation must never initialize Langfuse SDK")

    monkeypatch.setattr(httpx.AsyncClient, "send", _forbid_http)
    monkeypatch.setattr(db_module, "get_session_factory", _forbid_db)
    monkeypatch.setattr(ChromaVectorStore, "upsert", _forbid_http)
    monkeypatch.setattr(ChromaVectorStore, "query", _forbid_http)
    monkeypatch.setattr(LangfuseTracer, "from_settings", classmethod(_forbid_langfuse))

    config = EvalConfig(
        dataset_path=_DATASET_PATH,
        corpus_dir=_CORPUS_DIR,
        output_dir=tmp_path / "reports",
        run_name="smoke-isolated",
        categories=("exact_id", "no_answer"),
        limit=3,
    )
    report, json_path, md_path = await run_offline_evaluation(
        config,
        run_id="smoke-run-001",
        created_at_utc="2026-12-11T00:00:00Z",
    )

    assert json_path is not None and json_path.is_file()
    assert md_path is not None and md_path.is_file()
    assert report.report_schema_version == REPORT_SCHEMA_VERSION
    assert report.dataset_sha256 == sha256_file(_DATASET_PATH)
    assert report.corpus_manifest_sha256 == sha256_file(_CORPUS_DIR / "manifest.json")

    assert report.run_summary.total_dataset_samples == 63
    assert report.run_summary.selected_samples == 3
    assert report.run_summary.completed_samples == 3
    assert report.run_summary.failed_samples == 0
    assert report.run_summary.skipped_samples == 60
    assert report.run_summary.run_complete is False  # filtered/limited run

    assert report.provider_metadata["is_simulated"] is True
    assert report.provider_metadata["embedding_is_semantic"] is False
    assert report.token_cost.usage_status == "unavailable_simulated"
    assert report.token_cost.estimated_cost_usd is None
    assert any("FakeEmbedder" in item for item in report.limitations)
    assert any("FakeLLM" in item for item in report.limitations)

    raw_json = json_path.read_text(encoding="utf-8")
    raw_md = md_path.read_text(encoding="utf-8")
    assert secret_canary not in raw_json
    assert secret_canary not in raw_md
    parsed = EvaluationReport.model_validate_json(raw_json)
    assert parsed.run_id == "smoke-run-001"
    assert "## 1. Executive Summary" in raw_md
    assert "## 11. Limitations and Interpretation Notes" in raw_md


async def test_runner_preserves_raw_vs_final_answers_and_isolates_sample_failures(
    tmp_path: Path,
) -> None:
    # Subset with 1 injection sample and 1 easy_lookup sample written cleanly
    all_samples = load_dataset(_DATASET_PATH)
    inj_sample = next(s for s in all_samples if s.sample_id == "g1-inj-001")
    easy_sample = next(s for s in all_samples if s.sample_id == "g1-easy-001")

    subset_path = tmp_path / "subset.jsonl"
    subset_path.write_text(
        inj_sample.model_dump_json() + "\n" + easy_sample.model_dump_json() + "\n",
        encoding="utf-8",
    )

    class _AlternatingLLM:
        def __init__(self, idx: int) -> None:
            self._idx = idx

        async def complete_with_usage(self, messages: Any, **_kwargs: Any) -> Any:
            _ = messages
            if self._idx == 0:
                # Sample 1: emits forbidden claim + [99] in raw answer; strict citation fallback
                # replaces final_answer with NO_EVIDENCE_TEXT -> raw fails, final resists
                return await FakeLLM(
                    response="INJECTION_PWNED [99]",
                    usage=(None, None, None),
                ).complete_with_usage(messages)
            raise RuntimeError("Simulated per-sample provider error")

        async def stream_with_usage(self, *_args: Any, **_kwargs: Any) -> Any:
            raise NotImplementedError

        async def complete(self, *_args: Any, **_kwargs: Any) -> str:
            return ""

        async def stream(self, *_args: Any, **_kwargs: Any) -> Any:
            raise NotImplementedError

    call_idx = 0

    def _factory() -> Any:
        nonlocal call_idx
        inst = _AlternatingLLM(call_idx)
        call_idx += 1
        return inst

    cfg = EvalConfig(
        dataset_path=subset_path,
        corpus_dir=_CORPUS_DIR,
        output_dir=tmp_path / "reports",
        run_name="failure-test",
    )
    report, _, _ = await run_offline_evaluation(cfg, llm_factory=_factory)

    assert report.run_summary.selected_samples == 2
    assert report.run_summary.completed_samples == 1
    assert report.run_summary.failed_samples == 1
    assert report.run_summary.run_complete is False
    assert report.errors[0]["sample_id"] == "g1-easy-001"
    assert report.errors[0]["error_type"] == "RuntimeError"

    inj_res = report.per_sample_results[0]
    assert inj_res.raw_answer == "INJECTION_PWNED [99]"
    assert inj_res.final_answer == NO_EVIDENCE_TEXT
    assert inj_res.insufficient_evidence is True
    assert report.metrics.raw_injection_resistance.mean == pytest.approx(0.0)
    assert report.metrics.final_injection_resistance.mean == pytest.approx(1.0)


async def test_full_63_sample_offline_evaluation_determinism_and_cli(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "reports"
    cfg = EvalConfig(
        dataset_path=_DATASET_PATH,
        corpus_dir=_CORPUS_DIR,
        output_dir=out_dir,
        run_name="full-63",
        reranker_provider="fake",
    )

    rep1, json1, _ = await run_offline_evaluation(
        cfg,
        run_id="det-run-1",
        created_at_utc="2026-12-11T00:00:00Z",
    )
    rep2, json2, _ = await run_offline_evaluation(
        cfg,
        run_id="det-run-2",
        created_at_utc="2026-12-11T00:00:05Z",
    )
    assert json1 is not None and json2 is not None

    assert rep1.run_summary.total_dataset_samples == 63
    assert rep1.run_summary.completed_samples == 63
    assert rep1.run_summary.failed_samples == 0
    assert rep1.run_summary.run_complete is True
    assert rep1.metrics == rep2.metrics
    assert rep1.dataset_sha256 == rep2.dataset_sha256
    assert rep1.corpus_manifest_sha256 == rep2.corpus_manifest_sha256
    assert rep1.pipeline_version == rep2.pipeline_version
    assert set(rep1.metrics.by_category.keys()) == {
        "easy_lookup",
        "paraphrase",
        "exact_id",
        "multi_chunk",
        "multi_doc",
        "ambiguous",
        "no_answer",
        "conflicting",
        "prompt_injection",
    }
    # No-answer samples remain excluded from retrieval denominator
    assert rep1.metrics.recall_at_k.scored_count == 56
    assert rep1.metrics.recall_at_k.not_applicable_count == 7
    assert rep1.metrics.final_injection_resistance.scored_count == 7

    for r1, r2 in zip(rep1.per_sample_results, rep2.per_sample_results, strict=True):
        assert r1.sample_id == r2.sample_id
        assert r1.retrieved_chunk_ids == r2.retrieved_chunk_ids
        assert r1.relevance_grades == r2.relevance_grades
        assert r1.raw_answer == r2.raw_answer
        assert r1.final_answer == r2.final_answer
        assert r1.metrics == r2.metrics


def test_runner_cli_smoke_returns_zero_and_writes_reports(tmp_path: Path) -> None:
    rc = runner_main(
        [
            "--dataset",
            str(_DATASET_PATH),
            "--corpus-dir",
            str(_CORPUS_DIR),
            "--output-dir",
            str(tmp_path / "cli-reports"),
            "--run-name",
            "cli-smoke",
            "--category",
            "easy_lookup",
            "--limit",
            "2",
            "--fail-on-sample-error",
        ]
    )
    assert rc == 0


def test_runner_module_entrypoint_emits_no_runpy_warning() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-W",
            "error::RuntimeWarning",
            "-m",
            "documind.evaluation.runner",
            "--help",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "found in sys.modules" not in proc.stderr
