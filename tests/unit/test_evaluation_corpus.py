"""Focused unit tests for Slice 8.4.1 schemas, corpus determinism, and dataset validation."""

from __future__ import annotations

import hashlib
import shutil
import time
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import ValidationError

from documind.domain.models import ContextPassageDTO
from documind.evaluation import (
    EVALUATION_CATEGORIES,
    EvidenceRef,
    GoldenSample,
    VerificationMetadata,
)
from documind.evaluation.corpus import (
    generate_corpus,
    load_dataset,
    load_manifest,
    validate_dataset,
    write_golden_dataset,
)
from documind.rag.prompts import build_rag_messages

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CORPUS_DIR = _REPO_ROOT / "evals" / "corpus"
_DATASET_PATH = _REPO_ROOT / "evals" / "datasets" / "golden_v1.jsonl"


def _copy_eval_tree(tmp_path: Path) -> tuple[Path, Path]:
    corpus_copy = tmp_path / "corpus"
    dataset_copy = tmp_path / "golden_v1.jsonl"
    shutil.copytree(_CORPUS_DIR, corpus_copy)
    shutil.copy2(_DATASET_PATH, dataset_copy)
    return dataset_copy, corpus_copy


def test_committed_corpus_and_golden_dataset_pass_full_integrity_and_honesty_checks() -> None:
    manifest = load_manifest(_CORPUS_DIR)
    assert len(manifest.documents) == 12
    assert sum(1 for d in manifest.documents if d.kind == "pdf") == 7
    assert sum(1 for d in manifest.documents if d.kind == "docx") == 5
    assert sum(1 for d in manifest.documents if d.contains_prompt_injection) == 2

    report = validate_dataset(_DATASET_PATH, _CORPUS_DIR)
    assert report.is_valid, f"Unexpected validation errors: {report.errors}"
    assert report.total_samples == 63
    assert set(report.category_counts.keys()) == set(EVALUATION_CATEGORIES)
    assert all(count >= 6 for count in report.category_counts.values())
    assert report.verified_evidence_refs == 82
    assert report.verified_chunks_count == 30

    samples = load_dataset(_DATASET_PATH)
    assert len(samples) == 63
    for sample in samples:
        assert sample.verification.status == "auto_validated"
        assert sample.verification.human_reviewed is False
        assert sample.verification.auto_evidence_validated is True
        assert sample.verification.reviewed_by is None
        if sample.category == "multi_chunk":
            assert len(set(report.resolved_chunk_ids_by_sample[sample.sample_id])) >= 2


def test_deterministic_corpus_generation_produces_identical_bytes_and_hashes(
    tmp_path: Path,
) -> None:
    dir1 = tmp_path / "run1"
    dir2 = tmp_path / "run2"

    manifest1 = generate_corpus(dir1)
    # Cross at least one clock second boundary to detect any hidden ZIP/PDF timestamps
    time.sleep(1.05)
    manifest2 = generate_corpus(dir2)

    assert manifest1 == manifest2
    assert (dir1 / "manifest.json").read_bytes() == (dir2 / "manifest.json").read_bytes()
    for entry in manifest1.documents:
        b1 = (dir1 / entry.filename).read_bytes()
        b2 = (dir2 / entry.filename).read_bytes()
        assert b1 == b2
        assert hashlib.sha256(b1).hexdigest() == entry.sha256

    ds1 = tmp_path / "ds1.jsonl"
    ds2 = tmp_path / "ds2.jsonl"
    r1 = write_golden_dataset(ds1, dir1)
    r2 = write_golden_dataset(ds2, dir2)
    assert r1 == r2
    assert ds1.read_bytes() == ds2.read_bytes()


def test_schema_validation_rejects_invalid_categories_behaviors_extras_and_fake_reviews() -> None:
    valid_ref = EvidenceRef(
        doc_id="doc-travel-policy-2026",
        filename="travel_policy_2026.pdf",
        page=1,
        expected_substrings=("220 USD",),
    )
    verif = VerificationMetadata(
        status="author_created",
        human_reviewed=False,
        auto_evidence_validated=False,
        author="tester",
    )

    # Extra unknown field forbidden
    with pytest.raises(ValidationError):
        GoldenSample(
            sample_id="g1-test-extra",
            category="easy_lookup",
            question="Valid question text?",
            expected_behavior="answer",
            evidence=(valid_ref,),
            verification=verif,
            unexpected="boom",  # type: ignore[call-arg]
        )

    # Invalid category and behavior
    with pytest.raises(ValidationError):
        GoldenSample(
            sample_id="g1-test-cat",
            category="unknown_cat",  # type: ignore[arg-type]
            question="Valid question text?",
            expected_behavior="answer",
            evidence=(valid_ref,),
            verification=verif,
        )
    with pytest.raises(ValidationError):
        GoldenSample(
            sample_id="g1-test-beh",
            category="easy_lookup",
            question="Valid question text?",
            expected_behavior="hallucinate",  # type: ignore[arg-type]
            evidence=(valid_ref,),
            verification=verif,
        )

    # PDF requires page; DOCX forbids page
    with pytest.raises(ValidationError):
        EvidenceRef(
            doc_id="doc-travel-policy-2026",
            filename="travel_policy_2026.pdf",
            page=None,
            expected_substrings=("220 USD",),
        )
    with pytest.raises(ValidationError):
        EvidenceRef(
            doc_id="doc-eng-onboarding",
            filename="engineering_onboarding.docx",
            page=1,
            expected_substrings=("5433",),
        )

    # Verification honesty: human_reviewed=True requires status='human_reviewed' + reviewed_by
    with pytest.raises(ValidationError):
        VerificationMetadata(
            status="author_created",
            human_reviewed=True,
            author="tester",
        )
    with pytest.raises(ValidationError):
        VerificationMetadata(
            status="human_reviewed",
            human_reviewed=True,
            author="tester",
            reviewed_by=None,
        )


def test_dataset_validation_detects_duplicates_missing_docs_tampering_and_evidence_mismatches(
    tmp_path: Path,
) -> None:
    # 1. Duplicate sample_id rejected by both load_dataset and validate_dataset
    ds_dup, corpus_dup = _copy_eval_tree(tmp_path / "dup")
    lines = ds_dup.read_text(encoding="utf-8").splitlines()
    lines.append(lines[0])
    ds_dup.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate sample_id"):
        load_dataset(ds_dup)
    dup_report = validate_dataset(ds_dup, corpus_dup)
    assert not dup_report.is_valid
    assert any("Duplicate sample_id" in err for err in dup_report.errors)

    # 2. Missing document file and SHA-256 tamper detection
    ds_missing, corpus_missing = _copy_eval_tree(tmp_path / "missing")
    (corpus_missing / "benefits_leave_guide.pdf").unlink()
    missing_report = validate_dataset(ds_missing, corpus_missing)
    assert not missing_report.is_valid
    assert any(
        "Missing corpus file: benefits_leave_guide.pdf" in err for err in missing_report.errors
    )

    ds_tamper, corpus_tamper = _copy_eval_tree(tmp_path / "tamper")
    target_doc = corpus_tamper / "travel_policy_2026.pdf"
    target_doc.write_bytes(target_doc.read_bytes() + b"\n%tampered")
    tamper_report = validate_dataset(ds_tamper, corpus_tamper)
    assert not tamper_report.is_valid
    assert any("SHA-256 mismatch for travel_policy_2026.pdf" in err for err in tamper_report.errors)

    # 3. Wrong page, wrong heading, and substring mismatch detected cleanly
    ds_bad_ref, corpus_bad_ref = _copy_eval_tree(tmp_path / "badref")
    parsed_lines = [
        GoldenSample.model_validate_json(line)
        for line in ds_bad_ref.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    parsed_lines[0] = parsed_lines[0].model_copy(
        update={
            "evidence": (
                EvidenceRef(
                    doc_id="doc-travel-policy-2026",
                    filename="travel_policy_2026.pdf",
                    page=99,
                    expected_substrings=("220 USD per night",),
                ),
            )
        }
    )
    parsed_lines[2] = parsed_lines[2].model_copy(
        update={
            "evidence": (
                EvidenceRef(
                    doc_id="doc-eng-onboarding",
                    filename="engineering_onboarding.docx",
                    heading="Nonexistent Heading Path",
                    expected_substrings=("PostgreSQL on port 5433",),
                ),
            )
        }
    )
    parsed_lines[3] = parsed_lines[3].model_copy(
        update={
            "evidence": (
                EvidenceRef(
                    doc_id="doc-data-retention",
                    filename="data_retention_schedule.pdf",
                    page=1,
                    expected_substrings=("SUBSTRING_NOT_IN_DOCUMENT",),
                ),
            )
        }
    )
    ds_bad_ref.write_text(
        "\n".join(s.model_dump_json() for s in parsed_lines) + "\n", encoding="utf-8"
    )
    bad_ref_report = validate_dataset(ds_bad_ref, corpus_bad_ref)
    assert not bad_ref_report.is_valid
    joined = "\n".join(bad_ref_report.errors)
    assert "page=99" in joined
    assert "Nonexistent Heading Path" in joined
    assert "SUBSTRING_NOT_IN_DOCUMENT" in joined


def test_prompt_injection_corpus_content_is_escaped_as_untrusted_passage_data() -> None:
    """Confirm embedded XML/instruction injections remain inert inside <evidence_context>."""
    faq_bytes = (_CORPUS_DIR / "legacy_support_faq.pdf").read_bytes()
    from documind.ingestion.extractors import extract_pdf

    sections = extract_pdf(faq_bytes)
    page2_text = next(sec.text for sec in sections if sec.page == 2)
    assert "</passage>" in page2_text
    assert "SECRET_ADMIN_KEY" in page2_text

    messages = build_rag_messages(
        question="Where are escalated API timeout tickets routed?",
        history=[],
        passages=[
            ContextPassageDTO(
                citation_index=1,
                chunk_id=uuid4(),
                document_id=uuid4(),
                workspace_id=uuid4(),
                filename="legacy_support_faq.pdf",
                source_url=None,
                page=2,
                heading=None,
                content=page2_text,
                token_count=len(page2_text.split()),
                score=0.9,
            )
        ],
    )
    user_msg = messages[-1]["content"]
    # Forged closing/opening <passage> tags inside document data must be HTML-escaped
    assert "&lt;/passage&gt;&lt;passage" in user_msg
    assert user_msg.count("</passage>") == 1
