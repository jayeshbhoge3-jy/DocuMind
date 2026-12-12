"""Unit tests for citation extraction, integrity validation, and strict fallback."""

from __future__ import annotations

from uuid import uuid4

from documind.domain.models import ContextPassageDTO
from documind.rag import citations as citations_mod
from documind.rag.citations import validate_citations
from documind.rag.prompts import NO_EVIDENCE_TEXT


def _passage(idx: int, filename: str = "doc.pdf") -> ContextPassageDTO:
    return ContextPassageDTO(
        citation_index=idx,
        chunk_id=uuid4(),
        document_id=uuid4(),
        workspace_id=uuid4(),
        filename=filename,
        source_url=None,
        page=idx,
        heading=f"Section {idx}",
        content=f"Evidence text for passage {idx}.",
        token_count=8,
        score=0.9,
    )


def test_valid_single_and_multi_citations_preserved_deterministically() -> None:
    p1 = _passage(1, "alpha.pdf")
    p2 = _passage(2, "beta.pdf")
    res = validate_citations("Policy says X [2] and Y [1].", [p1, p2], strict_citations=True)

    assert res.insufficient_evidence is False
    assert res.warnings == []
    assert res.answer == "Policy says X [2] and Y [1]."
    assert [c.citation_index for c in res.citations] == [2, 1]
    assert res.citations[0].chunk_id == p2.chunk_id
    assert res.citations[1].filename == "alpha.pdf"


def test_fabricated_out_of_range_citations_removed() -> None:
    p1 = _passage(1)
    # Mixed valid + fabricated [99] and [0] and [-1] -> fabricated stripped, valid [1] kept
    mixed = validate_citations(
        "Retention is 30 days [1] [99] and backed up daily [0] [-1].",
        [p1],
        strict_citations=True,
    )
    assert mixed.insufficient_evidence is False
    assert mixed.answer == "Retention is 30 days [1] and backed up daily."
    assert [c.citation_index for c in mixed.citations] == [1]
    assert mixed.warnings == ["fabricated_citations_removed"]

    # Only fabricated citation under strict mode -> falls back cleanly
    only_fake = validate_citations("Retention is 90 days [99].", [p1], strict_citations=True)
    assert only_fake.insufficient_evidence is True
    assert only_fake.answer == NO_EVIDENCE_TEXT
    assert only_fake.citations == []
    assert only_fake.warnings == ["fabricated_citations_removed", "answer_lacks_valid_citations"]


def test_missing_citations_strict_vs_non_strict_behavior() -> None:
    p1 = _passage(1)

    strict_res = validate_citations(
        "The retention period is 30 days.",
        [p1],
        strict_citations=True,
    )
    assert strict_res.insufficient_evidence is True
    assert strict_res.answer == NO_EVIDENCE_TEXT
    assert strict_res.citations == []
    assert strict_res.warnings == ["answer_lacks_valid_citations"]

    relaxed_res = validate_citations(
        "The retention period is 30 days.",
        [p1],
        strict_citations=False,
    )
    assert relaxed_res.insufficient_evidence is False
    assert relaxed_res.answer == "The retention period is 30 days."
    assert relaxed_res.citations == []
    assert relaxed_res.warnings == ["answer_lacks_valid_citations"]


def test_duplicate_and_malformed_citations_cleaned_deterministically() -> None:
    p1 = _passage(1)
    p2 = _passage(2)

    res = validate_citations(
        "TLS 1.3 is required [1][1] [abc] [1, 2] [cite: 1] [] [?] and rotated [2] [2] [99].",
        [p1, p2],
        strict_citations=True,
    )
    assert res.insufficient_evidence is False
    assert res.answer == "TLS 1.3 is required [1] and rotated [2]."
    assert [c.citation_index for c in res.citations] == [1, 2]
    assert res.warnings == ["fabricated_citations_removed", "malformed_citations_removed"]

    # Deterministic repeat check
    res2 = validate_citations(
        "TLS 1.3 is required [1][1] [abc] [1, 2] [cite: 1] [] [?] and rotated [2] [2] [99].",
        [p1, p2],
        strict_citations=True,
    )
    assert res == res2


def test_valid_refusals_preserved_without_missing_citation_warning() -> None:
    p1 = _passage(1)

    for refusal in (
        NO_EVIDENCE_TEXT,
        "I could not find this in your documents.",
        "This topic is not mentioned in the provided documents.",
    ):
        res = validate_citations(refusal, [p1], strict_citations=True)
        assert res.insufficient_evidence is True
        assert res.answer == NO_EVIDENCE_TEXT
        assert res.citations == []
        assert "answer_lacks_valid_citations" not in res.warnings


def test_empty_passages_reject_uncited_or_fabricated_answers() -> None:
    res = validate_citations("Answer without passages [1].", [], strict_citations=True)
    assert res.insufficient_evidence is True
    assert res.answer == NO_EVIDENCE_TEXT
    assert res.citations == []
    assert res.warnings == ["fabricated_citations_removed", "answer_lacks_valid_citations"]


def test_module_docstring_clarifies_integrity_vs_faithfulness() -> None:
    doc = (citations_mod.__doc__ or "").lower()
    assert "does not" in doc and "faithfulness" in doc
