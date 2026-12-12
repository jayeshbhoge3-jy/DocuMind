"""Citation extraction, referential integrity checks, and strict fallback (Phase 6 §5.2).

Note:
    Referential integrity verifies that bracketed ``[n]`` indices correspond to
    authorized ``ContextPassageDTO`` entries returned by retrieval. It does NOT
    establish semantic faithfulness of a claim to the cited passage.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from documind.domain.models import CitationDTO, ContextPassageDTO
from documind.rag.prompts import NO_EVIDENCE_TEXT

_NUMERIC_REF_RE = re.compile(r"\[(-?\d+)\]")
_MALFORMED_REF_RE = re.compile(
    r"\[\s*(?:|\?+|-?\d+\s*[^\]\d\s][^\]]*|"
    r"(?:cite|citation|ref|source|doc|passage|invalid|unknown|missing|none|tbd|abc)\b[^\]]*)\]",
    re.IGNORECASE,
)
_REFUSAL_PHRASES = (
    "i couldn't find this in your documents",
    "i could not find this in your documents",
    "couldn't find this in your documents",
    "could not find this in your documents",
    "cannot find this in your documents",
    "not mentioned in the provided documents",
    "not found in the provided documents",
    "the provided documents do not contain",
    "insufficient evidence in the provided",
)


@dataclass(frozen=True)
class CitationValidationResult:
    """Validated generation response paired with verified citations and warnings."""

    answer: str
    citations: list[CitationDTO]
    insufficient_evidence: bool
    warnings: list[str]


def _normalize_spacing(text: str) -> str:
    collapsed_lines: list[str] = []
    for line in text.splitlines():
        line = re.sub(r" {2,}", " ", line).strip()
        line = re.sub(r"\s+([.,;:!?])", r"\1", line)
        collapsed_lines.append(line)
    return "\n".join(collapsed_lines).strip()


def _is_refusal(text: str) -> bool:
    normalized = re.sub(r"\s+", " ", text.strip().lower()).rstrip(".")
    if not normalized:
        return False
    return any(phrase in normalized for phrase in _REFUSAL_PHRASES)


def _to_citation_dto(passage: ContextPassageDTO) -> CitationDTO:
    return CitationDTO(
        citation_index=passage.citation_index,
        chunk_id=passage.chunk_id,
        document_id=passage.document_id,
        filename=passage.filename,
        source_url=passage.source_url,
        page=passage.page,
        heading=passage.heading,
    )


def validate_citations(
    raw_answer: str,
    passages: Sequence[ContextPassageDTO],
    *,
    strict_citations: bool = True,
) -> CitationValidationResult:
    """Validate bracketed ``[n]`` references against retrieved passages.

    - Preserves valid ``[n]`` markers and deduplicates ``CitationDTO`` entries
      deterministically in first-appearance order.
    - Strips out-of-range/fabricated integer refs (e.g. ``[0]``, ``[-1]``, ``[99]``)
      and malformed citation markers, emitting deterministic warnings.
    - Preserves valid refusal responses without flagging ``answer_lacks_valid_citations``.
    - Under ``strict_citations=True``, replaces uncited non-refusal answers with
      ``NO_EVIDENCE_TEXT`` and sets ``insufficient_evidence=True``.
    """
    passage_by_index: dict[int, ContextPassageDTO] = {
        p.citation_index: p for p in passages if p.citation_index >= 1
    }

    fabricated_removed = False
    malformed_removed = False
    seen_indices: set[int] = set()
    citations: list[CitationDTO] = []

    def _replace_numeric(match: re.Match[str]) -> str:
        nonlocal fabricated_removed
        idx = int(match.group(1))
        passage = passage_by_index.get(idx)
        if passage is None:
            fabricated_removed = True
            return ""
        if idx not in seen_indices:
            seen_indices.add(idx)
            citations.append(_to_citation_dto(passage))
        return f"[{idx}]"

    # Remove malformed non-single-integer citation brackets first, then validate integers.
    def _replace_malformed(_match: re.Match[str]) -> str:
        nonlocal malformed_removed
        malformed_removed = True
        return ""

    text = _MALFORMED_REF_RE.sub(_replace_malformed, raw_answer)
    text = _NUMERIC_REF_RE.sub(_replace_numeric, text)
    # Collapse immediate duplicate valid citations such as "[1][1]" or "[1] [1]".
    text = re.sub(r"(\[\d+\])(?:\s*\1)+", r"\1", text)
    cleaned_answer = _normalize_spacing(text)

    warnings: list[str] = []
    if fabricated_removed:
        warnings.append("fabricated_citations_removed")
    if malformed_removed:
        warnings.append("malformed_citations_removed")

    if not cleaned_answer:
        if strict_citations:
            warnings.append("answer_lacks_valid_citations")
        return CitationValidationResult(
            answer=NO_EVIDENCE_TEXT,
            citations=[],
            insufficient_evidence=True,
            warnings=warnings,
        )

    if not citations:
        if _is_refusal(cleaned_answer):
            return CitationValidationResult(
                answer=NO_EVIDENCE_TEXT,
                citations=[],
                insufficient_evidence=True,
                warnings=warnings,
            )

        warnings.append("answer_lacks_valid_citations")
        if strict_citations:
            return CitationValidationResult(
                answer=NO_EVIDENCE_TEXT,
                citations=[],
                insufficient_evidence=True,
                warnings=warnings,
            )
        return CitationValidationResult(
            answer=cleaned_answer,
            citations=[],
            insufficient_evidence=False,
            warnings=warnings,
        )

    return CitationValidationResult(
        answer=cleaned_answer,
        citations=citations,
        insufficient_evidence=False,
        warnings=warnings,
    )
