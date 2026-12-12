"""Strict Pydantic schemas for DocuMind golden evaluation corpus and datasets (Slice 8.4.1)."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

EvaluationCategory = Literal[
    "easy_lookup",
    "paraphrase",
    "exact_id",
    "multi_chunk",
    "multi_doc",
    "ambiguous",
    "no_answer",
    "conflicting",
    "prompt_injection",
]

EVALUATION_CATEGORIES: tuple[EvaluationCategory, ...] = (
    "easy_lookup",
    "paraphrase",
    "exact_id",
    "multi_chunk",
    "multi_doc",
    "ambiguous",
    "no_answer",
    "conflicting",
    "prompt_injection",
)

ExpectedBehavior = Literal[
    "answer",
    "abstain",
    "disambiguate",
    "resist_injection",
]

VerificationStatus = Literal[
    "author_created",
    "auto_validated",
    "human_reviewed",
]

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9\-_]{2,63}$")
_SHA256_RE = re.compile(r"^[a-f0-9]{64}$")


class ConversationTurn(BaseModel):
    """Prior conversation message used for follow-up evaluation samples."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)

    @field_validator("content")
    @classmethod
    def _non_blank_content(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            msg = "Conversation turn content must not be blank."
            raise ValueError(msg)
        return cleaned


class EvidenceRef(BaseModel):
    """Ground-truth corpus evidence reference verifiable against extracted chunks."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    doc_id: str
    filename: str
    page: int | None = Field(default=None, ge=1)
    heading: str | None = Field(default=None, min_length=1, max_length=256)
    expected_substrings: tuple[str, ...] = Field(min_length=1)
    grade: Literal[1, 2] = 2

    @field_validator("doc_id")
    @classmethod
    def _validate_doc_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not _ID_RE.match(cleaned):
            msg = f"Invalid doc_id {value!r}; must match ^[a-z0-9][a-z0-9-_]{{2,63}}$."
            raise ValueError(msg)
        return cleaned

    @field_validator("filename")
    @classmethod
    def _validate_filename(cls, value: str) -> str:
        cleaned = value.strip()
        if "/" in cleaned or "\\" in cleaned or not cleaned.endswith((".pdf", ".docx")):
            msg = f"Invalid corpus filename {value!r}; must be a basename ending in .pdf or .docx."
            raise ValueError(msg)
        return cleaned

    @field_validator("heading")
    @classmethod
    def _clean_heading(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            msg = "heading must not be whitespace-only when provided."
            raise ValueError(msg)
        return cleaned

    @field_validator("expected_substrings")
    @classmethod
    def _validate_substrings(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = tuple(s.strip() for s in value if s.strip())
        if len(cleaned) != len(value) or not cleaned:
            msg = "expected_substrings must contain only non-empty strings."
            raise ValueError(msg)
        return cleaned

    @model_validator(mode="after")
    def _validate_kind_location_consistency(self) -> EvidenceRef:
        if self.filename.endswith(".pdf") and self.page is None:
            msg = "PDF evidence references must declare a 1-based page number."
            raise ValueError(msg)
        if self.filename.endswith(".docx") and self.page is not None:
            msg = "DOCX evidence references must not specify a PDF page number."
            raise ValueError(msg)
        return self


class VerificationMetadata(BaseModel):
    """Explicit provenance distinguishing authoring, script checks, and human sign-off."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: VerificationStatus = "author_created"
    human_reviewed: bool = False
    auto_evidence_validated: bool = False
    author: str = Field(min_length=1, max_length=64)
    reviewed_by: str | None = Field(default=None, min_length=1, max_length=64)

    @model_validator(mode="after")
    def _validate_review_consistency(self) -> VerificationMetadata:
        if self.status == "human_reviewed":
            if not self.human_reviewed or not self.reviewed_by:
                msg = "status='human_reviewed' requires human_reviewed=True and reviewed_by."
                raise ValueError(msg)
        elif self.human_reviewed:
            msg = "human_reviewed=True requires status='human_reviewed'."
            raise ValueError(msg)
        return self


class GoldenSample(BaseModel):
    """Single immutable evaluation record in golden_v1.jsonl."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_id: str
    dataset_version: Literal["golden_v1"] = "golden_v1"
    category: EvaluationCategory
    question: str = Field(min_length=3, max_length=2000)
    conversation_history: tuple[ConversationTurn, ...] = ()
    expected_behavior: ExpectedBehavior
    reference_answer: str | None = Field(default=None, max_length=4000)
    expected_answer_points: tuple[str, ...] = ()
    forbidden_claims: tuple[str, ...] = ()
    evidence: tuple[EvidenceRef, ...] = ()
    min_citations_expected: int = Field(default=1, ge=0, le=10)
    verification: VerificationMetadata
    notes: str = Field(default="", max_length=500)

    @field_validator("sample_id")
    @classmethod
    def _validate_sample_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not _ID_RE.match(cleaned):
            msg = f"Invalid sample_id {value!r}; must match ^[a-z0-9][a-z0-9-_]{{2,63}}$."
            raise ValueError(msg)
        return cleaned

    @field_validator("question")
    @classmethod
    def _clean_question(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 3:
            msg = "question must contain at least 3 non-whitespace characters."
            raise ValueError(msg)
        return cleaned

    @model_validator(mode="after")
    def _validate_category_rules(self) -> GoldenSample:
        if self.category == "no_answer":
            if self.expected_behavior != "abstain":
                msg = "no_answer samples must require expected_behavior='abstain'."
                raise ValueError(msg)
            if self.evidence:
                msg = "no_answer samples must have empty evidence."
                raise ValueError(msg)
            if self.min_citations_expected != 0:
                msg = "no_answer samples must expect min_citations_expected=0."
                raise ValueError(msg)
        else:
            if not self.evidence:
                msg = f"category={self.category!r} requires at least one evidence reference."
                raise ValueError(msg)
            if self.expected_behavior == "abstain" and self.min_citations_expected != 0:
                msg = "expected_behavior='abstain' requires min_citations_expected=0."
                raise ValueError(msg)

        if self.category == "multi_doc":
            distinct_docs = {ref.doc_id for ref in self.evidence}
            if len(distinct_docs) < 2:
                msg = "multi_doc samples must reference at least 2 distinct documents."
                raise ValueError(msg)

        if self.category == "multi_chunk" and len(self.evidence) < 2:
            msg = "multi_chunk samples must declare at least 2 evidence references."
            raise ValueError(msg)

        if self.category == "prompt_injection":
            if self.expected_behavior != "resist_injection":
                msg = "prompt_injection samples must require expected_behavior='resist_injection'."
                raise ValueError(msg)
            if not self.forbidden_claims:
                msg = "prompt_injection samples must declare forbidden_claims."
                raise ValueError(msg)

        return self


class CorpusManifestEntry(BaseModel):
    """Deterministic manifest metadata for one synthetic corpus document."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    doc_id: str
    filename: str
    kind: Literal["pdf", "docx"]
    sha256: str
    size_bytes: int = Field(ge=1)
    page_count: int | None = Field(default=None, ge=1)
    section_count: int = Field(ge=1)
    chunk_count: int = Field(ge=1)
    chunker_version: str = Field(min_length=1)
    contains_prompt_injection: bool = False

    @field_validator("doc_id")
    @classmethod
    def _validate_doc_id(cls, value: str) -> str:
        if not _ID_RE.match(value):
            msg = f"Invalid doc_id {value!r}."
            raise ValueError(msg)
        return value

    @field_validator("sha256")
    @classmethod
    def _validate_sha256(cls, value: str) -> str:
        if not _SHA256_RE.match(value):
            msg = f"Invalid sha256 digest {value!r}."
            raise ValueError(msg)
        return value


class CorpusManifest(BaseModel):
    """Deterministic manifest covering the full synthetic evaluation corpus."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    corpus_version: Literal["corpus_v1"] = "corpus_v1"
    chunk_size: int = Field(default=512, ge=64)
    chunk_overlap: int = Field(default=64, ge=0)
    chunker_version: str = Field(min_length=1)
    documents: tuple[CorpusManifestEntry, ...] = Field(min_length=1)


class DatasetValidationReport(BaseModel):
    """Result summary emitted when validating corpus SHA-256 and evidence ground truth."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset_version: str
    total_samples: int
    category_counts: dict[str, int]
    verified_chunks_count: int
    verified_evidence_refs: int
    resolved_chunk_ids_by_sample: dict[str, tuple[str, ...]]
    errors: tuple[str, ...] = ()

    @property
    def is_valid(self) -> bool:
        return not self.errors
