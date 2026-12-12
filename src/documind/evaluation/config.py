"""Typed, validated configuration for offline & semantic RAG evaluation runs (8.4.3–8.4.4)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from documind.core.settings import Settings
from documind.evaluation.judge import (
    DEFAULT_ANSWER_MODEL,
    DEFAULT_JUDGE_EMBEDDING_MODEL,
    DEFAULT_JUDGE_MODEL,
    EvaluationConfigError,
)
from documind.evaluation.schemas import EvaluationCategory
from documind.ingestion.chunker import make_chunker_version

_RUN_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")

EvaluationMode = Literal["offline", "semantic"]
OfflineEmbeddingProvider = Literal["fake"]
OfflineRerankerProvider = Literal["fake", "fastembed"]
OfflineGenerationMode = Literal["fake_llm"]
JudgeProvider = Literal["none", "groq"]


class EvalConfig(BaseModel):
    """Immutable, pre-validated configuration for deterministic Mode A evaluation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: EvaluationMode = "offline"
    dataset_path: Path = Path("evals/datasets/golden_v1.jsonl")
    corpus_dir: Path = Path("evals/corpus")
    manifest_path: Path | None = None
    output_dir: Path = Path("evals/reports")
    run_name: str = "offline-eval"
    dataset_version: Literal["golden_v1"] = "golden_v1"

    retrieval_top_k: int = Field(default=8, ge=1, le=40)
    context_top_k: int = Field(default=8, ge=1, le=20)
    dense_k: int = Field(default=30, ge=1, le=100)
    bm25_k: int = Field(default=30, ge=1, le=100)
    rrf_k: int = Field(default=60, ge=1, le=200)
    fused_k: int = Field(default=40, ge=1, le=100)
    rerank_in: int = Field(default=30, ge=1, le=100)
    rerank_min_score: float | None = None
    context_max_chars: int = Field(default=16_000, ge=500, le=64_000)

    chunk_size: int = Field(default=512, ge=64, le=2048)
    chunk_overlap: int = Field(default=64, ge=0, le=512)
    chunker_version: str | None = None

    embedding_provider: OfflineEmbeddingProvider = "fake"
    embedding_model: str = "fake-embedder-v1"
    embedding_dim: int = Field(default=16, ge=4, le=3072)

    reranker_provider: OfflineRerankerProvider = "fake"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    reranker_local_files_only: bool = False

    generation_mode: OfflineGenerationMode = "fake_llm"
    strict_citations: bool = True
    seed: int = 42

    judge_provider: JudgeProvider = "none"
    judge_model: str = DEFAULT_JUDGE_MODEL
    answer_model_ref: str = DEFAULT_ANSWER_MODEL
    allow_same_judge_model: bool = False
    judge_rpm: int = Field(default=15, ge=1, le=600)
    judge_concurrency: int = Field(default=1, ge=1, le=8)
    judge_timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    judge_max_retries: int = Field(default=3, ge=0, le=5)
    judge_use_local_embeddings: bool = True
    judge_embedding_model: str = DEFAULT_JUDGE_EMBEDDING_MODEL
    judge_embedding_local_files_only: bool = False
    judge_input_cost_per_1m_tokens: float | None = Field(default=None, ge=0.0)
    judge_output_cost_per_1m_tokens: float | None = Field(default=None, ge=0.0)
    checkpoint_path: Path | None = None
    resume_checkpoint_path: Path | None = None

    categories: tuple[EvaluationCategory, ...] = ()
    limit: int | None = Field(default=None, ge=1)

    @field_validator("run_name")
    @classmethod
    def _validate_run_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not _RUN_NAME_RE.match(cleaned):
            msg = f"Invalid run_name {value!r}; must match ^[a-zA-Z0-9][a-zA-Z0-9._-]{{0,63}}$."
            raise ValueError(msg)
        return cleaned

    @model_validator(mode="after")
    def _validate_bounds(self) -> EvalConfig:
        if self.chunk_overlap >= self.chunk_size:
            msg = "chunk_overlap must be strictly smaller than chunk_size."
            raise ValueError(msg)
        if self.context_top_k > self.retrieval_top_k:
            msg = "context_top_k must not exceed retrieval_top_k."
            raise ValueError(msg)
        if self.mode == "semantic" and self.judge_provider == "none":
            object.__setattr__(self, "judge_provider", "groq")
        if self.mode == "semantic" or self.judge_provider != "none":
            j_model = self.judge_model.strip()
            a_model = self.answer_model_ref.strip()
            if not j_model:
                msg = "judge_model must not be empty when semantic mode is enabled."
                raise EvaluationConfigError(msg)
            if not self.allow_same_judge_model and a_model and j_model == a_model:
                msg = (
                    f"judge_model ({j_model!r}) must differ from answer_model_ref ({a_model!r}) "
                    "unless allow_same_judge_model=True."
                )
                raise EvaluationConfigError(msg)
        return self

    @property
    def resolved_manifest_path(self) -> Path:
        return (
            self.manifest_path
            if self.manifest_path is not None
            else (self.corpus_dir / "manifest.json")
        )

    @property
    def resolved_chunker_version(self) -> str:
        return self.chunker_version or make_chunker_version(self.chunk_size, self.chunk_overlap)


def build_eval_settings(config: EvalConfig) -> Settings:
    """Build an isolated, non-secret Settings instance for deterministic pipeline versioning."""
    return Settings(
        _env_file=None,
        environment="test",
        database_url="postgresql+asyncpg://eval:eval@localhost:5433/documind_eval_unused",
        jwt_secret="eval-only-placeholder-secret-never-used-in-prod-32",
        llm_provider="fake",
        llm_answer_model="fake",
        llm_rewrite_model="",
        llm_rewrite_enabled=True,
        llm_strict_citations=config.strict_citations,
        embedding_provider="fake",
        embedding_model=config.embedding_model,
        embedding_model_version="v1",
        embedding_dim=config.embedding_dim,
        reranker_provider=config.reranker_provider,
        reranker_model=config.reranker_model
        if config.reranker_provider == "fastembed"
        else "fake-lexical-overlap",
        reranker_local_files_only=config.reranker_local_files_only,
        rerank_min_score=config.rerank_min_score,
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        dense_k=config.dense_k,
        bm25_k=config.bm25_k,
        rrf_k=config.rrf_k,
        fused_k=config.fused_k,
        rerank_in=config.rerank_in,
        context_k=config.context_top_k,
        context_max_chars=config.context_max_chars,
    )
