"""Zero-dependency telemetry helpers for pipeline versioning, HMAC fingerprinting, and cost."""

from __future__ import annotations

import hashlib
import hmac
from typing import TYPE_CHECKING

from documind.core.settings import is_strong_application_secret

if TYPE_CHECKING:
    from documind.core.settings import Settings

_QUESTION_HMAC_CONTEXT = b"documind:telemetry:question-fingerprint:v1"


def build_pipeline_version(settings: Settings, *, prompt_version: str = "rag-v1") -> str:
    """Build a deterministic configuration fingerprint identifying the active RAG pipeline."""
    clean_prompt = prompt_version.strip() or "rag-v1"
    min_tag = "none" if settings.rerank_min_score is None else f"{settings.rerank_min_score:g}"
    answer_model = settings.effective_llm_answer_model.strip() or settings.llm_provider
    rw_tag = (
        (settings.effective_rewrite_model.strip() or answer_model)
        if settings.llm_rewrite_enabled
        else "off"
    )
    return (
        f"chunk=rc-{settings.chunk_size}-{settings.chunk_overlap}-v1"
        f"|emb={settings.embedding_provider}:{settings.embedding_model}:{settings.embedding_model_version}"
        f"|rerank={settings.reranker_provider}:{settings.reranker_model}"
        f"|k={settings.dense_k}/{settings.bm25_k}/{settings.fused_k}"
        f"/{settings.rerank_in}/{settings.context_k}"
        f"|min={min_tag}"
        f"|prompt={clean_prompt}"
        f"|llm={settings.llm_provider}:{answer_model}"
        f"|rw={rw_tag}"
    )


def compute_question_hmac(question: str, settings: Settings) -> str | None:
    """Compute a truncated domain-separated HMAC-SHA256 fingerprint using a strong app secret.

    Returns ``None`` if no suitable non-placeholder strong secret is configured so callers
    omit the fingerprint and log ``question_len`` only. Never uses unsalted hashing.
    """
    secret = settings.jwt_secret.strip()
    if not is_strong_application_secret(secret):
        return None
    subkey = hmac.new(secret.encode("utf-8"), _QUESTION_HMAC_CONTEXT, hashlib.sha256).digest()
    return hmac.new(subkey, question.encode("utf-8"), hashlib.sha256).hexdigest()[:16]


def estimate_llm_cost_usd(
    *,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    input_cost_per_1m: float | None,
    output_cost_per_1m: float | None,
) -> float | None:
    """Estimate USD cost only when both token counts and explicit pricing rates are present."""
    if (
        prompt_tokens is None
        or completion_tokens is None
        or input_cost_per_1m is None
        or output_cost_per_1m is None
    ):
        return None
    if prompt_tokens < 0 or completion_tokens < 0:
        return None
    if input_cost_per_1m < 0.0 or output_cost_per_1m < 0.0:
        return None
    total_usd = (
        (prompt_tokens * input_cost_per_1m) + (completion_tokens * output_cost_per_1m)
    ) / 1_000_000.0
    return round(total_usd, 8)


def estimate_turn_llm_cost_usd(
    settings: Settings,
    *,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    rewrite_prompt_tokens: int | None = None,
    rewrite_completion_tokens: int | None = None,
) -> float | None:
    """Estimate combined turn USD cost strictly from explicitly configured pricing."""
    answer_cost = estimate_llm_cost_usd(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        input_cost_per_1m=settings.llm_input_cost_per_1m_tokens,
        output_cost_per_1m=settings.llm_output_cost_per_1m_tokens,
    )
    rw_in_rate = settings.llm_rewrite_input_cost_per_1m_tokens
    rw_out_rate = settings.llm_rewrite_output_cost_per_1m_tokens
    if (
        rw_in_rate is None
        and rw_out_rate is None
        and settings.effective_rewrite_model == settings.effective_llm_answer_model
    ):
        rw_in_rate = settings.llm_input_cost_per_1m_tokens
        rw_out_rate = settings.llm_output_cost_per_1m_tokens

    rewrite_cost = estimate_llm_cost_usd(
        prompt_tokens=rewrite_prompt_tokens,
        completion_tokens=rewrite_completion_tokens,
        input_cost_per_1m=rw_in_rate,
        output_cost_per_1m=rw_out_rate,
    )
    if answer_cost is None and rewrite_cost is None:
        return None
    return round((answer_cost or 0.0) + (rewrite_cost or 0.0), 8)
