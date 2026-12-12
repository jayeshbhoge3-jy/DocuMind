"""Groq semantic judge adapter, FastEmbed local similarity, rate limiting, and checkpoints."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import hashlib
import json
import os
import random
import tempfile
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import openai
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from documind.core.logging import get_logger
from documind.core.settings import OFFICIAL_GROQ_BASE_URL
from documind.domain.models import ContextPassageDTO, LLMUsageDTO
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
    LocalEmbeddingError,
    SemanticSampleMetrics,
    SemanticTextEmbedder,
    build_failed_sample_metrics,
    build_judge_messages,
    cosine_similarity,
    determine_applicability,
    extract_json_object,
    normalize_passages,
    redact_secrets,
    validate_answer_relevancy_payload,
    validate_context_precision_payload,
    validate_context_recall_payload,
    validate_faithfulness_payload,
)
from documind.evaluation.metrics import RetrievedEvidenceItem
from documind.evaluation.schemas import GoldenSample
from documind.rag.llm import (
    _extract_content,
    _extract_retry_after_seconds,
    _extract_usage,
    _LangChainChatBackend,
    _to_langchain_messages,
)

logger = get_logger(__name__)

_CHECKPOINT_FORMAT_VERSION = 1


class GroqJudgeConfig(BaseModel):
    """Validated configuration for the Groq semantic judge (zero OpenAI fallback)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    judge_model: str = DEFAULT_JUDGE_MODEL
    answer_model_ref: str = DEFAULT_ANSWER_MODEL
    allow_same_judge_model: bool = False

    groq_base_url: str = OFFICIAL_GROQ_BASE_URL
    groq_api_key: SecretStr | None = Field(default=None, exclude=True, repr=False)
    allow_live_api: bool = False

    temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    max_tokens: int = Field(default=1024, ge=128, le=4096)
    timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    rpm: int = Field(default=15, ge=1, le=600)
    concurrency: int = Field(default=1, ge=1, le=8)
    max_retries: int = Field(default=3, ge=0, le=5)
    retry_base_seconds: float = Field(default=1.0, gt=0.0, le=30.0)
    max_retry_wait_seconds: float = Field(default=120.0, gt=0.0, le=3600.0)
    max_repair_attempts: int = Field(default=1, ge=0, le=2)

    use_local_embeddings: bool = True
    embedding_model: str = DEFAULT_JUDGE_EMBEDDING_MODEL
    embedding_cache_dir: str | None = None
    embedding_local_files_only: bool = False

    @model_validator(mode="after")
    def _validate_policy(self) -> GroqJudgeConfig:
        j_model = self.judge_model.strip()
        a_model = self.answer_model_ref.strip()
        if not j_model:
            msg = "judge_model must not be empty."
            raise EvaluationConfigError(msg)
        if not self.allow_same_judge_model and a_model and j_model == a_model:
            msg = (
                f"Judge model ({j_model!r}) must differ from answer model ({a_model!r}); "
                "set allow_same_judge_model=True only for isolated debugging."
            )
            raise EvaluationConfigError(msg)

        cleaned_url = self.groq_base_url.strip().rstrip("/")
        if not cleaned_url.startswith(("https://", "http://")):
            msg = "groq_base_url must start with 'https://' or 'http://'."
            raise EvaluationConfigError(msg)
        if "api.openai.com" in cleaned_url.lower():
            msg = "OpenAI API endpoints are forbidden for GroqSemanticJudge."
            raise EvaluationConfigError(msg)
        object.__setattr__(self, "judge_model", j_model)
        object.__setattr__(self, "answer_model_ref", a_model)
        object.__setattr__(self, "groq_base_url", cleaned_url)
        return self


class AsyncRpmLimiter:
    """Async requests-per-minute pacer enforcing minimum spacing between request starts."""

    def __init__(
        self,
        *,
        rpm: int,
        clock: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        if rpm < 1:
            msg = "rpm must be >= 1"
            raise ValueError(msg)
        self._min_interval = 60.0 / float(rpm)
        self._clock = clock or time.monotonic
        self._sleep = sleep_fn or asyncio.sleep
        self._lock = asyncio.Lock()
        self._last_started_at: float | None = None

    @property
    def min_interval_seconds(self) -> float:
        return self._min_interval

    async def acquire(self) -> None:
        async with self._lock:
            now = self._clock()
            if self._last_started_at is not None:
                elapsed = now - self._last_started_at
                remaining = self._min_interval - elapsed
                if remaining > 0.0:
                    await self._sleep(remaining)
                    now = self._clock()
            self._last_started_at = now


class FastEmbedSemanticEmbedder:
    """Bounded local CPU FastEmbed text embedder for semantic answer relevancy."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_JUDGE_EMBEDDING_MODEL,
        cache_dir: str | None = None,
        local_files_only: bool = False,
        threads: int = 2,
        encoder_factory: Callable[[], Any] | None = None,
    ) -> None:
        if not model_name.strip():
            msg = "embedding_model must not be empty."
            raise LocalEmbeddingError(msg)
        self._model_name = model_name.strip()
        self._cache_dir = cache_dir.strip() if cache_dir else None
        self._local_files_only = local_files_only
        self._threads = threads
        self._encoder_factory = encoder_factory or self._default_encoder_factory
        self._model: Any = None
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="documind-eval-emb",
        )
        self._init_lock = asyncio.Lock()

    def _default_encoder_factory(self) -> Any:
        from fastembed import TextEmbedding

        return TextEmbedding(
            model_name=self._model_name,
            cache_dir=self._cache_dir,
            threads=self._threads,
            providers=["CPUExecutionProvider"],
            lazy_load=False,
            local_files_only=self._local_files_only,
        )

    @property
    def model_name(self) -> str:
        return self._model_name

    def _ensure_loaded_sync(self) -> Any:
        if self._model is None:
            try:
                self._model = self._encoder_factory()
            except Exception as exc:
                safe_msg = redact_secrets(str(exc))
                raise LocalEmbeddingError(
                    f"Failed to initialize local FastEmbed model {self._model_name!r}: {safe_msg}"
                ) from exc
        return self._model

    def _embed_sync(self, texts: list[str]) -> list[list[float]]:
        model = self._ensure_loaded_sync()
        try:
            raw_vecs = list(model.embed(texts))
        except Exception as exc:
            safe_msg = redact_secrets(str(exc))
            raise LocalEmbeddingError(
                f"Local FastEmbed embedding inference failed ({type(exc).__name__}): {safe_msg}"
            ) from exc

        if len(raw_vecs) != len(texts):
            msg = f"Expected {len(texts)} embedding vectors, got {len(raw_vecs)}."
            raise LocalEmbeddingError(msg)

        out: list[list[float]] = []
        expected_dim: int | None = None
        for vec in raw_vecs:
            floats = [float(x) for x in vec]
            if not floats:
                msg = "Local FastEmbed returned an empty embedding vector."
                raise LocalEmbeddingError(msg)
            if expected_dim is None:
                expected_dim = len(floats)
            elif len(floats) != expected_dim:
                msg = (
                    f"Inconsistent FastEmbed dimension: expected {expected_dim}, got {len(floats)}."
                )
                raise LocalEmbeddingError(msg)
            out.append(floats)
        return out

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        async with self._init_lock:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(self._executor, self._embed_sync, list(texts))

    async def aclose(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)


def _is_permanent_provider_error(exc: BaseException) -> bool:
    if isinstance(
        exc,
        (
            openai.AuthenticationError,
            openai.PermissionDeniedError,
            openai.BadRequestError,
            openai.NotFoundError,
            openai.UnprocessableEntityError,
        ),
    ):
        return True
    if isinstance(exc, openai.APIStatusError):
        status = getattr(exc, "status_code", None)
        if isinstance(status, int) and 400 <= status < 500 and status not in (408, 429):
            return True
    return False


def _is_transient_provider_error(exc: BaseException) -> bool:
    if isinstance(
        exc,
        (
            TimeoutError,
            asyncio.TimeoutError,
            openai.RateLimitError,
            openai.APITimeoutError,
            openai.APIConnectionError,
        ),
    ):
        return True
    if isinstance(exc, openai.APIStatusError):
        status = getattr(exc, "status_code", None)
        if isinstance(status, int) and status in {408, 429, 500, 502, 503, 504}:
            return True
    return False


def _extract_retry_after_any(exc: BaseException) -> int | None:
    parsed = _extract_retry_after_seconds(exc)
    if parsed is not None:
        return parsed
    if isinstance(exc, openai.APIStatusError) and getattr(exc, "status_code", None) == 429:
        resp = getattr(exc, "response", None)
        headers = getattr(resp, "headers", None)
        if headers is not None:
            raw = headers.get("retry-after")
            if isinstance(raw, str):
                cleaned = raw.strip()
                if cleaned.isdigit():
                    return max(1, min(3600, int(cleaned)))
    return None


class GroqSemanticJudge:
    """Groq-backed custom RAGAS-style semantic evaluator behind the SemanticJudge protocol."""

    def __init__(
        self,
        config: GroqJudgeConfig,
        *,
        client: _LangChainChatBackend | None = None,
        embedder: SemanticTextEmbedder | None = None,
        clock: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] | None = None,
        jitter_fn: Callable[[float, float], float] | None = None,
    ) -> None:
        self._config = config
        self._clock = clock or time.monotonic
        self._sleep = sleep_fn or asyncio.sleep
        self._jitter = jitter_fn or random.uniform
        self._secrets: tuple[str, ...] = (
            (config.groq_api_key.get_secret_value(),)
            if config.groq_api_key is not None and config.groq_api_key.get_secret_value().strip()
            else ()
        )

        if client is not None:
            self._client: _LangChainChatBackend = client
        else:
            if not config.allow_live_api:
                msg = (
                    "Live Groq judge requests require explicit opt-in (allow_live_api=True) "
                    "or an injected test client."
                )
                raise EvaluationConfigError(msg)
            if not self._secrets:
                msg = "GROQ_API_KEY must be provided when live Groq semantic judging is enabled."
                raise EvaluationConfigError(msg)
            self._client = ChatOpenAI(
                model_name=config.judge_model,
                openai_api_key=SecretStr(self._secrets[0]),
                openai_api_base=config.groq_base_url,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                request_timeout=config.timeout_seconds,
                n=1,
                max_retries=0,
            )

        self._owns_embedder = False
        if embedder is not None:
            self._embedder: SemanticTextEmbedder | None = embedder
        elif config.use_local_embeddings:
            self._embedder = FastEmbedSemanticEmbedder(
                model_name=config.embedding_model,
                cache_dir=config.embedding_cache_dir,
                local_files_only=config.embedding_local_files_only,
            )
            self._owns_embedder = True
        else:
            self._embedder = None

        self._limiter = AsyncRpmLimiter(
            rpm=config.rpm,
            clock=self._clock,
            sleep_fn=self._sleep,
        )
        self._semaphore = asyncio.Semaphore(config.concurrency)

    @property
    def judge_model(self) -> str:
        return self._config.judge_model

    @property
    def embedding_model(self) -> str | None:
        return self._embedder.model_name if self._embedder is not None else None

    def _provider_call_kwargs(self) -> dict[str, Any]:
        if self._config.judge_model.startswith("openai/gpt-oss"):
            return {
                "extra_body": {
                    "reasoning_effort": "low",
                    "include_reasoning": False,
                }
            }
        return {}

    async def _invoke_once_with_retry(
        self,
        messages: list[dict[str, str]],
    ) -> tuple[str, LLMUsageDTO, int, int]:
        """Execute one paced judge call with bounded retry/backoff and error classification."""
        lc_messages = _to_langchain_messages(messages)
        extra_kwargs = self._provider_call_kwargs()
        retries_made = 0

        for attempt in range(self._config.max_retries + 1):
            await self._limiter.acquire()
            requests_made = attempt + 1
            try:
                async with self._semaphore:
                    response = await asyncio.wait_for(
                        self._client.ainvoke(
                            lc_messages,
                            max_tokens=self._config.max_tokens,
                            timeout=self._config.timeout_seconds,
                            n=1,
                            **extra_kwargs,
                        ),
                        timeout=self._config.timeout_seconds,
                    )
                content = _extract_content(response)
                usage = _extract_usage(response)
                return content, usage, requests_made, retries_made
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                safe_msg = redact_secrets(str(exc), secrets=self._secrets)
                if _is_permanent_provider_error(exc):
                    raise JudgePermanentError(
                        f"Permanent Groq judge error ({type(exc).__name__}): {safe_msg}",
                        request_count=requests_made,
                        retry_count=retries_made,
                    ) from exc

                if not _is_transient_provider_error(exc):
                    raise JudgePermanentError(
                        f"Unexpected Groq judge error ({type(exc).__name__}): {safe_msg}",
                        request_count=requests_made,
                        retry_count=retries_made,
                    ) from exc

                retry_after = _extract_retry_after_any(exc)
                if attempt >= self._config.max_retries:
                    if retry_after is not None or isinstance(exc, openai.RateLimitError):
                        raise JudgeRateLimitError(
                            f"Groq rate limit persisted after {retries_made} retries.",
                            retry_after=retry_after,
                            request_count=requests_made,
                            retry_count=retries_made,
                        ) from exc
                    raise JudgeTransientError(
                        f"Transient Groq judge error ({type(exc).__name__}) after "
                        f"{retries_made} retries: {safe_msg}",
                        request_count=requests_made,
                        retry_count=retries_made,
                    ) from exc

                exp_wait = self._config.retry_base_seconds * (2**attempt)
                jitter = self._jitter(0.0, self._config.retry_base_seconds * 0.25)
                delay = max(float(retry_after or 0), exp_wait + max(0.0, jitter))
                if delay > self._config.max_retry_wait_seconds:
                    if retry_after is not None or isinstance(exc, openai.RateLimitError):
                        raise JudgeRateLimitError(
                            f"Groq retry-after ({delay:.1f}s) exceeds max wait budget.",
                            retry_after=retry_after,
                            request_count=requests_made,
                            retry_count=retries_made,
                        ) from exc
                    raise JudgeTransientError(
                        f"Retry backoff ({delay:.1f}s) exceeds max wait budget.",
                        request_count=requests_made,
                        retry_count=retries_made,
                    ) from exc

                retries_made += 1
                await self._sleep(delay)

        raise AssertionError("Unreachable retry loop state")

    def _validate_combined_payload(
        self,
        raw_text: str,
        *,
        sample: GoldenSample,
        applicability: Any,
        passage_count: int,
        embedding_similarity: float | None = None,
    ) -> tuple[
        FaithfulnessResult,
        AnswerRelevancyResult | None,
        dict[str, Any] | None,
        ContextPrecisionResult,
        ContextRecallResult,
    ]:
        data = extract_json_object(raw_text)
        expected_keys = set(applicability.active_dimensions)
        actual_keys = set(data.keys())
        missing_keys = sorted(expected_keys - actual_keys)
        extra_keys = sorted(actual_keys - expected_keys)
        if missing_keys or extra_keys:
            msg = (
                f"Judge JSON keys mismatch: missing={missing_keys}, unexpected={extra_keys}, "
                f"expected={sorted(expected_keys)}."
            )
            raise JudgeOutputValidationError(msg)

        if applicability.faithfulness:
            faith = validate_faithfulness_payload(data["faithfulness"])
        else:
            faith = FaithfulnessResult(
                applicable=False,
                not_applicable_reason=applicability.faithfulness_reason,
            )

        rel_raw: dict[str, Any] | None = None
        rel_res: AnswerRelevancyResult | None = None
        if applicability.answer_relevancy:
            # First validate structure without embedding blend so inferred_question is vetted
            rel_raw = data["answer_relevancy"]
            rel_res = validate_answer_relevancy_payload(
                rel_raw,
                embedding_similarity=embedding_similarity,
                embedding_model=self.embedding_model,
            )
        else:
            rel_res = AnswerRelevancyResult(
                applicable=False,
                not_applicable_reason=applicability.answer_relevancy_reason,
            )

        if applicability.context_precision:
            cp_res = validate_context_precision_payload(
                data["context_precision"],
                passage_count=passage_count,
            )
        else:
            cp_res = ContextPrecisionResult(
                applicable=False,
                not_applicable_reason=applicability.context_precision_reason,
            )

        if applicability.context_recall:
            cr_res = validate_context_recall_payload(data["context_recall"])
        else:
            cr_res = ContextRecallResult(
                applicable=False,
                not_applicable_reason=applicability.context_recall_reason,
            )

        _ = sample
        return faith, rel_res, rel_raw, cp_res, cr_res

    async def judge_sample(
        self,
        sample: GoldenSample,
        *,
        final_answer: str | None,
        passages: Sequence[ContextPassageDTO | RetrievedEvidenceItem],
        insufficient_evidence: bool | None = None,
    ) -> SemanticSampleMetrics:
        """Evaluate one sample across applicable semantic dimensions with repair & fallback."""
        started = self._clock()
        norm_passages = normalize_passages(passages)
        applicability = determine_applicability(
            sample,
            final_answer=final_answer,
            passages=norm_passages,
            insufficient_evidence=insufficient_evidence,
        )

        if final_answer is None or not final_answer.strip():
            return build_failed_sample_metrics(
                sample,
                judge_model=self.judge_model,
                applicability=determine_applicability(
                    sample,
                    final_answer="placeholder",
                    passages=norm_passages,
                    insufficient_evidence=insufficient_evidence,
                ),
                error_type="MissingAnswerError",
                error_message="Cannot evaluate semantic quality when final_answer is missing.",
                latency_ms=round(max(0.0, (self._clock() - started) * 1000.0), 2),
            )

        if not applicability.active_dimensions:
            return SemanticSampleMetrics(
                sample_id=sample.sample_id,
                category=sample.category,
                expected_behavior=sample.expected_behavior,
                status="completed",
                judge_model=self.judge_model,
                faithfulness=FaithfulnessResult(
                    applicable=False,
                    not_applicable_reason=applicability.faithfulness_reason,
                ),
                answer_relevancy=AnswerRelevancyResult(
                    applicable=False,
                    not_applicable_reason=applicability.answer_relevancy_reason,
                ),
                context_precision=ContextPrecisionResult(
                    applicable=False,
                    not_applicable_reason=applicability.context_precision_reason,
                ),
                context_recall=ContextRecallResult(
                    applicable=False,
                    not_applicable_reason=applicability.context_recall_reason,
                ),
                latency_ms=round(max(0.0, (self._clock() - started) * 1000.0), 2),
            )

        messages = build_judge_messages(
            sample,
            final_answer=final_answer,
            passages=norm_passages,
            applicability=applicability,
        )

        total_requests = 0
        total_retries = 0
        repair_count = 0
        in_tokens_list: list[int] = []
        out_tokens_list: list[int] = []
        raw_text = ""

        try:
            for attempt in range(self._config.max_repair_attempts + 1):
                raw_text, usage, reqs, rets = await self._invoke_once_with_retry(messages)
                total_requests += reqs
                total_retries += rets
                if usage.prompt_tokens is not None:
                    in_tokens_list.append(usage.prompt_tokens)
                if usage.completion_tokens is not None:
                    out_tokens_list.append(usage.completion_tokens)

                try:
                    faith, rel_res, rel_raw, cp_res, cr_res = self._validate_combined_payload(
                        raw_text,
                        sample=sample,
                        applicability=applicability,
                        passage_count=len(norm_passages),
                    )
                    break
                except JudgeOutputValidationError as val_exc:
                    if attempt >= self._config.max_repair_attempts:
                        raise
                    repair_count += 1
                    messages = [
                        *messages,
                        {"role": "assistant", "content": raw_text[:2000]},
                        {
                            "role": "user",
                            "content": (
                                "Your previous JSON output failed strict schema validation: "
                                f"{redact_secrets(str(val_exc), secrets=self._secrets)[:300]}. "
                                "Return ONLY a valid JSON object matching the exact schema keys "
                                "and constraints, with NO extra keys or commentary."
                            ),
                        },
                    ]
            else:  # pragma: no cover
                raise AssertionError("Unreachable repair loop state")

            if (
                applicability.answer_relevancy
                and rel_res is not None
                and rel_raw is not None
                and self._embedder is not None
                and rel_res.inferred_question
            ):
                vecs = await self._embedder.embed_texts(
                    [sample.question, rel_res.inferred_question]
                )
                sim = cosine_similarity(vecs[0], vecs[1])
                rel_res = validate_answer_relevancy_payload(
                    rel_raw,
                    embedding_similarity=sim,
                    embedding_model=self._embedder.model_name,
                )

            assert rel_res is not None
            latency_ms = round(max(0.0, (self._clock() - started) * 1000.0), 2)
            in_sum = sum(in_tokens_list) if in_tokens_list else None
            out_sum = sum(out_tokens_list) if out_tokens_list else None

            logger.info(
                "semantic_judge_sample_completed",
                sample_id=sample.sample_id,
                judge_model=self.judge_model,
                request_count=total_requests,
                retry_count=total_retries,
                repair_count=repair_count,
                latency_ms=latency_ms,
            )
            return SemanticSampleMetrics(
                sample_id=sample.sample_id,
                category=sample.category,
                expected_behavior=sample.expected_behavior,
                status="completed",
                judge_model=self.judge_model,
                faithfulness=faith,
                answer_relevancy=rel_res,
                context_precision=cp_res,
                context_recall=cr_res,
                request_count=total_requests,
                repair_count=repair_count,
                retry_count=total_retries,
                input_tokens=in_sum,
                output_tokens=out_sum,
                latency_ms=latency_ms,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            total_requests += int(getattr(exc, "request_count", 0))
            total_retries += int(getattr(exc, "retry_count", 0))
            latency_ms = round(max(0.0, (self._clock() - started) * 1000.0), 2)
            safe_err = redact_secrets(str(exc), secrets=self._secrets) or type(exc).__name__
            logger.warning(
                "semantic_judge_sample_failed",
                sample_id=sample.sample_id,
                judge_model=self.judge_model,
                error_type=type(exc).__name__,
                request_count=total_requests,
                retry_count=total_retries,
                repair_count=repair_count,
            )
            return build_failed_sample_metrics(
                sample,
                judge_model=self.judge_model,
                applicability=applicability,
                error_type=type(exc).__name__,
                error_message=safe_err,
                request_count=total_requests,
                repair_count=repair_count,
                retry_count=total_retries,
                input_tokens=sum(in_tokens_list) if in_tokens_list else None,
                output_tokens=sum(out_tokens_list) if out_tokens_list else None,
                latency_ms=latency_ms,
            )

    async def aclose(self) -> None:
        """Close underlying async HTTP clients and owned local embedding executors cleanly."""
        for attr in ("async_client", "http_async_client", "_client"):
            client_obj = getattr(self._client, attr, None)
            aclose = getattr(client_obj, "aclose", None)
            if callable(aclose):
                with contextlib.suppress(Exception):
                    await aclose()
        if self._owns_embedder and self._embedder is not None:
            with contextlib.suppress(Exception):
                await self._embedder.aclose()


# ---------------------------------------------------------------------------
# Run-Scoped Atomic JSONL Checkpoint & Resume Store
# ---------------------------------------------------------------------------


def compute_run_scope_hash(
    *,
    dataset_sha256: str,
    corpus_manifest_sha256: str,
    pipeline_version: str,
    judge_model: str,
    answer_model_ref: str,
    use_local_embeddings: bool,
    embedding_model: str | None,
) -> str:
    """Compute a deterministic scope fingerprint binding checkpoints safely to one run config."""
    payload = json.dumps(
        {
            "dataset_sha256": dataset_sha256,
            "corpus_manifest_sha256": corpus_manifest_sha256,
            "pipeline_version": pipeline_version,
            "judge_model": judge_model,
            "answer_model_ref": answer_model_ref,
            "use_local_embeddings": use_local_embeddings,
            "embedding_model": embedding_model,
            "rubric_version": JUDGE_RUBRIC_VERSION,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _atomic_write_lines(path: Path, lines: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_ckpt_", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    text = "\n".join(lines) + ("\n" if lines else "")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


class JudgeCheckpointStore:
    """Run-scoped atomic JSONL checkpoint store preventing duplicate judge calls on resume."""

    def __init__(self, *, path: Path, run_scope: str) -> None:
        self._path = path
        self._run_scope = run_scope
        self._completed: dict[str, SemanticSampleMetrics] = {}

    @property
    def path(self) -> Path:
        return self._path

    @property
    def run_scope(self) -> str:
        return self._run_scope

    def load(self) -> dict[str, SemanticSampleMetrics]:
        """Load completed sample results if checkpoint exists; reject mismatched run scopes."""
        if not self._path.exists():
            return {}
        raw_lines = [
            ln.strip() for ln in self._path.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        if not raw_lines:
            return {}

        saw_meta = False
        loaded: dict[str, SemanticSampleMetrics] = {}
        for idx, line in enumerate(raw_lines, start=1):
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                msg = f"Corrupt JSON at checkpoint line {idx}: {exc.msg}"
                raise CheckpointMismatchError(msg) from exc

            rec_type = obj.get("record_type")
            if rec_type == "meta":
                saw_meta = True
                if obj.get("run_scope") != self._run_scope:
                    msg = (
                        "Checkpoint run_scope does not match active dataset, pipeline, "
                        "or judge configuration."
                    )
                    raise CheckpointMismatchError(msg)
            elif rec_type == "sample":
                metrics = SemanticSampleMetrics.model_validate(obj.get("metrics"))
                if metrics.status == "completed":
                    loaded[metrics.sample_id] = metrics.model_copy(update={"from_checkpoint": True})
            else:
                msg = f"Unsupported checkpoint record_type at line {idx}."
                raise CheckpointMismatchError(msg)

        if not saw_meta:
            msg = "Checkpoint file is missing required run_scope metadata header."
            raise CheckpointMismatchError(msg)

        self._completed = loaded
        return dict(self._completed)

    def get_completed(self, sample_id: str) -> SemanticSampleMetrics | None:
        return self._completed.get(sample_id)

    def seed_completed(self, items: Mapping[str, SemanticSampleMetrics]) -> None:
        """Merge pre-loaded completed checkpoint entries without touching disk yet."""
        for sid, res in items.items():
            if res.status == "completed":
                self._completed[sid] = res.model_copy(update={"from_checkpoint": True})

    def save_completed(self, metrics: SemanticSampleMetrics) -> None:
        """Atomically persist a completed sample result without duplicating sample_ids."""
        if metrics.status != "completed":
            return
        self._completed[metrics.sample_id] = metrics
        lines = [
            json.dumps(
                {
                    "record_type": "meta",
                    "version": _CHECKPOINT_FORMAT_VERSION,
                    "run_scope": self._run_scope,
                }
            )
        ]
        for sid in sorted(self._completed):
            lines.append(
                json.dumps(
                    {
                        "record_type": "sample",
                        "sample_id": sid,
                        "metrics": self._completed[sid].model_dump(mode="json"),
                    }
                )
            )
        _atomic_write_lines(self._path, lines)
