"""OpenAI LLM adapter behind the domain LLM port (Phase 6 §3.2, §7 Slice 6.2).

LangChain and OpenAI SDK types stay encapsulated strictly inside this module.
No tools are exposed, n=1 is enforced, and ambiguous provider calls never auto-retry.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import suppress
from typing import Any, Protocol

import openai
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from documind.core.errors import ServiceUnavailableError
from documind.core.logging import get_logger
from documind.core.settings import (
    ALLOWLISTED_OPENAI_MODEL_ENCODINGS,
    OFFICIAL_GROQ_BASE_URL,
    Settings,
)
from documind.domain.fakes import FakeLLM
from documind.domain.models import LLMCompletionDTO, LLMStreamChunkDTO, LLMUsageDTO
from documind.domain.ports import LLM

logger = get_logger(__name__)


class _LangChainChatBackend(Protocol):
    """Minimal subset of LangChain ChatModel used by OpenAILLM."""

    async def ainvoke(self, input: Any, **kwargs: Any) -> Any: ...

    def astream(self, input: Any, **kwargs: Any) -> AsyncIterator[Any]: ...


def get_model_encoding(model: str) -> str:
    """Return the verified tiktoken encoding name for an allowlisted OpenAI model."""
    encoding_name = ALLOWLISTED_OPENAI_MODEL_ENCODINGS.get(model)
    if encoding_name is None:
        msg = (
            f"Model {model!r} is not in ALLOWLISTED_OPENAI_MODEL_ENCODINGS "
            f"({sorted(ALLOWLISTED_OPENAI_MODEL_ENCODINGS)})."
        )
        raise ValueError(msg)
    return encoding_name


def _to_langchain_messages(messages: Sequence[Mapping[str, str]]) -> list[BaseMessage]:
    converted: list[BaseMessage] = []
    for message in messages:
        role = message.get("role", "")
        content = message.get("content", "")
        if role == "system":
            converted.append(SystemMessage(content=content))
        elif role == "user":
            converted.append(HumanMessage(content=content))
        elif role == "assistant":
            converted.append(AIMessage(content=content))
        else:
            msg = f"Unsupported message role for LLM invocation: {role!r}"
            raise ValueError(msg)
    return converted


def _parse_optional_nonneg_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int) and value >= 0:
        return value
    return None


def _extract_usage(response: Any) -> LLMUsageDTO:
    usage_meta = getattr(response, "usage_metadata", None)
    if isinstance(usage_meta, Mapping):
        prompt = _parse_optional_nonneg_int(usage_meta.get("input_tokens"))
        completion = _parse_optional_nonneg_int(usage_meta.get("output_tokens"))
        total = _parse_optional_nonneg_int(usage_meta.get("total_tokens"))
        if prompt is not None or completion is not None or total is not None:
            return LLMUsageDTO(
                prompt_tokens=prompt,
                completion_tokens=completion,
                total_tokens=total,
            )

    resp_meta = getattr(response, "response_metadata", None)
    if isinstance(resp_meta, Mapping):
        token_usage = resp_meta.get("token_usage") or resp_meta.get("usage")
        if not isinstance(token_usage, Mapping):
            x_groq = resp_meta.get("x_groq")
            if isinstance(x_groq, Mapping):
                token_usage = x_groq.get("usage")
        if isinstance(token_usage, Mapping):
            prompt = _parse_optional_nonneg_int(token_usage.get("prompt_tokens"))
            completion = _parse_optional_nonneg_int(token_usage.get("completion_tokens"))
            total = _parse_optional_nonneg_int(token_usage.get("total_tokens"))
            if prompt is not None or completion is not None or total is not None:
                return LLMUsageDTO(
                    prompt_tokens=prompt,
                    completion_tokens=completion,
                    total_tokens=total,
                )

    return LLMUsageDTO(prompt_tokens=None, completion_tokens=None, total_tokens=None)


def _extract_content(response: Any) -> str:
    raw = getattr(response, "content", "")
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        parts: list[str] = []
        for item in raw:
            if isinstance(item, str):
                parts.append(item)
            elif (
                isinstance(item, Mapping)
                and item.get("type") in (None, "text", "output_text")
                and isinstance(item.get("text"), str)
            ):
                parts.append(item["text"])
        return "".join(parts)
    return str(raw)


def _extract_finish_reason(response: Any) -> str | None:
    resp_meta = getattr(response, "response_metadata", None)
    if isinstance(resp_meta, Mapping):
        reason = resp_meta.get("finish_reason")
        if isinstance(reason, str):
            return reason
    return None


def _extract_retry_after_seconds(exc: BaseException) -> int | None:
    """Parse bounded positive Retry-After header from upstream 429 responses without leakage."""
    if not isinstance(exc, openai.RateLimitError):
        return None
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None)
    if headers is None:
        return None
    raw = headers.get("retry-after")
    if isinstance(raw, str):
        cleaned = raw.strip()
        if cleaned.isdigit():
            return max(1, min(3600, int(cleaned)))
    return None


class OpenAILLM:
    """Bounded, non-retrying OpenAI-compatible LLM adapter (OpenAI & Groq)."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "",
        temperature: float = 0.1,
        default_max_tokens: int = 1024,
        default_timeout_seconds: float = 20.0,
        concurrency: int = 4,
        environment: str = "development",
        allow_unverified_proxy_in_prod: bool = False,
        provider_name: str = "openai",
        client: _LangChainChatBackend | None = None,
    ) -> None:
        if concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        if default_max_tokens < 1:
            raise ValueError("default_max_tokens must be >= 1")
        if default_timeout_seconds <= 0.0:
            raise ValueError("default_timeout_seconds must be > 0.0")
        clean_provider = provider_name.strip().lower() or "openai"
        clean_base_url = base_url.strip().rstrip("/")
        if environment == "production":
            if clean_provider == "openai":
                if model not in ALLOWLISTED_OPENAI_MODEL_ENCODINGS:
                    raise ServiceUnavailableError(
                        "Configured LLM model is not allowlisted for production.",
                        code="LLM_CONFIG_ERROR",
                    )
                if clean_base_url and not allow_unverified_proxy_in_prod:
                    raise ServiceUnavailableError(
                        "Custom LLM proxy base URL is disabled in production.",
                        code="LLM_CONFIG_ERROR",
                    )
            elif clean_provider == "groq":
                if not model.strip():
                    raise ServiceUnavailableError(
                        "GROQ_MODEL must not be empty in production.",
                        code="LLM_CONFIG_ERROR",
                    )
                if (
                    clean_base_url
                    and clean_base_url != OFFICIAL_GROQ_BASE_URL
                    and not allow_unverified_proxy_in_prod
                ):
                    raise ServiceUnavailableError(
                        "Custom Groq proxy base URL is disabled in production.",
                        code="LLM_CONFIG_ERROR",
                    )
        if client is None and not api_key.strip():
            raise ServiceUnavailableError(
                f"{clean_provider.capitalize()} LLM API key is not configured.",
                code="LLM_UNAVAILABLE",
            )

        self._provider = clean_provider
        self._model = model
        self._default_max_tokens = default_max_tokens
        self._default_timeout_seconds = default_timeout_seconds
        self._semaphore = asyncio.Semaphore(concurrency)
        effective_base = clean_base_url or (
            OFFICIAL_GROQ_BASE_URL if clean_provider == "groq" else None
        )
        self._client: _LangChainChatBackend = (
            client
            if client is not None
            else ChatOpenAI(
                model_name=model,
                openai_api_key=SecretStr(api_key),
                openai_api_base=effective_base,
                temperature=temperature,
                max_tokens=default_max_tokens,
                request_timeout=default_timeout_seconds,
                n=1,
                max_retries=0,
            )
        )

    def _provider_call_kwargs(self, effective_model: str) -> dict[str, Any]:
        """Return safe provider-specific kwargs avoiding reasoning CoT leakage/truncation."""
        if self._provider == "groq" and effective_model.startswith("openai/gpt-oss"):
            return {
                "extra_body": {
                    "reasoning_effort": "low",
                    "include_reasoning": False,
                }
            }
        return {}

    async def complete_with_usage(
        self,
        messages: list[dict[str, str]],
        *,
        model: str = "",
        timeout: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMCompletionDTO:
        """Execute a single bounded completion call (tools=[], n=1, max_retries=0)."""
        effective_model = model.strip() or self._model
        effective_timeout = self._default_timeout_seconds if timeout is None else timeout
        effective_max_tokens = self._default_max_tokens if max_tokens is None else max_tokens
        if effective_timeout <= 0.0:
            raise ServiceUnavailableError(
                "LLM execution window exhausted prior to provider call.",
                code="LLM_UNAVAILABLE",
            )
        if effective_max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")

        lc_messages = _to_langchain_messages(messages)
        extra_kwargs = self._provider_call_kwargs(effective_model)
        start = time.monotonic()

        async with self._semaphore:
            try:
                response = await asyncio.wait_for(
                    self._client.ainvoke(
                        lc_messages,
                        max_tokens=effective_max_tokens,
                        timeout=effective_timeout,
                        n=1,
                        **extra_kwargs,
                    ),
                    timeout=effective_timeout,
                )
            except asyncio.CancelledError:
                logger.info(
                    "llm_call_cancelled",
                    provider=self._provider,
                    model=effective_model,
                    latency_ms=round((time.monotonic() - start) * 1000, 1),
                )
                raise
            except (
                TimeoutError,
                openai.APITimeoutError,
                openai.APIConnectionError,
                openai.RateLimitError,
                openai.APIStatusError,
                openai.OpenAIError,
            ) as exc:
                retry_after = _extract_retry_after_seconds(exc)
                logger.warning(
                    "llm_call_failed",
                    provider=self._provider,
                    model=effective_model,
                    error_type=type(exc).__name__,
                    status_code=getattr(exc, "status_code", None),
                    latency_ms=round((time.monotonic() - start) * 1000, 1),
                )
                raise ServiceUnavailableError(
                    "LLM service temporarily unavailable.",
                    code="LLM_UNAVAILABLE",
                    detail={"retry_after": retry_after} if retry_after is not None else None,
                ) from exc
            except Exception as exc:
                logger.warning(
                    "llm_call_unexpected_error",
                    provider=self._provider,
                    model=effective_model,
                    error_type=type(exc).__name__,
                    latency_ms=round((time.monotonic() - start) * 1000, 1),
                )
                raise ServiceUnavailableError(
                    "LLM service temporarily unavailable.",
                    code="LLM_UNAVAILABLE",
                ) from exc

        usage = _extract_usage(response)
        latency_ms = round((time.monotonic() - start) * 1000, 1)
        logger.info(
            "llm_call_completed",
            provider=self._provider,
            model=effective_model,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
            latency_ms=latency_ms,
        )
        return LLMCompletionDTO(
            content=_extract_content(response),
            usage=usage,
            model=effective_model,
            finish_reason=_extract_finish_reason(response),
        )

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str = "",
        timeout: float = 20.0,
        max_tokens: int | None = None,
    ) -> str:
        """Return completion text matching the base LLM protocol."""
        result = await self.complete_with_usage(
            messages,
            model=model,
            timeout=timeout,
            max_tokens=max_tokens,
        )
        return result.content

    async def stream(
        self,
        messages: list[dict[str, str]],
        *,
        model: str = "",
    ) -> AsyncIterator[str]:
        """Stream completion chunks under bounded concurrency."""
        async for chunk in self.stream_with_usage(
            messages,
            model=model,
            timeout=self._default_timeout_seconds,
            max_tokens=self._default_max_tokens,
        ):
            if chunk.delta:
                yield chunk.delta

    async def stream_with_usage(
        self,
        messages: list[dict[str, str]],
        *,
        model: str = "",
        timeout: float | None = None,
        max_tokens: int | None = None,
        idle_timeout: float | None = None,
    ) -> AsyncIterator[LLMStreamChunkDTO]:
        """Stream deltas + terminal usage under bounded concurrency and deadlines."""
        effective_model = model.strip() or self._model
        effective_timeout = self._default_timeout_seconds if timeout is None else timeout
        effective_max_tokens = self._default_max_tokens if max_tokens is None else max_tokens
        if effective_timeout <= 0.0:
            raise ServiceUnavailableError(
                "LLM execution window exhausted prior to provider call.",
                code="LLM_UNAVAILABLE",
            )
        if effective_max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        if idle_timeout is not None and idle_timeout <= 0.0:
            raise ValueError("idle_timeout must be > 0.0")

        lc_messages = _to_langchain_messages(messages)
        extra_kwargs = self._provider_call_kwargs(effective_model)
        start = time.monotonic()
        deadline = start + effective_timeout
        last_usage = LLMUsageDTO(prompt_tokens=None, completion_tokens=None, total_tokens=None)

        async with self._semaphore:
            raw_iter: AsyncIterator[Any] | None = None
            try:
                raw_iter = self._client.astream(
                    lc_messages,
                    max_tokens=effective_max_tokens,
                    timeout=effective_timeout,
                    n=1,
                    stream_options={"include_usage": True},
                    **extra_kwargs,
                )
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        raise TimeoutError("LLM stream total deadline exceeded.")
                    chunk_timeout = (
                        remaining if idle_timeout is None else min(remaining, idle_timeout)
                    )
                    try:
                        raw_chunk = await asyncio.wait_for(anext(raw_iter), timeout=chunk_timeout)
                    except StopAsyncIteration:
                        break

                    delta = _extract_content(raw_chunk)
                    chunk_usage = _extract_usage(raw_chunk)
                    has_usage = (
                        chunk_usage.prompt_tokens is not None
                        or chunk_usage.completion_tokens is not None
                        or chunk_usage.total_tokens is not None
                    )
                    finish_reason = _extract_finish_reason(raw_chunk)
                    if has_usage:
                        last_usage = chunk_usage
                    if delta or has_usage or finish_reason is not None:
                        yield LLMStreamChunkDTO(
                            delta=delta,
                            usage=chunk_usage if has_usage else None,
                            finish_reason=finish_reason,
                            model=effective_model,
                        )
            except asyncio.CancelledError:
                logger.info(
                    "llm_stream_cancelled",
                    provider=self._provider,
                    model=effective_model,
                    latency_ms=round((time.monotonic() - start) * 1000, 1),
                )
                raise
            except (
                TimeoutError,
                openai.APITimeoutError,
                openai.APIConnectionError,
                openai.RateLimitError,
                openai.APIStatusError,
                openai.OpenAIError,
            ) as exc:
                retry_after = _extract_retry_after_seconds(exc)
                logger.warning(
                    "llm_stream_failed",
                    provider=self._provider,
                    model=effective_model,
                    error_type=type(exc).__name__,
                    status_code=getattr(exc, "status_code", None),
                    latency_ms=round((time.monotonic() - start) * 1000, 1),
                )
                raise ServiceUnavailableError(
                    "LLM service temporarily unavailable.",
                    code="LLM_UNAVAILABLE",
                    detail={"retry_after": retry_after} if retry_after is not None else None,
                ) from exc
            except Exception as exc:
                logger.warning(
                    "llm_stream_unexpected_error",
                    provider=self._provider,
                    model=effective_model,
                    error_type=type(exc).__name__,
                    latency_ms=round((time.monotonic() - start) * 1000, 1),
                )
                raise ServiceUnavailableError(
                    "LLM service temporarily unavailable.",
                    code="LLM_UNAVAILABLE",
                ) from exc
            finally:
                if raw_iter is not None:
                    aclose_fn = getattr(raw_iter, "aclose", None)
                    if callable(aclose_fn):
                        with suppress(Exception):
                            await aclose_fn()

        logger.info(
            "llm_stream_completed",
            provider=self._provider,
            model=effective_model,
            prompt_tokens=last_usage.prompt_tokens,
            completion_tokens=last_usage.completion_tokens,
            total_tokens=last_usage.total_tokens,
            latency_ms=round((time.monotonic() - start) * 1000, 1),
        )

    async def aclose(self) -> None:
        """Close underlying async HTTP clients created by LangChain/OpenAI cleanly."""
        for attr in ("async_client", "http_async_client", "_client"):
            client_obj = getattr(self._client, attr, None)
            aclose = getattr(client_obj, "aclose", None)
            if callable(aclose):
                with suppress(Exception):
                    await aclose()
            else:
                close = getattr(client_obj, "close", None)
                if callable(close):
                    with suppress(Exception):
                        res = close()
                        if asyncio.iscoroutine(res):
                            await res


def _build_real_llm(
    settings: Settings,
    *,
    model: str,
    temperature: float,
    default_max_tokens: int,
    default_timeout_seconds: float,
) -> OpenAILLM:
    if settings.llm_provider == "groq":
        if not settings.groq_api_key.strip():
            raise ServiceUnavailableError(
                "GROQ_API_KEY must be configured when LLM_PROVIDER='groq'.",
                code="LLM_CONFIG_ERROR",
            )
        if not model.strip():
            raise ServiceUnavailableError(
                "GROQ_MODEL must not be empty when LLM_PROVIDER='groq'.",
                code="LLM_CONFIG_ERROR",
            )
        return OpenAILLM(
            api_key=settings.groq_api_key,
            model=model,
            base_url=settings.groq_base_url,
            temperature=temperature,
            default_max_tokens=default_max_tokens,
            default_timeout_seconds=default_timeout_seconds,
            concurrency=settings.llm_concurrency,
            environment=settings.environment,
            allow_unverified_proxy_in_prod=settings.llm_allow_unverified_proxy_in_prod,
            provider_name="groq",
        )

    return OpenAILLM(
        api_key=settings.llm_api_key,
        model=model,
        base_url=settings.llm_base_url,
        temperature=temperature,
        default_max_tokens=default_max_tokens,
        default_timeout_seconds=default_timeout_seconds,
        concurrency=settings.llm_concurrency,
        environment=settings.environment,
        allow_unverified_proxy_in_prod=settings.llm_allow_unverified_proxy_in_prod,
        provider_name="openai",
    )


def build_llm(settings: Settings) -> LLM:
    """Construct the active answer LLM adapter from validated Settings."""
    if settings.llm_provider == "fake":
        if settings.environment == "production":
            raise ServiceUnavailableError(
                "Fake LLM is forbidden in production.",
                code="LLM_CONFIG_ERROR",
            )
        return FakeLLM()

    return _build_real_llm(
        settings,
        model=settings.effective_llm_answer_model,
        temperature=settings.llm_temperature,
        default_max_tokens=settings.llm_max_tokens,
        default_timeout_seconds=settings.llm_timeout_seconds,
    )


def build_rewrite_llm(settings: Settings) -> LLM:
    """Construct the bounded, deterministic query-rewrite LLM adapter from Settings."""
    if settings.llm_provider == "fake":
        if settings.environment == "production":
            raise ServiceUnavailableError(
                "Fake LLM is forbidden in production.",
                code="LLM_CONFIG_ERROR",
            )
        return FakeLLM()

    return _build_real_llm(
        settings,
        model=settings.effective_rewrite_model,
        temperature=0.0,
        default_max_tokens=settings.llm_rewrite_max_tokens,
        default_timeout_seconds=settings.llm_rewrite_timeout_seconds,
    )
