"""Isolated Langfuse 5.3.0 OTEL tracer adapter with defense-in-depth scrubbing (Slice 8.2.1)."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, suppress
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast
from uuid import UUID

from documind.core.logging import get_logger
from documind.observability.base import (
    ALLOWED_TRACE_METADATA_KEYS,
    NOOP_SPAN,
    NOOP_TRACER,
    ObservabilityTracer,
    ObservationLevel,
    ObservationSpan,
    enter_active_trace,
    exit_active_trace,
    sanitize_cost_details,
    sanitize_trace_metadata,
    sanitize_usage_details,
    to_w3c_trace_id,
)

if TYPE_CHECKING:
    from documind.core.settings import Settings

logger = get_logger(__name__)

_LF_METADATA_PREFIX = "langfuse.observation.metadata."
_BLOCKED_ATTR_EXACT = frozenset(
    {
        "input",
        "output",
        "langfuse.observation.input",
        "langfuse.observation.output",
        "langfuse.trace.input",
        "langfuse.trace.output",
        "gen_ai.prompt",
        "gen_ai.completion",
    }
)
_BLOCKED_ATTR_SUBSTRINGS = (
    "gen_ai.prompt.",
    "gen_ai.completion.",
    "http.request.header",
    "http.response.header",
    "password",
    "cookie",
    "authorization",
    "api_key",
    "secret",
    "jwt",
    "raw_answer",
    "search_query",
    "chunk_content",
    "filename",
    "source_url",
    "storage_key",
)


class LangfuseClientProtocol(Protocol):
    """Minimal subset of `langfuse.Langfuse` consumed by `LangfuseTracer`."""

    def start_as_current_observation(self, **kwargs: Any) -> AbstractContextManager[Any]: ...

    def flush(self) -> None: ...

    def shutdown(self) -> None: ...


def documind_mask_data(*, data: Any) -> Any:
    """Redact any unexpected non-allowlisted payloads passed through SDK runtime hooks."""
    if isinstance(data, Mapping):
        return sanitize_trace_metadata(data)
    return None


def documind_mask_otel_spans(*, params: Any) -> Any:
    """Defense-in-depth OTEL batch scrubber removing content, prompts, and non-allowlisted meta.

    Compatible with `langfuse.types.MaskOtelSpansFunction`. Never reads or emits raw payloads.
    """
    from langfuse.types import MaskOtelSpansResult, OtelSpanPatch

    patches: dict[Any, OtelSpanPatch] = {}
    spans = getattr(params, "spans", None)
    if not isinstance(spans, Mapping):
        return None

    for identifier, span_data in spans.items():
        attrs = getattr(span_data, "attributes", None) or {}
        to_delete: list[str] = []
        for attr_key in attrs:
            key_str = str(attr_key)
            lower_key = key_str.lower()
            if lower_key in _BLOCKED_ATTR_EXACT:
                to_delete.append(key_str)
                continue
            if lower_key.startswith(_LF_METADATA_PREFIX):
                meta_name = key_str[len(_LF_METADATA_PREFIX) :]
                if meta_name not in ALLOWED_TRACE_METADATA_KEYS:
                    to_delete.append(key_str)
                continue
            if any(sub in lower_key for sub in _BLOCKED_ATTR_SUBSTRINGS):
                to_delete.append(key_str)
        if to_delete:
            patches[identifier] = OtelSpanPatch(delete_attributes=tuple(to_delete))

    return MaskOtelSpansResult(span_patches=patches) if patches else None


class _LangfuseSpanAdapter:
    """Fault-isolated wrapper around a Langfuse observation span/generation."""

    def __init__(self, inner: Any, *, is_generation: bool = False) -> None:
        self._inner = inner
        self._is_generation = is_generation

    def update(
        self,
        *,
        metadata: Mapping[str, Any] | None = None,
        level: ObservationLevel | None = None,
        status_message: str | None = None,
        model: str | None = None,
        usage_details: Mapping[str, Any] | None = None,
        cost_details: Mapping[str, float] | None = None,
    ) -> None:
        kwargs: dict[str, Any] = {}
        clean_meta = sanitize_trace_metadata(metadata)
        if clean_meta:
            kwargs["metadata"] = clean_meta
        if level is not None:
            kwargs["level"] = level
        if status_message is not None:
            kwargs["status_message"] = str(status_message)[:256]
        if self._is_generation:
            if model is not None:
                kwargs["model"] = str(model)[:128]
            clean_usage = sanitize_usage_details(usage_details)
            if clean_usage is not None:
                kwargs["usage_details"] = clean_usage
            if cost_details is not None:
                raw_total = cost_details.get("total")
                clean_cost = sanitize_cost_details(raw_total)
                if clean_cost is not None:
                    kwargs["cost_details"] = clean_cost
        if not kwargs:
            return
        try:
            self._inner.update(**kwargs)
        except Exception as exc:
            logger.warning("langfuse_span_update_failed", error_type=type(exc).__name__)

    def end(self) -> None:
        try:
            end_fn = getattr(self._inner, "end", None)
            if callable(end_fn):
                end_fn()
        except Exception as exc:
            logger.warning("langfuse_span_end_failed", error_type=type(exc).__name__)


class LangfuseTracer:
    """Fault-isolated Langfuse tracer using an isolated OTEL TracerProvider per instance."""

    def __init__(
        self,
        *,
        client: LangfuseClientProtocol,
        flush_timeout_seconds: float = 2.0,
        public_key: str | None = None,
    ) -> None:
        self._client = client
        self._flush_timeout_seconds = max(0.1, float(flush_timeout_seconds))
        self._public_key = public_key.strip() if public_key else None
        self._closed = False

    @property
    def enabled(self) -> bool:
        return not self._closed

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        span_exporter: Any = None,
        tracer_provider: Any = None,
        httpx_client: Any = None,
    ) -> LangfuseTracer:
        """Construct an isolated Langfuse client bound strictly to Settings."""
        from langfuse import Langfuse
        from opentelemetry.sdk.trace import TracerProvider

        isolated_tp = tracer_provider if tracer_provider is not None else TracerProvider()
        client_kwargs: dict[str, Any] = {
            "public_key": settings.langfuse_public_key,
            "secret_key": settings.langfuse_secret_key,
            "base_url": settings.effective_langfuse_base_url,
            "environment": settings.environment,
            "tracing_enabled": True,
            "sample_rate": settings.langfuse_sample_rate,
            "mask": documind_mask_data,
            "mask_otel_spans": documind_mask_otel_spans,
            "tracer_provider": isolated_tp,
        }
        if span_exporter is not None:
            client_kwargs["span_exporter"] = span_exporter
        if httpx_client is not None:
            client_kwargs["httpx_client"] = httpx_client

        client = Langfuse(**client_kwargs)
        return cls(
            client=cast(LangfuseClientProtocol, client),
            flush_timeout_seconds=settings.langfuse_flush_timeout_seconds,
            public_key=settings.langfuse_public_key,
        )

    @contextmanager
    def _enter_observation(
        self,
        factory: Callable[[], AbstractContextManager[Any]],
        *,
        is_generation: bool = False,
        marks_trace: bool = False,
    ) -> Iterator[ObservationSpan]:
        if self._closed:
            yield NOOP_SPAN
            return

        cm: AbstractContextManager[Any] | None = None
        span: Any = None
        try:
            cm = factory()
            span = cm.__enter__()
        except Exception as exc:
            logger.warning("langfuse_observation_start_failed", error_type=type(exc).__name__)
            yield NOOP_SPAN
            return

        wrapped: ObservationSpan = _LangfuseSpanAdapter(span, is_generation=is_generation)
        trace_token = enter_active_trace() if marks_trace else None
        try:
            yield wrapped
        finally:
            if trace_token is not None:
                exit_active_trace(trace_token)
            try:
                # Never forward raw exception objects to OTEL __exit__; OTEL's default
                # record_exception=True attaches unsanitized exception.message/stacktrace events.
                # Callers already record sanitized error_code/error_type via span.update().
                cm.__exit__(None, None, None)
            except Exception as exc:
                logger.warning("langfuse_observation_exit_failed", error_type=type(exc).__name__)

    def start_trace(
        self,
        *,
        name: str,
        trace_id: str | UUID,
        metadata: Mapping[str, Any] | None = None,
        version: str | None = None,
    ) -> AbstractContextManager[ObservationSpan]:
        """Start a root Langfuse span deterministically bound to `UUID(trace_id).hex`."""
        try:
            w3c_trace_id = to_w3c_trace_id(trace_id)
        except Exception as exc:
            logger.warning("langfuse_invalid_trace_id", error_type=type(exc).__name__)
            return self._enter_observation(
                lambda: self._noop_cm_raiser(),  # handled cleanly without exporting
            )

        raw_meta = dict(metadata) if metadata else {}
        raw_meta.setdefault("documind_trace_id", str(UUID(w3c_trace_id)))
        clean_meta = sanitize_trace_metadata(raw_meta)

        def _create() -> AbstractContextManager[Any]:
            return self._client.start_as_current_observation(
                name=name,
                as_type="span",
                trace_context={"trace_id": w3c_trace_id},
                metadata=clean_meta or None,
                version=version,
            )

        return self._enter_observation(_create, is_generation=False, marks_trace=True)

    def start_span(
        self,
        *,
        name: str,
        metadata: Mapping[str, Any] | None = None,
        level: ObservationLevel | None = None,
    ) -> AbstractContextManager[ObservationSpan]:
        """Start a nested sanitized span under the current trace context."""
        clean_meta = sanitize_trace_metadata(metadata)

        def _create() -> AbstractContextManager[Any]:
            kwargs: dict[str, Any] = {
                "name": name,
                "as_type": "span",
                "metadata": clean_meta or None,
            }
            if level is not None:
                kwargs["level"] = level
            return self._client.start_as_current_observation(**kwargs)

        return self._enter_observation(_create, is_generation=False, marks_trace=True)

    def start_generation(
        self,
        *,
        name: str,
        model: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        usage_details: Mapping[str, Any] | None = None,
        cost_details: Mapping[str, float] | None = None,
    ) -> AbstractContextManager[ObservationSpan]:
        """Start a nested generation observation with sanitized metadata and usage/cost."""
        clean_meta = sanitize_trace_metadata(metadata)
        clean_usage = sanitize_usage_details(usage_details)
        raw_cost = cost_details.get("total") if cost_details is not None else None
        clean_cost = sanitize_cost_details(raw_cost)

        def _create() -> AbstractContextManager[Any]:
            kwargs: dict[str, Any] = {
                "name": name,
                "as_type": "generation",
                "metadata": clean_meta or None,
            }
            if model is not None:
                kwargs["model"] = str(model)[:128]
            if clean_usage is not None:
                kwargs["usage_details"] = clean_usage
            if clean_cost is not None:
                kwargs["cost_details"] = clean_cost
            return self._client.start_as_current_observation(**kwargs)

        return self._enter_observation(_create, is_generation=True)

    def record_score(
        self,
        *,
        name: str,
        value: float | str,
        trace_id: str | UUID,
        score_id: str | None = None,
        data_type: Literal["NUMERIC", "CATEGORICAL"] = "NUMERIC",
        timestamp: datetime | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Enqueue a sanitized score without transmitting comments or failing callers."""
        if self._closed:
            return

        create_fn = getattr(self._client, "create_score", None)
        if not callable(create_fn):
            return

        try:
            w3c_trace_id = to_w3c_trace_id(trace_id)
        except Exception as exc:
            logger.warning("langfuse_score_invalid_trace_id", error_type=type(exc).__name__)
            return

        clean_name = str(name).strip()[:128]
        if not clean_name:
            return

        typed_value: float | str
        if data_type == "NUMERIC":
            if isinstance(value, bool):
                logger.warning("langfuse_score_invalid_value", data_type=data_type)
                return
            try:
                num_val = float(value)
            except (TypeError, ValueError):
                logger.warning("langfuse_score_invalid_value", data_type=data_type)
                return
            if not math.isfinite(num_val):
                logger.warning("langfuse_score_invalid_value", data_type=data_type)
                return
            typed_value = num_val
        elif data_type == "CATEGORICAL":
            cat_val = str(value).strip()[:64]
            if not cat_val:
                logger.warning("langfuse_score_invalid_value", data_type=data_type)
                return
            typed_value = cat_val
        else:
            logger.warning("langfuse_score_invalid_data_type")
            return

        normalized_ts: datetime | None = None
        if timestamp is not None:
            normalized_ts = (
                timestamp if timestamp.tzinfo is not None else timestamp.replace(tzinfo=UTC)
            )

        clean_score_id = str(score_id).strip()[:128] if score_id is not None else None
        if clean_score_id == "":
            clean_score_id = None

        clean_meta = sanitize_trace_metadata(metadata)
        kwargs: dict[str, Any] = {
            "name": clean_name,
            "value": typed_value,
            "trace_id": w3c_trace_id,
            "data_type": data_type,
        }
        if clean_score_id is not None:
            kwargs["score_id"] = clean_score_id
        if normalized_ts is not None:
            kwargs["timestamp"] = normalized_ts
        if clean_meta:
            kwargs["metadata"] = clean_meta

        try:
            create_fn(**kwargs)
        except Exception as exc:
            logger.warning("langfuse_score_record_failed", error_type=type(exc).__name__)

    async def delete_score(
        self,
        *,
        score_id: str,
        flush_first: bool = True,
    ) -> bool:
        """Best-effort bounded deletion of a diagnostic score via Langfuse REST API.

        Langfuse ingestion is asynchronous (`flush()` guarantees delivery, not read/delete
        visibility, which typically lags 15-30s). Immediate deletion after score creation can
        still return 404 or encounter transient transport failures; callers must rely on
        PostgreSQL as the authoritative record and pair with categorical status invalidation.
        """
        if self._closed:
            return False

        clean_id = str(score_id).strip()[:128]
        if not clean_id:
            return False

        api_client = getattr(self._client, "api", None)
        sync_scores = getattr(api_client, "scores", None)
        sync_delete = getattr(sync_scores, "delete", None)

        async_api_client = getattr(self._client, "async_api", None)
        async_scores = getattr(async_api_client, "scores", None)
        async_delete = getattr(async_scores, "delete", None)

        if not callable(sync_delete) and not callable(async_delete):
            return False

        try:
            if callable(sync_delete):

                def _flush_and_delete() -> None:
                    if flush_first:
                        try:
                            self._client.flush()
                        except Exception as flush_exc:
                            logger.warning(
                                "langfuse_score_flush_failed",
                                error_type=type(flush_exc).__name__,
                            )
                    sync_delete(clean_id)

                await asyncio.wait_for(
                    asyncio.to_thread(_flush_and_delete),
                    timeout=self._flush_timeout_seconds,
                )
                return True

            if flush_first:
                try:
                    await asyncio.wait_for(
                        asyncio.to_thread(self._client.flush),
                        timeout=self._flush_timeout_seconds,
                    )
                except TimeoutError:
                    logger.warning(
                        "langfuse_score_flush_timeout",
                        timeout_seconds=self._flush_timeout_seconds,
                    )
                except Exception as flush_exc:
                    logger.warning(
                        "langfuse_score_flush_failed",
                        error_type=type(flush_exc).__name__,
                    )

            assert callable(async_delete)
            await asyncio.wait_for(
                async_delete(clean_id),
                timeout=self._flush_timeout_seconds,
            )
            return True
        except TimeoutError:
            logger.warning(
                "langfuse_score_delete_timeout",
                timeout_seconds=self._flush_timeout_seconds,
            )
            return False
        except Exception as exc:
            status_code = getattr(exc, "status_code", None)
            if isinstance(status_code, int):
                logger.warning(
                    "langfuse_score_delete_failed",
                    error_type=type(exc).__name__,
                    status_code=status_code,
                )
            else:
                logger.warning("langfuse_score_delete_failed", error_type=type(exc).__name__)
            return False

    @staticmethod
    def _noop_cm_raiser() -> AbstractContextManager[Any]:
        raise ValueError("Invalid trace_id supplied to start_trace")

    async def aclose(self) -> None:
        """Flush buffered spans and shut down the Langfuse client within a strict timeout."""
        if self._closed:
            return
        self._closed = True

        def _flush_and_shutdown() -> None:
            self._client.flush()
            self._client.shutdown()
            # langfuse==5.3.0 (>=5.0.0,<6.0.0) caches LangfuseResourceManager globally by
            # public_key in LangfuseResourceManager._instances. Public Langfuse.shutdown() stops
            # consumer threads and sets _shutdown=True without clearing _instances (no public reset
            # API exists in langfuse.__all__). Evicting only our matching shut-down entry under
            # _lock prevents later lifecycles with the same public_key from reusing a dead client.
            with suppress(Exception):
                from langfuse._client.resource_manager import LangfuseResourceManager

                resources = getattr(self._client, "_resources", None)
                if resources is not None and self._public_key:
                    with LangfuseResourceManager._lock:
                        if LangfuseResourceManager._instances.get(self._public_key) is resources:
                            LangfuseResourceManager._instances.pop(self._public_key, None)

        try:
            await asyncio.wait_for(
                asyncio.to_thread(_flush_and_shutdown),
                timeout=self._flush_timeout_seconds,
            )
        except TimeoutError:
            logger.warning(
                "langfuse_shutdown_timeout",
                timeout_seconds=self._flush_timeout_seconds,
            )
        except Exception as exc:
            logger.warning("langfuse_shutdown_failed", error_type=type(exc).__name__)


def build_tracer(settings: Settings) -> ObservabilityTracer:
    """Build the configured tracer (`NoOpTracer` unless Langfuse is explicitly enabled)."""
    if not settings.langfuse_is_active:
        return NOOP_TRACER
    try:
        tracer = LangfuseTracer.from_settings(settings)
        logger.info(
            "langfuse_tracer_enabled",
            environment=settings.environment,
            sample_rate=settings.langfuse_sample_rate,
            trace_ingestion=settings.langfuse_trace_ingestion,
        )
        return tracer
    except Exception as exc:
        logger.warning("langfuse_init_failed", error_type=type(exc).__name__)
        return NOOP_TRACER


def build_ingestion_tracer(settings: Settings) -> ObservabilityTracer:
    """Build the worker ingestion tracer (`NoOpTracer` unless ingestion tracing is enabled)."""
    if not settings.langfuse_ingestion_is_active:
        return NOOP_TRACER
    return build_tracer(settings)
