"""Unit tests for Slice 8.2.1 observability foundation, privacy masking, and fault isolation."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any
from uuid import UUID, uuid4

import pytest
from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from documind.core.logging import setup_logging
from documind.core.settings import Settings
from documind.observability import (
    NOOP_SPAN,
    NOOP_TRACER,
    LangfuseTracer,
    ObservabilityTracer,
    build_tracer,
    documind_mask_otel_spans,
    sanitize_cost_details,
    sanitize_trace_metadata,
    sanitize_usage_details,
    to_w3c_trace_id,
)


def _make_settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "_env_file": None,
        "database_url": "postgresql+asyncpg://u:p@localhost:5433/db",
        "jwt_secret": "a9B2#xK8!mP4$qL7@zW1^nR5&vT3*cY6",
        "embedding_provider": "fake",
        "llm_provider": "fake",
        "reranker_provider": "fake",
    }
    base.update(overrides)
    return Settings(**base)


async def test_noop_tracer_default_and_init_failure_fallback(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    setup_logging(log_level="INFO", json_output=False)
    root_logger = logging.getLogger()
    if caplog.handler not in root_logger.handlers:
        root_logger.addHandler(caplog.handler)

    disabled_settings = _make_settings(
        langfuse_enabled=False,
        langfuse_public_key="pk-lf-unused",
        langfuse_secret_key="sk-lf-unused",
    )

    def _forbid_sdk(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Langfuse SDK must not be initialized when disabled")

    monkeypatch.setattr(LangfuseTracer, "from_settings", classmethod(_forbid_sdk))
    tracer = build_tracer(disabled_settings)
    assert tracer is NOOP_TRACER
    assert isinstance(tracer, ObservabilityTracer)
    assert tracer.enabled is False

    with tracer.start_trace(name="rag.chat", trace_id=uuid4()) as root:
        assert root is NOOP_SPAN
        with tracer.start_span(name="rag.retrieval") as child:
            child.update(metadata={"dense_ms": 1.2})
        with tracer.start_generation(name="rag.generation", model="fake") as gen:
            gen.update(usage_details={"input": 10, "output": 5})
    await tracer.aclose()

    # Enabled config whose SDK init fails degrades safely to NOOP_TRACER without secrets in logs
    secret_val = "sk-lf-canary-secret-never-log"
    enabled_settings = _make_settings(
        langfuse_enabled=True,
        langfuse_public_key="pk-lf-canary",
        langfuse_secret_key=secret_val,
    )

    def _boom_sdk(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError(f"bad credentials {secret_val}")

    monkeypatch.setattr(LangfuseTracer, "from_settings", classmethod(_boom_sdk))
    with caplog.at_level(logging.WARNING):
        fallback = build_tracer(enabled_settings)
    assert fallback is NOOP_TRACER
    combined = f"{caplog.text}\n{capsys.readouterr().out}"
    assert "langfuse_init_failed" in combined
    assert "RuntimeError" in combined
    assert secret_val not in combined


def test_w3c_trace_id_and_strict_metadata_sanitization() -> None:
    raw_uuid = UUID("12345678-90ab-cdef-1234-567890abcdef")
    assert to_w3c_trace_id(str(raw_uuid)) == "1234567890abcdef1234567890abcdef"
    assert to_w3c_trace_id(raw_uuid) == "1234567890abcdef1234567890abcdef"
    with pytest.raises(ValueError):
        to_w3c_trace_id("   ")
    with pytest.raises(ValueError):
        to_w3c_trace_id("not-a-uuid")

    dirty = {
        "documind_trace_id": str(raw_uuid),
        "pipeline_version": "chunk=rc-512-64-v1",
        "question_len": 42,
        "question_hmac": "deadbeef00112233",
        "top_rerank_score": -2.4,
        "bad_nan": float("nan"),
        "rerank_min_score": float("inf"),
        "warnings": ["w1", "w2"],
        "question": "CANARY_RAW_QUESTION",
        "search_query": "CANARY_REWRITTEN_QUERY",
        "filename": "CANARY_SECRET_DOC.pdf",
        "answer": "CANARY_LLM_ANSWER",
        "raw_answer": "CANARY_RAW_ANSWER",
        "messages": [{"role": "user", "content": "CANARY_PROMPT"}],
        "chunk_content": "CANARY_CHUNK",
        "api_key": "CANARY_API_KEY",
        "cookie": "CANARY_COOKIE",
        "extra_nested": {"raw": "CANARY_NESTED"},
    }
    clean = sanitize_trace_metadata(dirty)
    assert set(clean.keys()) == {
        "documind_trace_id",
        "pipeline_version",
        "question_len",
        "question_hmac",
        "top_rerank_score",
        "warnings",
    }
    serialized = str(clean)
    assert "CANARY_" not in serialized

    assert sanitize_usage_details({"prompt_tokens": 120, "completion_tokens": 30, "bad": -1}) == {
        "input": 120,
        "output": 30,
    }
    assert sanitize_usage_details({"input": True}) is None
    assert sanitize_cost_details(0.0045) == {"total": 0.0045}
    assert sanitize_cost_details(-1.0) is None
    assert sanitize_cost_details(float("nan")) is None


def test_documind_mask_otel_spans_deletes_sensitive_and_non_allowlisted_attributes() -> None:
    @dataclass(frozen=True)
    class _FakeSpanData:
        attributes: dict[str, Any]

    @dataclass(frozen=True)
    class _FakeParams:
        spans: dict[str, _FakeSpanData]

    params = _FakeParams(
        spans={
            "s1": _FakeSpanData(
                attributes={
                    "langfuse.observation.type": "generation",
                    "langfuse.observation.input": "CANARY_PROMPT_INPUT",
                    "langfuse.observation.output": "CANARY_LLM_OUTPUT",
                    "gen_ai.prompt.0.content": "CANARY_SYSTEM_PROMPT",
                    "http.request.header.authorization": "Bearer CANARY_JWT",
                    "langfuse.observation.metadata.filename": '"secret-hr.pdf"',
                    "langfuse.observation.metadata.question": '"CANARY_QUESTION"',
                    "langfuse.observation.metadata.pipeline_version": '"chunk=rc-512-64-v1"',
                    "langfuse.observation.metadata.prompt_tokens": 75,
                }
            ),
            "s2": _FakeSpanData(
                attributes={
                    "langfuse.observation.type": "span",
                    "langfuse.observation.metadata.dense_ms": 4.2,
                }
            ),
        }
    )
    res = documind_mask_otel_spans(params=params)
    assert res is not None
    assert "s1" in res.span_patches
    assert "s2" not in res.span_patches
    deleted = set(res.span_patches["s1"].delete_attributes)
    assert deleted == {
        "langfuse.observation.input",
        "langfuse.observation.output",
        "gen_ai.prompt.0.content",
        "http.request.header.authorization",
        "langfuse.observation.metadata.filename",
        "langfuse.observation.metadata.question",
    }


async def test_langfuse_tracer_isolated_inmem_trace_privacy_and_concurrency() -> None:
    global_before = otel_trace.get_tracer_provider()
    exporter = InMemorySpanExporter()
    isolated_tp = TracerProvider()
    settings = _make_settings(
        langfuse_enabled=True,
        langfuse_public_key="pk-lf-test-inmem",
        langfuse_secret_key="sk-lf-test-inmem",
    )
    tracer = LangfuseTracer.from_settings(
        settings,
        span_exporter=exporter,
        tracer_provider=isolated_tp,
    )
    assert tracer.enabled is True
    assert otel_trace.get_tracer_provider() is global_before  # zero global TracerProvider pollution

    canary_question = "CANARY_SECRET_QUESTION_TEXT"
    canary_chunk = "CANARY_SECRET_CHUNK_BODY"
    canary_filename = "CANARY_CONFIDENTIAL.docx"
    canary_answer = "CANARY_SECRET_ANSWER_BODY"

    async def _run_one(doc_trace_id: str, idx: int) -> None:
        with tracer.start_trace(
            name="rag.chat.stream",
            trace_id=doc_trace_id,
            version="chunk=rc-512-64-v1",
            metadata={
                "request_id": f"req-{idx}",
                "question_len": len(canary_question),
                "question_hmac": f"hmac-{idx}",
                "question": canary_question,
                "filename": canary_filename,
            },
        ):
            with tracer.start_span(
                name="rag.retrieval",
                metadata={
                    "dense_ms": 3.5 + idx,
                    "bm25_ms": 1.5,
                    "chunk_content": canary_chunk,
                },
            ) as span:
                span.update(metadata={"top_rerank_score": -1.25, "answer": canary_answer})
            with tracer.start_generation(
                name="rag.generation",
                model="openai/gpt-oss-120b",
                metadata={"ttft_ms": 12.0, "prompt": canary_question},
                usage_details={"prompt_tokens": 50 + idx, "completion_tokens": 10},
                cost_details={"total": 0.00012},
            ) as gen:
                gen.update(metadata={"status": "completed"})

    t1 = "11111111-1111-4111-8111-111111111111"
    t2 = "22222222-2222-4222-8222-222222222222"
    await asyncio.gather(_run_one(t1, 1), _run_one(t2, 2))
    await tracer.aclose()
    assert tracer.enabled is False

    spans = exporter.get_finished_spans()
    assert len(spans) == 6

    w3c_t1 = UUID(t1).hex
    w3c_t2 = UUID(t2).hex
    t1_spans = [s for s in spans if format(s.context.trace_id, "032x") == w3c_t1]
    t2_spans = [s for s in spans if format(s.context.trace_id, "032x") == w3c_t2]
    assert len(t1_spans) == 3
    assert len(t2_spans) == 3

    for sp in spans:
        attrs = dict(sp.attributes or {})
        assert "langfuse.observation.input" not in attrs
        assert "langfuse.observation.output" not in attrs
        serialized_attrs = str(attrs)
        assert canary_question not in serialized_attrs
        assert canary_chunk not in serialized_attrs
        assert canary_filename not in serialized_attrs
        assert canary_answer not in serialized_attrs

    root_t1 = next(s for s in t1_spans if s.name == "rag.chat.stream")
    assert root_t1.attributes is not None
    assert t1 in str(root_t1.attributes.get("langfuse.observation.metadata.documind_trace_id"))
    assert "req-1" in str(root_t1.attributes.get("langfuse.observation.metadata.request_id"))
    ret_t1 = next(s for s in t1_spans if s.name == "rag.retrieval")
    gen_t1 = next(s for s in t1_spans if s.name == "rag.generation")
    assert ret_t1.attributes is not None
    assert float(ret_t1.attributes["langfuse.observation.metadata.dense_ms"]) == 4.5
    assert float(ret_t1.attributes["langfuse.observation.metadata.top_rerank_score"]) == -1.25
    assert gen_t1.attributes is not None
    assert gen_t1.attributes.get("langfuse.observation.model.name") == "openai/gpt-oss-120b"
    assert "51" in str(gen_t1.attributes.get("langfuse.observation.usage_details"))
    assert ret_t1.parent is not None and ret_t1.parent.span_id == root_t1.context.span_id
    assert gen_t1.parent is not None and gen_t1.parent.span_id == root_t1.context.span_id


async def test_langfuse_tracer_error_isolation_and_bounded_shutdown() -> None:
    class _BrokenEnterClient:
        def start_as_current_observation(self, **_kwargs: Any) -> Any:
            raise RuntimeError("sdk down")

        def flush(self) -> None:
            raise RuntimeError("flush failed")

        def shutdown(self) -> None:
            raise RuntimeError("shutdown failed")

    broken_tracer = LangfuseTracer(client=_BrokenEnterClient(), flush_timeout_seconds=0.2)
    with broken_tracer.start_trace(name="rag.chat", trace_id=uuid4()) as span:
        assert span is NOOP_SPAN
        span.update(metadata={"dense_ms": 1.0})
    await broken_tracer.aclose()
    await broken_tracer.aclose()  # idempotent second close

    # Exit failure inside observation never masks genuine application exception
    class _SpanFailUpdate:
        def update(self, **_kwargs: Any) -> None:
            raise RuntimeError("update error")

        def end(self) -> None:
            raise RuntimeError("end error")

    class _BrokenExitClient:
        @contextmanager
        def start_as_current_observation(self, **_kwargs: Any) -> Iterator[Any]:
            try:
                yield _SpanFailUpdate()
            finally:
                raise RuntimeError("exit error")

        def flush(self) -> None:
            time.sleep(0.5)

        def shutdown(self) -> None:
            return None

    exit_tracer = LangfuseTracer(client=_BrokenExitClient(), flush_timeout_seconds=0.1)
    with exit_tracer.start_trace(name="rag.chat", trace_id=uuid4()) as ok_span:
        ok_span.update(metadata={"dense_ms": 2.0})
        ok_span.end()

    with (
        pytest.raises(ValueError, match="real_domain_error"),
        exit_tracer.start_trace(name="rag.chat", trace_id=uuid4()),
    ):
        raise ValueError("real_domain_error")

    # Shutdown honors bounded flush timeout without hanging
    started = time.perf_counter()
    await exit_tracer.aclose()
    assert (time.perf_counter() - started) < 1.0


async def test_langfuse_tracer_consecutive_lifecycles_with_same_public_key_export_spans() -> None:
    """Verify closing and recreating LangfuseTracer with the same public_key exports cleanly."""
    shared_pk = "pk-lf-reuse-lifecycle-same"
    settings = _make_settings(
        langfuse_enabled=True,
        langfuse_public_key=shared_pk,
        langfuse_secret_key="sk-lf-reuse-lifecycle-same",
    )

    exp1 = InMemorySpanExporter()
    t1 = LangfuseTracer.from_settings(
        settings, span_exporter=exp1, tracer_provider=TracerProvider()
    )
    tid1 = "aaaaaaaa-0000-4000-8000-000000000001"
    with t1.start_trace(name="lifecycle.run1", trace_id=tid1):
        pass
    await t1.aclose()
    assert len(exp1.get_finished_spans()) == 1

    # Second lifecycle using exact same public_key must NOT inherit shut-down ResourceManager
    exp2 = InMemorySpanExporter()
    t2 = LangfuseTracer.from_settings(
        settings, span_exporter=exp2, tracer_provider=TracerProvider()
    )
    tid2 = "bbbbbbbb-0000-4000-8000-000000000002"
    with t2.start_trace(name="lifecycle.run2", trace_id=tid2):
        pass
    await t2.aclose()
    spans2 = exp2.get_finished_spans()
    assert len(spans2) == 1
    assert spans2[0].name == "lifecycle.run2"
    assert format(spans2[0].context.trace_id, "032x") == UUID(tid2).hex
