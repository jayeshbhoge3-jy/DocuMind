"""Unit tests for Slice 8.1 telemetry helpers, SSE meta schema, and HTTP/500 logging."""

from __future__ import annotations

import hashlib
import logging
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

from documind.api.app import create_app
from documind.api.schemas import StreamMetaEvent
from documind.core.logging import setup_logging
from documind.core.settings import Settings
from documind.core.telemetry import (
    build_pipeline_version,
    compute_question_hmac,
    estimate_llm_cost_usd,
    estimate_turn_llm_cost_usd,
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


def test_build_pipeline_version_deterministic_and_sensitive_to_knobs() -> None:
    s1 = _make_settings()
    s2 = _make_settings()
    v1 = build_pipeline_version(s1, prompt_version="rag-v1")
    v2 = build_pipeline_version(s2, prompt_version="rag-v1")
    assert v1 == v2
    assert "chunk=rc-512-64-v1" in v1
    assert "emb=fake:text-embedding-3-small:v1" in v1
    assert "rerank=fake:Xenova/ms-marco-MiniLM-L-6-v2" in v1
    assert "k=30/30/40/30/8" in v1
    assert "min=none" in v1
    assert "prompt=rag-v1" in v1
    assert "llm=fake:gpt-4o-mini" in v1

    mutations = [
        {"chunk_size": 256},
        {"chunk_overlap": 32},
        {"embedding_provider": "openai", "embedding_api_key": "k"},
        {"embedding_model": "text-embedding-3-large"},
        {"reranker_provider": "fastembed"},
        {"reranker_model": "BAAI/bge-reranker-base"},
        {"dense_k": 20},
        {"bm25_k": 15},
        {"fused_k": 25},
        {"context_k": 4},
        {"rerank_min_score": -1.5},
        {"llm_provider": "groq", "groq_api_key": "g", "groq_model": "openai/gpt-oss-120b"},
        {"llm_rewrite_enabled": False},
        {"llm_rewrite_model": "gpt-4o"},
    ]
    for patch_kwargs in mutations:
        mutated = build_pipeline_version(_make_settings(**patch_kwargs), prompt_version="rag-v1")
        assert mutated != v1, f"Expected version change for {patch_kwargs}"

    assert build_pipeline_version(s1, prompt_version="rag-v2") != v1


def test_question_hmac_keyed_and_omitted_for_weak_secrets() -> None:
    strong_a = _make_settings(jwt_secret="xK8!mP4$qL7@zW1^nR5&vT3*cY6#bN9J")
    strong_b = _make_settings(jwt_secret="Z9$mQ2@pL5!xW8#kR4^nT7&vB3*cF6hY")
    weak_placeholder = _make_settings(
        jwt_secret="change-me-in-production-use-a-32-byte-random-string"
    )
    short_secret = _make_settings(jwt_secret="short-16-char-pw")

    question = "What is the vacation carryover limit?"
    h1 = compute_question_hmac(question, strong_a)
    h2 = compute_question_hmac(question, strong_a)
    h_other_key = compute_question_hmac(question, strong_b)
    plain_sha = hashlib.sha256(question.encode("utf-8")).hexdigest()[:16]

    assert h1 is not None
    assert len(h1) == 16
    assert h1 == h2
    assert h1 != plain_sha
    assert h1 != h_other_key
    assert strong_a.jwt_secret not in h1

    assert compute_question_hmac(question, weak_placeholder) is None
    assert compute_question_hmac(question, short_secret) is None


def test_estimate_llm_cost_usd_strictly_requires_explicit_pricing() -> None:
    assert (
        estimate_llm_cost_usd(
            prompt_tokens=100,
            completion_tokens=50,
            input_cost_per_1m=None,
            output_cost_per_1m=None,
        )
        is None
    )
    s_default = _make_settings(llm_provider="groq", groq_api_key="g")
    assert (
        estimate_turn_llm_cost_usd(
            s_default,
            prompt_tokens=1000,
            completion_tokens=500,
            rewrite_prompt_tokens=200,
            rewrite_completion_tokens=20,
        )
        is None
    )

    s_priced = _make_settings(
        llm_input_cost_per_1m_tokens=1.5,
        llm_output_cost_per_1m_tokens=6.0,
        llm_rewrite_input_cost_per_1m_tokens=0.25,
        llm_rewrite_output_cost_per_1m_tokens=1.0,
    )
    total = estimate_turn_llm_cost_usd(
        s_priced,
        prompt_tokens=1000,
        completion_tokens=500,
        rewrite_prompt_tokens=200,
        rewrite_completion_tokens=20,
    )
    # Answer: (1000*1.5 + 500*6.0)/1e6 = 0.0045; Rewrite: (200*0.25 + 20*1.0)/1e6 = 0.00007
    assert total == pytest.approx(0.00457)


def test_stream_meta_event_schema_and_legacy_compatibility() -> None:
    ev = StreamMetaEvent(request_id="req-123", mode="stream", trace_id="trace-abc")
    dumped = ev.model_dump(mode="json")
    assert dumped == {"request_id": "req-123", "mode": "stream", "trace_id": "trace-abc"}

    legacy = StreamMetaEvent.model_validate({"request_id": "req-old", "mode": "stream"})
    assert legacy.trace_id is None


async def test_http_access_summary_and_unhandled_500_redaction(
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    setup_logging(log_level="INFO", json_output=False)
    root_logger = logging.getLogger()
    if caplog.handler not in root_logger.handlers:
        root_logger.addHandler(caplog.handler)

    app = create_app()
    secret_dsn = "postgresql://admin:UltraSecretPass99@internal-db:5432/prod"

    @app.get("/api/v1/_test/items/{item_id}")
    async def _ok_route(item_id: str) -> dict[str, str]:
        return {"item_id": item_id}

    @app.get("/api/v1/_test/boom")
    async def _boom_route() -> None:
        raise RuntimeError(f"Connection failed for {secret_dsn}")

    with caplog.at_level(logging.INFO):
        async with AsyncClient(
            transport=ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:
            ok_resp = await client.get(
                "/api/v1/_test/items/item-42?token=query-secret-val",
                headers={"X-Request-ID": "req-access-1"},
            )
            assert ok_resp.status_code == 200

            err_resp = await client.get(
                "/api/v1/_test/boom",
                headers={"X-Request-ID": "req-boom-1"},
            )
            assert err_resp.status_code == 500
            err_body = err_resp.json()
            assert err_body["error"]["code"] == "INTERNAL"
            assert err_body["error"]["request_id"] == "req-boom-1"
            assert secret_dsn not in err_resp.text

    combined = f"{caplog.text}\n{capsys.readouterr().out}"
    assert "http_request_completed" in combined
    assert "/api/v1/_test/items/{item_id}" in combined
    assert "req-access-1" in combined
    assert "unhandled_server_exception" in combined
    assert "RuntimeError" in combined
    assert "req-boom-1" in combined
    assert secret_dsn not in combined
    assert "query-secret-val" not in combined
