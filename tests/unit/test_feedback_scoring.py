"""Focused unit tests for Slice 8.3.5 Langfuse numeric feedback scoring and withdrawal."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import httpx
import pytest
from fastapi import FastAPI
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from starlette.requests import Request

from documind.api.chat import get_feedback_service
from documind.core.logging import setup_logging
from documind.core.settings import Settings
from documind.domain.models import (
    DeletedFeedbackDTO,
    FeedbackDTO,
    FeedbackRating,
    FeedbackSubmissionDTO,
)
from documind.observability import NOOP_TRACER, LangfuseTracer, ObservabilityTracer, to_w3c_trace_id
from documind.services.feedback_service import (
    FEEDBACK_SCORE_NAME,
    FEEDBACK_STATUS_SCORE_NAME,
    FeedbackService,
)

WS_ID = UUID("11111111-1111-4111-8111-111111111111")
USER_ID = UUID("22222222-2222-4222-8222-222222222222")
CONV_ID = UUID("33333333-3333-4333-8333-333333333333")
MSG_ID = UUID("44444444-4444-4444-8444-444444444444")
FB_ID = UUID("55555555-5555-4555-8555-555555555555")
TRACE_UUID = "99999999-9999-4999-8999-999999999999"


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


class _InMemoryRepo:
    """Authoritative PG substitute preserving row id & created_at across updates."""

    def __init__(self, *, trace_id: str | None = TRACE_UUID) -> None:
        self.trace_id = trace_id
        self.row: FeedbackDTO | None = None

    async def upsert_feedback(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        message_id: UUID,
        rating: FeedbackRating,
        reason: str | None = None,
    ) -> FeedbackSubmissionDTO:
        _ = (workspace_id, user_id)
        if self.row is None:
            self.row = FeedbackDTO(
                id=FB_ID,
                message_id=message_id,
                rating=rating,
                reason=reason,
                created_at=datetime(2026, 12, 10, 18, 0, 0, tzinfo=UTC),
            )
        else:
            self.row = FeedbackDTO(
                id=self.row.id,
                message_id=self.row.message_id,
                rating=rating,
                reason=reason,
                created_at=self.row.created_at,
            )
        return FeedbackSubmissionDTO(
            feedback=self.row,
            conversation_id=CONV_ID,
            trace_id=self.trace_id,
        )

    async def delete_feedback(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        message_id: UUID,
    ) -> DeletedFeedbackDTO | None:
        _ = (workspace_id, user_id, message_id)
        if self.row is None:
            return None
        deleted = DeletedFeedbackDTO(
            id=self.row.id,
            message_id=self.row.message_id,
            conversation_id=CONV_ID,
            created_at=self.row.created_at,
            trace_id=self.trace_id,
        )
        self.row = None
        return deleted


class _FakeLangfuseClient:
    def __init__(self, *, delete_exc: Exception | None = None, flush_sleep: float = 0.0) -> None:
        self.scores: list[dict[str, Any]] = []
        self.flushed = 0
        self.deleted_score_ids: list[str] = []
        self._delete_exc = delete_exc
        self._flush_sleep = flush_sleep
        self.api = SimpleNamespace(scores=SimpleNamespace(delete=self._sync_delete))

    def _sync_delete(self, score_id: str) -> None:
        if self._delete_exc is not None:
            raise self._delete_exc
        self.deleted_score_ids.append(score_id)

    def start_as_current_observation(self, **_kwargs: Any) -> Any:
        raise AssertionError("Scoring tests must not create observation spans")

    def create_score(self, **kwargs: Any) -> None:
        self.scores.append(kwargs)

    def flush(self) -> None:
        if self._flush_sleep > 0:
            time.sleep(self._flush_sleep)
        self.flushed += 1

    def shutdown(self) -> None:
        return None


def _setup_caplog(caplog: pytest.LogCaptureFixture) -> None:
    setup_logging(log_level="INFO", json_output=False)
    root_logger = logging.getLogger()
    if caplog.handler not in root_logger.handlers:
        root_logger.addHandler(caplog.handler)


async def test_numeric_mapping_idempotency_and_trace_correlation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    _setup_caplog(caplog)

    client = _FakeLangfuseClient()
    tracer = LangfuseTracer(client=client, flush_timeout_seconds=1.0)
    assert isinstance(tracer, ObservabilityTracer)
    repo = _InMemoryRepo(trace_id=TRACE_UUID)
    service = FeedbackService(feedback_repo=repo, tracer=tracer)  # type: ignore[arg-type]

    canary_reason = "CANARY_RAW_USER_REASON_SECRET"
    with caplog.at_level(logging.INFO):
        saved_up = await service.submit_feedback(
            workspace_id=WS_ID,
            user_id=USER_ID,
            message_id=MSG_ID,
            rating="up",
            reason=canary_reason,
        )
        saved_down = await service.submit_feedback(
            workspace_id=WS_ID,
            user_id=USER_ID,
            message_id=MSG_ID,
            rating="down",
            reason="Updated reason",
        )

    assert saved_up.rating == "up"
    assert saved_down.rating == "down"
    assert len(client.scores) == 4

    up_num, up_status, down_num, down_status = client.scores
    expected_w3c = to_w3c_trace_id(TRACE_UUID)
    assert up_num == {
        "name": FEEDBACK_SCORE_NAME,
        "value": 1.0,
        "data_type": "NUMERIC",
        "trace_id": expected_w3c,
        "score_id": f"fb-{FB_ID}",
        "timestamp": saved_up.created_at,
        "metadata": {
            "workspace_id": str(WS_ID),
            "conversation_id": str(CONV_ID),
            "message_id": str(MSG_ID),
        },
    }
    assert up_status["name"] == FEEDBACK_STATUS_SCORE_NAME
    assert up_status["value"] == "up"
    assert up_status["data_type"] == "CATEGORICAL"
    assert up_status["score_id"] == f"fb-status-{FB_ID}"
    assert up_status["timestamp"] == saved_up.created_at

    # Repeated submission / update preserves deterministic score_id and original created_at
    assert down_num["value"] == 0.0
    assert down_num["score_id"] == up_num["score_id"]
    assert down_num["timestamp"] == up_num["timestamp"]
    assert down_num["trace_id"] == expected_w3c
    assert down_status["value"] == "down"
    assert down_status["score_id"] == up_status["score_id"]
    assert down_status["timestamp"] == up_status["timestamp"]

    # Strict privacy checks across score payloads and structured logs
    for score_call in client.scores:
        assert "comment" not in score_call
        assert canary_reason not in str(score_call)
        assert "user_id" not in score_call
        assert str(USER_ID) not in str(score_call)

    assert canary_reason not in caplog.text
    assert TRACE_UUID not in caplog.text
    assert expected_w3c not in caplog.text
    assert FEEDBACK_SCORE_NAME not in caplog.text
    assert f"fb-{FB_ID}" not in caplog.text


async def test_withdrawal_emits_categorical_status_deletes_score_and_handles_lag(
    caplog: pytest.LogCaptureFixture,
) -> None:
    _setup_caplog(caplog)

    # 1. Normal withdrawal: marks status=withdrawn without numeric sentinel + flushes & deletes
    client = _FakeLangfuseClient()
    tracer = LangfuseTracer(client=client, flush_timeout_seconds=1.0)
    repo = _InMemoryRepo(trace_id=TRACE_UUID)
    service = FeedbackService(feedback_repo=repo, tracer=tracer)  # type: ignore[arg-type]

    await service.submit_feedback(
        workspace_id=WS_ID,
        user_id=USER_ID,
        message_id=MSG_ID,
        rating="up",
    )
    client.scores.clear()

    deleted = await service.withdraw_feedback(
        workspace_id=WS_ID,
        user_id=USER_ID,
        message_id=MSG_ID,
    )
    assert deleted is True
    assert repo.row is None
    assert client.flushed == 1
    assert client.deleted_score_ids == [f"fb-{FB_ID}"]
    assert len(client.scores) == 1
    assert client.scores[0]["name"] == FEEDBACK_STATUS_SCORE_NAME
    assert client.scores[0]["value"] == "withdrawn"
    assert client.scores[0]["data_type"] == "CATEGORICAL"
    assert client.scores[0]["score_id"] == f"fb-status-{FB_ID}"
    # No numeric sentinel value (e.g. -1.0) is emitted
    assert all(s["name"] != FEEDBACK_SCORE_NAME for s in client.scores)

    # Repeat idempotent DELETE when PG row does not exist emits nothing
    client.scores.clear()
    client.deleted_score_ids.clear()
    client.flushed = 0
    deleted_again = await service.withdraw_feedback(
        workspace_id=WS_ID,
        user_id=USER_ID,
        message_id=MSG_ID,
    )
    assert deleted_again is False
    assert client.scores == []
    assert client.deleted_score_ids == []
    assert client.flushed == 0

    # 2. Simulated 404 ingestion-lag race on scores.delete preserves PG delete cleanly
    class _NotFoundError(Exception):
        status_code = 404

    lag_client = _FakeLangfuseClient(delete_exc=_NotFoundError("not yet materialized"))
    lag_tracer = LangfuseTracer(client=lag_client, flush_timeout_seconds=1.0)
    lag_repo = _InMemoryRepo(trace_id=TRACE_UUID)
    lag_service = FeedbackService(feedback_repo=lag_repo, tracer=lag_tracer)  # type: ignore[arg-type]

    await lag_service.submit_feedback(
        workspace_id=WS_ID,
        user_id=USER_ID,
        message_id=MSG_ID,
        rating="down",
    )
    lag_client.scores.clear()
    with caplog.at_level(logging.WARNING):
        ok = await lag_service.withdraw_feedback(
            workspace_id=WS_ID,
            user_id=USER_ID,
            message_id=MSG_ID,
        )
    assert ok is True
    assert lag_repo.row is None
    assert lag_client.scores[0]["value"] == "withdrawn"
    assert "langfuse_score_delete_failed" in caplog.text
    assert f"fb-{FB_ID}" not in caplog.text
    assert TRACE_UUID not in caplog.text


async def test_langfuse_exceptions_timeouts_noop_and_legacy_trace_isolation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    _setup_caplog(caplog)

    # Disabled / NoOpTracer never raises or breaks PG feedback
    noop_repo = _InMemoryRepo(trace_id=TRACE_UUID)
    noop_service = FeedbackService(feedback_repo=noop_repo, tracer=NOOP_TRACER)
    saved = await noop_service.submit_feedback(
        workspace_id=WS_ID,
        user_id=USER_ID,
        message_id=MSG_ID,
        rating="up",
    )
    assert saved.rating == "up"
    assert await noop_service.withdraw_feedback(
        workspace_id=WS_ID,
        user_id=USER_ID,
        message_id=MSG_ID,
    )
    assert await NOOP_TRACER.delete_score(score_id="fb-noop") is False

    # Legacy None trace_id or invalid UUID skips scoring cleanly
    for bad_trace in (None, "not-a-valid-uuid"):
        client = _FakeLangfuseClient()
        tracer = LangfuseTracer(client=client)
        repo = _InMemoryRepo(trace_id=bad_trace)
        svc = FeedbackService(feedback_repo=repo, tracer=tracer)  # type: ignore[arg-type]
        await svc.submit_feedback(
            workspace_id=WS_ID,
            user_id=USER_ID,
            message_id=MSG_ID,
            rating="down",
        )
        assert await svc.withdraw_feedback(
            workspace_id=WS_ID,
            user_id=USER_ID,
            message_id=MSG_ID,
        )
        assert client.scores == []
        assert client.deleted_score_ids == []

    # Broken SDK (create_score raises) + slow delete timeout never fail PG
    class _BrokenScoreClient(_FakeLangfuseClient):
        def create_score(self, **_kwargs: Any) -> None:
            raise RuntimeError("boom CANARY_INTERNAL")

    broken_tracer = LangfuseTracer(
        client=_BrokenScoreClient(flush_sleep=0.35),
        flush_timeout_seconds=0.1,
    )
    broken_repo = _InMemoryRepo(trace_id=TRACE_UUID)
    broken_svc = FeedbackService(feedback_repo=broken_repo, tracer=broken_tracer)  # type: ignore[arg-type]

    with caplog.at_level(logging.WARNING):
        res = await broken_svc.submit_feedback(
            workspace_id=WS_ID,
            user_id=USER_ID,
            message_id=MSG_ID,
            rating="up",
        )
        assert res.id == FB_ID
        deleted = await broken_svc.withdraw_feedback(
            workspace_id=WS_ID,
            user_id=USER_ID,
            message_id=MSG_ID,
        )
        assert deleted is True

    assert "langfuse_score_record_failed" in caplog.text
    assert "langfuse_score_delete_timeout" in caplog.text
    assert "CANARY_INTERNAL" not in caplog.text
    assert TRACE_UUID not in caplog.text


async def test_real_langfuse_sdk_5_3_0_mock_transport_and_app_wiring() -> None:
    """Verify real Langfuse 5.3.0 create_score, flush, and api.scores.delete without network I/O."""
    captured_requests: list[tuple[str, str, bytes]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append((request.method, request.url.path, request.content))
        if request.method == "POST" and request.url.path == "/api/public/scores":
            return httpx.Response(200, json={"accepted": 1, "rejected": 0, "errors": []})
        if request.method == "DELETE" and request.url.path.startswith("/api/public/scores/"):
            return httpx.Response(204)
        return httpx.Response(200, json={})

    httpx_client = httpx.Client(transport=httpx.MockTransport(_handler))
    exporter = InMemorySpanExporter()
    isolated_tp = TracerProvider()
    settings = _make_settings(
        langfuse_enabled=True,
        langfuse_public_key="pk-lf-feedback-test",
        langfuse_secret_key="sk-lf-feedback-test",
        langfuse_base_url="https://langfuse.invalid",
        langfuse_flush_timeout_seconds=2.0,
    )
    tracer = LangfuseTracer.from_settings(
        settings,
        span_exporter=exporter,
        tracer_provider=isolated_tp,
        httpx_client=httpx_client,
    )

    try:
        repo = _InMemoryRepo(trace_id=TRACE_UUID)
        service = FeedbackService(feedback_repo=repo, tracer=tracer)  # type: ignore[arg-type]
        canary_reason = "CANARY_DO_NOT_EXPORT_TO_WIRE"

        saved = await service.submit_feedback(
            workspace_id=WS_ID,
            user_id=USER_ID,
            message_id=MSG_ID,
            rating="down",
            reason=canary_reason,
        )
        assert saved.reason == canary_reason

        ok = await service.withdraw_feedback(
            workspace_id=WS_ID,
            user_id=USER_ID,
            message_id=MSG_ID,
        )
        assert ok is True
    finally:
        await tracer.aclose()
        httpx_client.close()

    post_bodies: list[Mapping[str, Any]] = []
    delete_paths: list[str] = []
    for method, path, raw_content in captured_requests:
        if method == "POST" and path == "/api/public/scores":
            payload = json.loads(raw_content.decode("utf-8"))
            if isinstance(payload, list):
                post_bodies.extend(payload)
            elif isinstance(payload, dict) and isinstance(payload.get("batch"), list):
                post_bodies.extend(payload["batch"])
            elif isinstance(payload, dict):
                post_bodies.append(payload)
        elif method == "DELETE":
            delete_paths.append(path)

    expected_w3c = to_w3c_trace_id(TRACE_UUID)
    assert f"/api/public/scores/fb-{FB_ID}" in delete_paths
    assert len(post_bodies) >= 3

    numeric_items = [item for item in post_bodies if item.get("name") == FEEDBACK_SCORE_NAME]
    status_items = [item for item in post_bodies if item.get("name") == FEEDBACK_STATUS_SCORE_NAME]
    assert len(numeric_items) == 1
    assert numeric_items[0]["id"] == f"fb-{FB_ID}"
    assert numeric_items[0]["value"] == 0.0
    assert numeric_items[0]["dataType"] == "NUMERIC"
    assert numeric_items[0]["traceId"] == expected_w3c
    assert "timestamp" in numeric_items[0]

    status_values = [item.get("value") for item in status_items]
    assert status_values == ["down", "withdrawn"]
    assert all(canary_reason not in json.dumps(item) for item in post_bodies)
    assert all("comment" not in item for item in post_bodies)
    assert all(str(USER_ID) not in json.dumps(item) for item in post_bodies)

    # Confirm get_feedback_service wires app.state.tracer cleanly
    app = FastAPI()
    app.state.session_factory = object()
    app.state.tracer = tracer
    req = Request({"type": "http", "app": app, "headers": []})
    wired_service = get_feedback_service(req)
    assert wired_service._tracer is tracer

    app_default = FastAPI()
    app_default.state.session_factory = object()
    req_default = Request({"type": "http", "app": app_default, "headers": []})
    default_service = get_feedback_service(req_default)
    assert default_service._tracer is NOOP_TRACER
