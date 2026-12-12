"""Focused unit tests for Slice 8.3.1 Feedback DTOs, FeedbackRepository, and FeedbackService."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from dataclasses import fields
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy.dialects import postgresql

from documind.core.errors import NotFoundError, ValidationError
from documind.core.logging import setup_logging
from documind.domain.models import (
    ConversationMessageDTO,
    DeletedFeedbackDTO,
    FeedbackDTO,
    FeedbackSubmissionDTO,
)
from documind.observability import NOOP_TRACER, ObservabilityTracer
from documind.services import feedback_service as feedback_service_module
from documind.services.feedback_service import (
    MAX_FEEDBACK_REASON_CHARS,
    FeedbackService,
    normalize_feedback_reason,
    validate_feedback_rating,
)
from documind.storage.feedback_repository import FeedbackRepository

WS_ID = UUID("11111111-1111-1111-1111-111111111111")
USER_ID = UUID("22222222-2222-2222-2222-222222222222")
CONV_ID = UUID("33333333-3333-3333-3333-333333333333")
MSG_ID = UUID("44444444-4444-4444-4444-444444444444")
FB_ID = UUID("55555555-5555-5555-5555-555555555555")


_PG_DIALECT = postgresql.dialect()  # type: ignore[no-untyped-call]


class _FakeResult:
    def __init__(
        self,
        *,
        scalar: Any = None,
        one: Any = None,
        all_rows: list[Any] | None = None,
    ) -> None:
        self._scalar = scalar
        self._one = one
        self._all = list(all_rows or [])

    def scalar_one_or_none(self) -> Any:
        return self._scalar

    def one_or_none(self) -> Any:
        return self._one

    def one(self) -> Any:
        assert self._one is not None
        return self._one

    def all(self) -> list[Any]:
        return list(self._all)


class _RecordingSession:
    def __init__(self, responses: list[_FakeResult]) -> None:
        self._responses = list(responses)
        self.executed_sql: list[str] = []
        self.begun = False

    @asynccontextmanager
    async def begin(self) -> Any:
        self.begun = True
        yield self

    async def execute(self, stmt: Any) -> _FakeResult:
        compiled = str(stmt.compile(dialect=_PG_DIALECT))
        self.executed_sql.append(compiled)
        assert self._responses, f"Unexpected execute call for SQL: {compiled}"
        return self._responses.pop(0)


def _session_factory_for(session: _RecordingSession) -> Any:
    @asynccontextmanager
    async def _factory() -> Any:
        yield session

    return _factory


def test_feedback_dtos_preserve_backward_compat_and_hide_trace_id() -> None:
    public_field_names = {f.name for f in fields(FeedbackDTO)}
    assert public_field_names == {"id", "message_id", "rating", "reason", "created_at"}
    assert "trace_id" not in public_field_names
    assert "user_id" not in public_field_names

    now = datetime.now(UTC)
    fb = FeedbackDTO(
        id=FB_ID,
        message_id=MSG_ID,
        rating="up",
        reason="Helpful answer",
        created_at=now,
    )
    msg_without_fb = ConversationMessageDTO(
        id=MSG_ID,
        conversation_id=CONV_ID,
        seq=2,
        role="assistant",
        content="Reply [1].",
        citations=[],
    )
    assert msg_without_fb.feedback is None

    msg_with_fb = ConversationMessageDTO(
        id=MSG_ID,
        conversation_id=CONV_ID,
        seq=2,
        role="assistant",
        content="Reply [1].",
        citations=[],
        feedback=fb,
    )
    assert msg_with_fb.feedback == fb

    sub = FeedbackSubmissionDTO(feedback=fb, conversation_id=CONV_ID, trace_id="t-1")
    deleted = DeletedFeedbackDTO(
        id=FB_ID,
        message_id=MSG_ID,
        conversation_id=CONV_ID,
        created_at=now,
        trace_id="t-1",
    )
    assert sub.trace_id == "t-1"
    assert deleted.trace_id == "t-1"


async def test_feedback_repository_upsert_uses_pg_on_conflict_and_enforces_isolation() -> None:
    now = datetime.now(UTC)
    trace_str = str(uuid4())

    # 1. Successful atomic upsert
    session_ok = _RecordingSession(
        [
            _FakeResult(scalar=USER_ID),
            _FakeResult(
                one=SimpleNamespace(
                    id=MSG_ID, conversation_id=CONV_ID, role="assistant", trace_id=trace_str
                )
            ),
            _FakeResult(
                one=SimpleNamespace(
                    id=FB_ID,
                    message_id=MSG_ID,
                    rating="down",
                    reason="Missing nuance",
                    created_at=now,
                )
            ),
        ]
    )
    repo_ok = FeedbackRepository(_session_factory_for(session_ok))
    sub = await repo_ok.upsert_feedback(
        workspace_id=WS_ID,
        user_id=USER_ID,
        message_id=MSG_ID,
        rating="down",
        reason="Missing nuance",
    )
    assert session_ok.begun is True
    assert "FOR SHARE OF messages" in session_ok.executed_sql[1]
    assert (
        "ON CONFLICT ON CONSTRAINT uq_feedback_message_user DO UPDATE"
        in (session_ok.executed_sql[2])
    )
    assert sub.feedback.id == FB_ID
    assert sub.feedback.rating == "down"
    assert sub.feedback.reason == "Missing nuance"
    assert sub.conversation_id == CONV_ID
    assert sub.trace_id == trace_str

    # 2. Non-member returns 404 NOT_FOUND before reading messages
    session_non_member = _RecordingSession([_FakeResult(scalar=None)])
    repo_non_member = FeedbackRepository(_session_factory_for(session_non_member))
    with pytest.raises(NotFoundError, match="Workspace not found"):
        await repo_non_member.upsert_feedback(
            workspace_id=WS_ID,
            user_id=USER_ID,
            message_id=MSG_ID,
            rating="up",
        )
    assert len(session_non_member.executed_sql) == 1

    # 3. Cross-tenant / unowned conversation message returns 404 NOT_FOUND
    session_other_tenant = _RecordingSession(
        [
            _FakeResult(scalar=USER_ID),
            _FakeResult(one=None),
        ]
    )
    repo_other = FeedbackRepository(_session_factory_for(session_other_tenant))
    with pytest.raises(NotFoundError, match="Message not found"):
        await repo_other.upsert_feedback(
            workspace_id=WS_ID,
            user_id=USER_ID,
            message_id=MSG_ID,
            rating="up",
        )

    # 4. Authorized user-role message rejected cleanly with 422 INVALID_FEEDBACK_TARGET
    session_user_role = _RecordingSession(
        [
            _FakeResult(scalar=USER_ID),
            _FakeResult(
                one=SimpleNamespace(id=MSG_ID, conversation_id=CONV_ID, role="user", trace_id=None)
            ),
        ]
    )
    repo_user_role = FeedbackRepository(_session_factory_for(session_user_role))
    with pytest.raises(ValidationError) as exc_info:
        await repo_user_role.upsert_feedback(
            workspace_id=WS_ID,
            user_id=USER_ID,
            message_id=MSG_ID,
            rating="up",
        )
    assert exc_info.value.code == "INVALID_FEEDBACK_TARGET"
    assert exc_info.value.status_code == 422


async def test_feedback_repository_delete_and_batched_hydration() -> None:
    now = datetime.now(UTC)
    trace_str = str(uuid4())

    # 1. Delete returns prior metadata via RETURNING
    session_del = _RecordingSession(
        [
            _FakeResult(scalar=USER_ID),
            _FakeResult(
                one=SimpleNamespace(
                    id=MSG_ID, conversation_id=CONV_ID, role="assistant", trace_id=trace_str
                )
            ),
            _FakeResult(one=SimpleNamespace(id=FB_ID, message_id=MSG_ID, created_at=now)),
        ]
    )
    repo_del = FeedbackRepository(_session_factory_for(session_del))
    deleted = await repo_del.delete_feedback(workspace_id=WS_ID, user_id=USER_ID, message_id=MSG_ID)
    assert deleted is not None
    assert deleted.id == FB_ID
    assert deleted.conversation_id == CONV_ID
    assert deleted.trace_id == trace_str
    assert "DELETE FROM feedback" in session_del.executed_sql[2]
    assert "RETURNING" in session_del.executed_sql[2]

    # 2. Idempotent repeat delete returns None
    session_del_none = _RecordingSession(
        [
            _FakeResult(scalar=USER_ID),
            _FakeResult(
                one=SimpleNamespace(
                    id=MSG_ID, conversation_id=CONV_ID, role="assistant", trace_id=trace_str
                )
            ),
            _FakeResult(one=None),
        ]
    )
    repo_del_none = FeedbackRepository(_session_factory_for(session_del_none))
    assert (
        await repo_del_none.delete_feedback(workspace_id=WS_ID, user_id=USER_ID, message_id=MSG_ID)
        is None
    )

    # 3. Batched hydration short-circuits on empty input and returns keyed DTOs otherwise
    session_empty = _RecordingSession([])
    repo_empty = FeedbackRepository(_session_factory_for(session_empty))
    assert (
        await repo_empty.get_feedback_map_for_messages(
            workspace_id=WS_ID, user_id=USER_ID, message_ids=[]
        )
        == {}
    )
    assert session_empty.executed_sql == []

    msg_2 = uuid4()
    fb_2 = uuid4()
    session_batch = _RecordingSession(
        [
            _FakeResult(scalar=USER_ID),
            _FakeResult(
                all_rows=[
                    SimpleNamespace(
                        id=FB_ID, message_id=MSG_ID, rating="up", reason=None, created_at=now
                    ),
                    SimpleNamespace(
                        id=fb_2,
                        message_id=msg_2,
                        rating="down",
                        reason="Incomplete",
                        created_at=now,
                    ),
                ]
            ),
        ]
    )
    repo_batch = FeedbackRepository(_session_factory_for(session_batch))
    fb_map = await repo_batch.get_feedback_map_for_messages(
        workspace_id=WS_ID, user_id=USER_ID, message_ids=[MSG_ID, msg_2, MSG_ID]
    )
    assert set(fb_map.keys()) == {MSG_ID, msg_2}
    assert fb_map[MSG_ID].rating == "up"
    assert fb_map[msg_2].reason == "Incomplete"
    assert "messages.role = " in session_batch.executed_sql[1]


def test_feedback_validation_and_normalization(monkeypatch: pytest.MonkeyPatch) -> None:
    assert validate_feedback_rating("up") == "up"
    assert validate_feedback_rating("down") == "down"
    with pytest.raises(ValidationError) as bad_rating:
        validate_feedback_rating("neutral")
    assert bad_rating.value.code == "INVALID_FEEDBACK_RATING"

    assert normalize_feedback_reason(None) is None
    assert normalize_feedback_reason("   \n\t  ") is None
    assert normalize_feedback_reason("  Accurate summary.  ") == "Accurate summary."
    assert len(normalize_feedback_reason("a" * MAX_FEEDBACK_REASON_CHARS) or "") == (
        MAX_FEEDBACK_REASON_CHARS
    )

    with pytest.raises(ValidationError) as too_long:
        normalize_feedback_reason("a" * (MAX_FEEDBACK_REASON_CHARS + 1))
    assert too_long.value.code == "INVALID_FEEDBACK_REASON"

    # Explicit UTF-8 byte boundary verification (multi-byte emoji exceeds tight byte cap)
    monkeypatch.setattr(feedback_service_module, "MAX_FEEDBACK_REASON_BYTES", 10)
    with pytest.raises(ValidationError, match="UTF-8 bytes"):
        normalize_feedback_reason("\U0001f680\U0001f680\U0001f680")


async def test_feedback_service_orchestration_tracer_seam_and_log_privacy(
    caplog: pytest.LogCaptureFixture,
) -> None:
    setup_logging(log_level="INFO", json_output=False)
    root_logger = logging.getLogger()
    if caplog.handler not in root_logger.handlers:
        root_logger.addHandler(caplog.handler)

    now = datetime.now(UTC)
    secret_trace_id = "99999999-9999-4999-8999-999999999999"
    canary_reason = "CANARY_SECRET_REASON_DO_NOT_LOG"

    class _StubRepo:
        def __init__(self) -> None:
            self.upserts: list[dict[str, Any]] = []
            self.deletes: list[dict[str, Any]] = []

        async def upsert_feedback(self, **kwargs: Any) -> FeedbackSubmissionDTO:
            self.upserts.append(kwargs)
            return FeedbackSubmissionDTO(
                feedback=FeedbackDTO(
                    id=FB_ID,
                    message_id=kwargs["message_id"],
                    rating=kwargs["rating"],
                    reason=kwargs["reason"],
                    created_at=now,
                ),
                conversation_id=CONV_ID,
                trace_id=secret_trace_id,
            )

        async def delete_feedback(self, **kwargs: Any) -> DeletedFeedbackDTO | None:
            self.deletes.append(kwargs)
            return DeletedFeedbackDTO(
                id=FB_ID,
                message_id=kwargs["message_id"],
                conversation_id=CONV_ID,
                created_at=now,
                trace_id=secret_trace_id,
            )

    class _RecordingTracer:
        enabled = True
        calls: list[Any] = []
        deleted_ids: list[str] = []

        def start_trace(self, **_kwargs: Any) -> Any:
            raise AssertionError("FeedbackService must not start spans")

        def start_span(self, **_kwargs: Any) -> Any:
            raise AssertionError("FeedbackService must not start spans")

        def start_generation(self, **_kwargs: Any) -> Any:
            raise AssertionError("FeedbackService must not start spans")

        def record_score(self, **kwargs: Any) -> None:
            self.calls.append(kwargs)

        async def delete_score(self, *, score_id: str, flush_first: bool = True) -> bool:
            self.deleted_ids.append(f"{score_id}:{flush_first}")
            return True

        async def aclose(self) -> None:
            return None

    tracer = _RecordingTracer()
    assert isinstance(tracer, ObservabilityTracer)
    repo = _StubRepo()
    service = FeedbackService(feedback_repo=repo, tracer=tracer)  # type: ignore[arg-type]
    assert service._tracer is tracer

    with caplog.at_level(logging.INFO):
        res = await service.submit_feedback(
            workspace_id=WS_ID,
            user_id=USER_ID,
            message_id=MSG_ID,
            rating="down",
            reason=f"  {canary_reason}  ",
        )
        assert res.reason == canary_reason
        assert not hasattr(res, "trace_id")
        assert repo.upserts[0]["reason"] == canary_reason

        was_deleted = await service.withdraw_feedback(
            workspace_id=WS_ID,
            user_id=USER_ID,
            message_id=MSG_ID,
        )
        assert was_deleted is True

    # Whitespace-only reason normalizes to None cleanly
    default_service = FeedbackService(feedback_repo=repo)  # type: ignore[arg-type]
    assert default_service._tracer is NOOP_TRACER
    blank_res = await default_service.submit_feedback(
        workspace_id=WS_ID,
        user_id=USER_ID,
        message_id=MSG_ID,
        rating="up",
        reason="   \t  ",
    )
    assert blank_res.reason is None
    assert repo.upserts[1]["reason"] is None

    assert "feedback_submitted" in caplog.text
    assert "feedback_withdrawn" in caplog.text
    assert canary_reason not in caplog.text
    assert secret_trace_id not in caplog.text
