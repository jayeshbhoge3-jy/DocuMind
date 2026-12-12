"""Focused unit and API tests for Slice 8.3.3 conversation feedback hydration."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.dialects import postgresql

from documind.api.app import create_app
from documind.api.chat import get_chat_service
from documind.core.errors import NotFoundError
from documind.core.security import create_access_token
from documind.core.settings import Settings, get_settings
from documind.domain.models import (
    ConversationMessageDTO,
    ConversationSummaryDTO,
    FeedbackDTO,
    UserAuthDTO,
    WorkspaceDTO,
)
from documind.storage.conversation_repository import ConversationRepository
from documind.storage.database import get_session
from documind.storage.repositories import UserRepository, WorkspaceRepository

_PG_DIALECT = postgresql.dialect()  # type: ignore[no-untyped-call]

WS_A = UUID("11111111-1111-1111-1111-111111111111")
WS_B = UUID("22222222-2222-2222-2222-222222222222")
USER_1 = UUID("33333333-3333-3333-3333-333333333333")
USER_2 = UUID("44444444-4444-4444-4444-444444444444")
CONV_1 = UUID("55555555-5555-5555-5555-555555555555")


class _ScalarsWrapper:
    def __init__(self, items: list[Any]) -> None:
        self._items = items

    def all(self) -> list[Any]:
        return list(self._items)


class _FakeResult:
    def __init__(
        self,
        *,
        scalar: Any = None,
        scalars: list[Any] | None = None,
        all_rows: list[Any] | None = None,
    ) -> None:
        self._scalar = scalar
        self._scalars = list(scalars or [])
        self._all = list(all_rows or [])

    def scalar_one_or_none(self) -> Any:
        return self._scalar

    def scalars(self) -> _ScalarsWrapper:
        return _ScalarsWrapper(self._scalars)

    def all(self) -> list[Any]:
        return list(self._all)


class _RecordingSession:
    def __init__(self, responses: list[_FakeResult]) -> None:
        self._responses = list(responses)
        self.executed_sql: list[str] = []
        self.bound_params: list[dict[str, Any]] = []

    async def execute(self, stmt: Any) -> _FakeResult:
        compiled = stmt.compile(dialect=_PG_DIALECT)
        self.executed_sql.append(str(compiled))
        self.bound_params.append(dict(compiled.params))
        assert self._responses, f"Unexpected execute call: {compiled}"
        return self._responses.pop(0)


def _session_factory_for(session: _RecordingSession) -> Any:
    @asynccontextmanager
    async def _factory() -> Any:
        yield session

    return _factory


def _msg_row(seq: int, role: str, content: str, msg_id: UUID | None = None) -> Any:
    return SimpleNamespace(
        id=msg_id or uuid4(),
        conversation_id=CONV_1,
        seq=seq,
        role=role,
        content=content,
        citations=[],
        prompt_tokens=10 if role == "assistant" else None,
        completion_tokens=5 if role == "assistant" else None,
        trace_id=str(uuid4()) if role == "assistant" else None,
        prompt_version="rag-v1",
        pipeline_version="p1",
        created_at=datetime.now(UTC),
    )


async def test_conversation_hydration_batches_single_query_and_preserves_order() -> None:
    now = datetime.now(UTC)
    m_u1 = _msg_row(1, "user", "Q1")
    m_a1 = _msg_row(2, "assistant", "A1")
    m_u2 = _msg_row(3, "user", "Q2")
    m_a2 = _msg_row(4, "assistant", "A2")
    m_u3 = _msg_row(5, "user", "Q3")
    m_a3 = _msg_row(6, "assistant", "A3")

    fb_1_id = uuid4()
    fb_3_id = uuid4()

    session = _RecordingSession(
        [
            _FakeResult(scalar=USER_1),  # 1. workspace membership
            _FakeResult(
                scalar=SimpleNamespace(
                    id=CONV_1,
                    workspace_id=WS_A,
                    user_id=USER_1,
                    title="Hydration Test",
                    created_at=now,
                    updated_at=now,
                )
            ),  # 2. conversation ownership
            _FakeResult(scalars=[m_u1, m_a1, m_u2, m_a2, m_u3, m_a3]),  # 3. ordered messages
            _FakeResult(
                all_rows=[
                    SimpleNamespace(
                        id=fb_1_id,
                        message_id=m_a1.id,
                        rating="up",
                        reason=None,
                        created_at=now,
                    ),
                    SimpleNamespace(
                        id=fb_3_id,
                        message_id=m_a3.id,
                        rating="down",
                        reason="Missing context",
                        created_at=now,
                    ),
                ]
            ),  # 4. single batched feedback SELECT for 3 assistant messages (no N+1)
        ]
    )
    repo = ConversationRepository(_session_factory_for(session))
    summary, msgs = await repo.get_conversation_detail(
        workspace_id=WS_A,
        user_id=USER_1,
        conversation_id=CONV_1,
    )

    # Strictly 4 SQL statements for 6 messages / 3 assistant replies (0 N+1)
    assert len(session.executed_sql) == 4
    fb_sql = session.executed_sql[3]
    fb_params = list(session.bound_params[3].values())
    assert "FROM feedback" in fb_sql
    assert "feedback.user_id =" in fb_sql
    assert "feedback.message_id IN" in fb_sql
    assert USER_1 in fb_params
    # User messages are never queried in the feedback batch
    assert m_u1.id not in fb_params
    assert m_u2.id not in fb_params
    assert m_u3.id not in fb_params

    # Order and snapshot_max_seq preserved cleanly
    assert [m.seq for m in msgs] == [1, 2, 3, 4, 5, 6]
    assert summary.snapshot_max_seq == 6
    assert summary.message_count == 6

    assert msgs[0].feedback is None
    assert msgs[1].feedback == FeedbackDTO(
        id=fb_1_id, message_id=m_a1.id, rating="up", reason=None, created_at=now
    )
    assert msgs[2].feedback is None
    assert msgs[3].feedback is None  # assistant message without feedback
    assert msgs[4].feedback is None
    assert msgs[5].feedback == FeedbackDTO(
        id=fb_3_id, message_id=m_a3.id, rating="down", reason="Missing context", created_at=now
    )


async def test_conversation_hydration_empty_conversation_and_cross_tenant_isolation() -> None:
    now = datetime.now(UTC)

    # 1. Empty conversation skips feedback query completely (only 3 queries)
    session_empty = _RecordingSession(
        [
            _FakeResult(scalar=USER_1),
            _FakeResult(
                scalar=SimpleNamespace(
                    id=CONV_1,
                    workspace_id=WS_A,
                    user_id=USER_1,
                    title="Empty",
                    created_at=now,
                    updated_at=now,
                )
            ),
            _FakeResult(scalars=[]),
        ]
    )
    repo_empty = ConversationRepository(_session_factory_for(session_empty))
    summary, msgs = await repo_empty.get_conversation_detail(
        workspace_id=WS_A,
        user_id=USER_1,
        conversation_id=CONV_1,
    )
    assert len(session_empty.executed_sql) == 3
    assert summary.message_count == 0
    assert summary.snapshot_max_seq == 0
    assert msgs == []

    # 2. Cross-workspace non-member -> 404 NOT_FOUND
    session_cross_ws = _RecordingSession([_FakeResult(scalar=None)])
    repo_cross_ws = ConversationRepository(_session_factory_for(session_cross_ws))
    with pytest.raises(NotFoundError, match="Workspace not found"):
        await repo_cross_ws.get_conversation_detail(
            workspace_id=WS_B,
            user_id=USER_1,
            conversation_id=CONV_1,
        )

    # 3. Cross-user inside same workspace -> 404 NOT_FOUND
    session_cross_user = _RecordingSession([_FakeResult(scalar=USER_2), _FakeResult(scalar=None)])
    repo_cross_user = ConversationRepository(_session_factory_for(session_cross_user))
    with pytest.raises(NotFoundError, match="Conversation not found"):
        await repo_cross_user.get_conversation_detail(
            workspace_id=WS_A,
            user_id=USER_2,
            conversation_id=CONV_1,
        )


async def test_conversation_detail_endpoint_serializes_hydrated_feedback_safely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        database_url="postgresql+asyncpg://u:p@localhost:5433/db",
        jwt_secret="a9B2#xK8!mP4$qL7@zW1^nR5&vT3*cY6",
        allowed_origins=["http://localhost:5173"],
        embedding_provider="fake",
        llm_provider="fake",
        reranker_provider="fake",
    )
    now = datetime.now(UTC)
    fb_id = uuid4()
    m_user_id = uuid4()
    m_rated_id = uuid4()
    m_unrated_id = uuid4()

    class _StubChatService:
        async def get_conversation(
            self, *, workspace_id: UUID, user_id: UUID, conversation_id: UUID
        ) -> tuple[ConversationSummaryDTO, list[ConversationMessageDTO]]:
            assert workspace_id == WS_A
            assert user_id == USER_1
            assert conversation_id == CONV_1
            summary = ConversationSummaryDTO(
                id=CONV_1,
                workspace_id=WS_A,
                user_id=USER_1,
                title="Policy Q&A",
                message_count=3,
                snapshot_max_seq=3,
                created_at=now,
                updated_at=now,
            )
            messages = [
                ConversationMessageDTO(
                    id=m_user_id,
                    conversation_id=CONV_1,
                    seq=1,
                    role="user",
                    content="Question",
                    citations=[],
                    created_at=now,
                    feedback=None,
                ),
                ConversationMessageDTO(
                    id=m_rated_id,
                    conversation_id=CONV_1,
                    seq=2,
                    role="assistant",
                    content="Rated answer [1].",
                    citations=[],
                    created_at=now,
                    feedback=FeedbackDTO(
                        id=fb_id,
                        message_id=m_rated_id,
                        rating="up",
                        reason="Clear explanation",
                        created_at=now,
                    ),
                ),
                ConversationMessageDTO(
                    id=m_unrated_id,
                    conversation_id=CONV_1,
                    seq=3,
                    role="assistant",
                    content="Unrated answer [1].",
                    citations=[],
                    created_at=now,
                    feedback=None,
                ),
            ]
            return summary, messages

    async def _fake_get_by_id(_self: UserRepository, user_id: UUID) -> UserAuthDTO | None:
        if user_id != USER_1:
            return None
        return UserAuthDTO(
            id=USER_1,
            email="u1@example.com",
            password_hash="h",
            status="active",
            created_at=now,
        )

    async def _fake_get_ws(
        _self: WorkspaceRepository, workspace_id: UUID, user_id: UUID
    ) -> WorkspaceDTO | None:
        if (workspace_id, user_id) != (WS_A, USER_1):
            return None
        return WorkspaceDTO(
            id=WS_A,
            owner_id=USER_1,
            name="WS A",
            index_version=1,
            created_at=now,
            role="owner",
        )

    monkeypatch.setattr(UserRepository, "get_by_id", _fake_get_by_id)
    monkeypatch.setattr(WorkspaceRepository, "get_for_member", _fake_get_ws)

    async def _dummy_session() -> AsyncIterator[object]:
        yield object()

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_session] = _dummy_session
    app.dependency_overrides[get_chat_service] = lambda: _StubChatService()

    token = create_access_token(USER_1, settings)
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
        cookies={settings.cookie_name: token},
    ) as client:
        resp = await client.get(f"/api/v1/workspaces/{WS_A}/conversations/{CONV_1}")
        assert resp.status_code == 200
        body = resp.json()
        assert [m["seq"] for m in body["messages"]] == [1, 2, 3]
        assert body["messages"][0]["feedback"] is None
        assert body["messages"][2]["feedback"] is None

        hydrated_fb = body["messages"][1]["feedback"]
        assert hydrated_fb is not None
        assert set(hydrated_fb.keys()) == {"id", "message_id", "rating", "reason", "created_at"}
        assert hydrated_fb["id"] == str(fb_id)
        assert hydrated_fb["message_id"] == str(m_rated_id)
        assert hydrated_fb["rating"] == "up"
        assert hydrated_fb["reason"] == "Clear explanation"
        assert "user_id" not in hydrated_fb
        assert "trace_id" not in hydrated_fb
