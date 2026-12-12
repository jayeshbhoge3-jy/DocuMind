"""Focused HTTP API tests for Slice 8.3.2 feedback endpoints and authorization."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from httpx import ASGITransport, AsyncClient

from documind.api.app import create_app
from documind.api.chat import get_feedback_service
from documind.core.errors import NotFoundError, ValidationError
from documind.core.security import create_access_token
from documind.core.settings import Settings, get_settings
from documind.domain.models import (
    DeletedFeedbackDTO,
    FeedbackDTO,
    FeedbackRating,
    FeedbackSubmissionDTO,
    UserAuthDTO,
    WorkspaceDTO,
)
from documind.services.feedback_service import FeedbackService
from documind.storage.database import get_session
from documind.storage.repositories import UserRepository, WorkspaceRepository

WS_A = UUID("11111111-1111-1111-1111-111111111111")
WS_B = UUID("22222222-2222-2222-2222-222222222222")
USER_1 = UUID("33333333-3333-3333-3333-333333333333")
USER_2 = UUID("44444444-4444-4444-4444-444444444444")
CONV_A1 = UUID("55555555-5555-5555-5555-555555555555")
CONV_A2 = UUID("66666666-6666-6666-6666-666666666666")
CONV_B2 = UUID("77777777-7777-7777-7777-777777777777")
MSG_A1_ASSISTANT = UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaa1")
MSG_A1_USER = UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaa2")
MSG_A2_ASSISTANT = UUID("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbb1")
MSG_B2_ASSISTANT = UUID("cccccccc-cccc-cccc-cccc-ccccccccccc1")
SECRET_TRACE_ID = "99999999-9999-4999-8999-999999999999"


@dataclass
class _SeededMsg:
    id: UUID
    workspace_id: UUID
    conversation_id: UUID
    user_id: UUID
    role: str
    trace_id: str | None


class _InMemoryFeedbackRepo:
    def __init__(self) -> None:
        self.memberships: set[tuple[UUID, UUID]] = {
            (WS_A, USER_1),
            (WS_A, USER_2),
            (WS_B, USER_2),
        }
        self.messages: dict[UUID, _SeededMsg] = {
            MSG_A1_ASSISTANT: _SeededMsg(
                id=MSG_A1_ASSISTANT,
                workspace_id=WS_A,
                conversation_id=CONV_A1,
                user_id=USER_1,
                role="assistant",
                trace_id=SECRET_TRACE_ID,
            ),
            MSG_A1_USER: _SeededMsg(
                id=MSG_A1_USER,
                workspace_id=WS_A,
                conversation_id=CONV_A1,
                user_id=USER_1,
                role="user",
                trace_id=None,
            ),
            MSG_A2_ASSISTANT: _SeededMsg(
                id=MSG_A2_ASSISTANT,
                workspace_id=WS_A,
                conversation_id=CONV_A2,
                user_id=USER_2,
                role="assistant",
                trace_id=str(uuid4()),
            ),
            MSG_B2_ASSISTANT: _SeededMsg(
                id=MSG_B2_ASSISTANT,
                workspace_id=WS_B,
                conversation_id=CONV_B2,
                user_id=USER_2,
                role="assistant",
                trace_id=str(uuid4()),
            ),
        }
        self.rows: dict[tuple[UUID, UUID], FeedbackDTO] = {}

    def _authorize_target(
        self, *, workspace_id: UUID, user_id: UUID, message_id: UUID
    ) -> _SeededMsg:
        if (workspace_id, user_id) not in self.memberships:
            raise NotFoundError("Workspace not found.")
        msg = self.messages.get(message_id)
        if msg is None or msg.workspace_id != workspace_id or msg.user_id != user_id:
            raise NotFoundError("Message not found.")
        if msg.role != "assistant":
            raise ValidationError(
                "INVALID_FEEDBACK_TARGET",
                "Feedback can only be submitted for assistant messages.",
            )
        return msg

    async def upsert_feedback(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        message_id: UUID,
        rating: FeedbackRating,
        reason: str | None = None,
    ) -> FeedbackSubmissionDTO:
        msg = self._authorize_target(
            workspace_id=workspace_id, user_id=user_id, message_id=message_id
        )
        key = (message_id, user_id)
        existing = self.rows.get(key)
        dto = FeedbackDTO(
            id=existing.id if existing is not None else uuid4(),
            message_id=message_id,
            rating=rating,
            reason=reason,
            created_at=existing.created_at if existing is not None else datetime.now(UTC),
        )
        self.rows[key] = dto
        return FeedbackSubmissionDTO(
            feedback=dto, conversation_id=msg.conversation_id, trace_id=msg.trace_id
        )

    async def delete_feedback(
        self, *, workspace_id: UUID, user_id: UUID, message_id: UUID
    ) -> DeletedFeedbackDTO | None:
        msg = self._authorize_target(
            workspace_id=workspace_id, user_id=user_id, message_id=message_id
        )
        removed = self.rows.pop((message_id, user_id), None)
        if removed is None:
            return None
        return DeletedFeedbackDTO(
            id=removed.id,
            message_id=removed.message_id,
            conversation_id=msg.conversation_id,
            created_at=removed.created_at,
            trace_id=msg.trace_id,
        )


def _make_settings() -> Settings:
    return Settings(
        _env_file=None,
        database_url="postgresql+asyncpg://u:p@localhost:5433/db",
        jwt_secret="a9B2#xK8!mP4$qL7@zW1^nR5&vT3*cY6",
        allowed_origins=["http://localhost:5173"],
        embedding_provider="fake",
        llm_provider="fake",
        reranker_provider="fake",
    )


def _build_test_app(monkeypatch: Any) -> tuple[Any, Settings, _InMemoryFeedbackRepo]:
    settings = _make_settings()
    repo = _InMemoryFeedbackRepo()
    service = FeedbackService(feedback_repo=repo)  # type: ignore[arg-type]

    users = {
        USER_1: UserAuthDTO(
            id=USER_1,
            email="user1@example.com",
            password_hash="h",
            status="active",
            created_at=datetime.now(UTC),
        ),
        USER_2: UserAuthDTO(
            id=USER_2,
            email="user2@example.com",
            password_hash="h",
            status="active",
            created_at=datetime.now(UTC),
        ),
    }

    async def _fake_get_by_id(_self: UserRepository, user_id: UUID) -> UserAuthDTO | None:
        return users.get(user_id)

    async def _fake_get_ws(
        _self: WorkspaceRepository, workspace_id: UUID, user_id: UUID
    ) -> WorkspaceDTO | None:
        if (workspace_id, user_id) not in repo.memberships:
            return None
        return WorkspaceDTO(
            id=workspace_id,
            owner_id=user_id,
            name="Test WS",
            index_version=1,
            created_at=datetime.now(UTC),
            role="owner",
        )

    monkeypatch.setattr(UserRepository, "get_by_id", _fake_get_by_id)
    monkeypatch.setattr(WorkspaceRepository, "get_for_member", _fake_get_ws)

    app = create_app()

    async def _dummy_session() -> AsyncIterator[object]:
        yield object()

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_session] = _dummy_session
    app.dependency_overrides[get_feedback_service] = lambda: service
    return app, settings, repo


async def test_feedback_submit_upsert_delete_and_public_shape(monkeypatch: Any) -> None:
    app, settings, repo = _build_test_app(monkeypatch)
    token = create_access_token(USER_1, settings)
    cookies = {settings.cookie_name: token}
    headers = {"Origin": "http://localhost:5173"}
    url = f"/api/v1/workspaces/{WS_A}/messages/{MSG_A1_ASSISTANT}/feedback"

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # 1. Submit thumbs-up without reason
        res1 = await client.post(url, json={"rating": "up"}, cookies=cookies, headers=headers)
        assert res1.status_code == 200
        body1 = res1.json()
        assert set(body1.keys()) == {"id", "message_id", "rating", "reason", "created_at"}
        assert body1["message_id"] == str(MSG_A1_ASSISTANT)
        assert body1["rating"] == "up"
        assert body1["reason"] is None
        assert "trace_id" not in body1
        assert "user_id" not in body1
        assert SECRET_TRACE_ID not in res1.text

        # 2. Idempotent upsert switching to thumbs-down with reason
        res2 = await client.post(
            url,
            json={"rating": "down", "reason": "  Missing citation details  "},
            cookies=cookies,
            headers=headers,
        )
        assert res2.status_code == 200
        body2 = res2.json()
        assert body2["id"] == body1["id"]
        assert body2["rating"] == "down"
        assert body2["reason"] == "Missing citation details"
        assert len(repo.rows) == 1

        # 3. Blank whitespace reason normalizes cleanly to null
        res3 = await client.post(
            url,
            json={"rating": "up", "reason": "   \t  "},
            cookies=cookies,
            headers=headers,
        )
        assert res3.status_code == 200
        assert res3.json()["id"] == body1["id"]
        assert res3.json()["reason"] is None

        # 4. Withdraw returns 204 and repeat withdrawal is idempotent 204
        del1 = await client.delete(url, cookies=cookies, headers=headers)
        assert del1.status_code == 204
        assert del1.content == b""
        assert len(repo.rows) == 0

        del2 = await client.delete(url, cookies=cookies, headers=headers)
        assert del2.status_code == 204


async def test_feedback_auth_csrf_isolation_and_validation(monkeypatch: Any) -> None:
    app, settings, repo = _build_test_app(monkeypatch)
    tok1 = create_access_token(USER_1, settings)
    cookies1 = {settings.cookie_name: tok1}
    good_headers = {"Origin": "http://localhost:5173"}
    bad_headers = {"Origin": "https://evil.example.com"}

    url_own = f"/api/v1/workspaces/{WS_A}/messages/{MSG_A1_ASSISTANT}/feedback"
    url_user_msg = f"/api/v1/workspaces/{WS_A}/messages/{MSG_A1_USER}/feedback"
    url_other_user_same_ws = f"/api/v1/workspaces/{WS_A}/messages/{MSG_A2_ASSISTANT}/feedback"
    url_other_ws = f"/api/v1/workspaces/{WS_B}/messages/{MSG_B2_ASSISTANT}/feedback"
    url_missing = f"/api/v1/workspaces/{WS_A}/messages/{uuid4()}/feedback"

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # 1. Missing auth -> 401
        r_unauth_post = await client.post(url_own, json={"rating": "up"}, headers=good_headers)
        assert r_unauth_post.status_code == 401
        r_unauth_del = await client.delete(url_own, headers=good_headers)
        assert r_unauth_del.status_code == 401

        # 2. Cross-origin CSRF with cookie -> 403
        r_csrf_post = await client.post(
            url_own, json={"rating": "up"}, cookies=cookies1, headers=bad_headers
        )
        assert r_csrf_post.status_code == 403
        assert r_csrf_post.json()["error"]["code"] == "CSRF_ORIGIN_MISMATCH"
        r_csrf_del = await client.delete(url_own, cookies=cookies1, headers=bad_headers)
        assert r_csrf_del.status_code == 403

        # 3. Cross-user same-workspace, cross-workspace, and missing IDs -> uniform 404
        for cross_url in (url_other_user_same_ws, url_other_ws, url_missing):
            rp = await client.post(
                cross_url, json={"rating": "up"}, cookies=cookies1, headers=good_headers
            )
            assert rp.status_code == 404
            rd = await client.delete(cross_url, cookies=cookies1, headers=good_headers)
            assert rd.status_code == 404

        # Cross-tenant probing of USER_1's user-role message by USER_2 also yields 404 (not 422!)
        tok2 = create_access_token(USER_2, settings)
        r_probe = await client.post(
            url_user_msg,
            json={"rating": "up"},
            cookies={settings.cookie_name: tok2},
            headers=good_headers,
        )
        assert r_probe.status_code == 404

        # 4. Authorized user-role message -> 422 INVALID_FEEDBACK_TARGET
        r_user_post = await client.post(
            url_user_msg, json={"rating": "up"}, cookies=cookies1, headers=good_headers
        )
        assert r_user_post.status_code == 422
        assert r_user_post.json()["error"]["code"] == "INVALID_FEEDBACK_TARGET"
        r_user_del = await client.delete(url_user_msg, cookies=cookies1, headers=good_headers)
        assert r_user_del.status_code == 422
        assert r_user_del.json()["error"]["code"] == "INVALID_FEEDBACK_TARGET"

        # 5. Schema rejects invalid ratings, oversized reasons, and extra forbidden fields -> 422
        r_bad_rating = await client.post(
            url_own, json={"rating": "neutral"}, cookies=cookies1, headers=good_headers
        )
        assert r_bad_rating.status_code == 422

        r_long_reason = await client.post(
            url_own,
            json={"rating": "down", "reason": "x" * 1001},
            cookies=cookies1,
            headers=good_headers,
        )
        assert r_long_reason.status_code == 422

        for forbidden_payload in (
            {"rating": "up", "trace_id": SECRET_TRACE_ID},
            {"rating": "up", "user_id": str(USER_2)},
            {"rating": "up", "conversation_id": str(CONV_A1)},
            {"rating": "up", "workspace_id": str(WS_B)},
        ):
            r_extra = await client.post(
                url_own, json=forbidden_payload, cookies=cookies1, headers=good_headers
            )
            assert r_extra.status_code == 422

        assert repo.rows == {}
