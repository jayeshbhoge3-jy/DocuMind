"""Live PostgreSQL integration tests for Slice 8.3 (FR-13 User Feedback)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from sqlalchemy import delete, event, text
from sqlalchemy.exc import IntegrityError

from documind.api.app import create_app
from documind.api.documents import get_object_store
from documind.core.errors import NotFoundError, ValidationError
from documind.core.settings import Settings, get_settings
from documind.domain.fakes import FakeLLM, FakeReranker
from documind.domain.ports import ObjectStore, VectorStore
from documind.ingestion.pipeline import process_ingestion_job
from documind.observability import LangfuseTracer, to_w3c_trace_id
from documind.services.feedback_service import (
    FEEDBACK_SCORE_NAME,
    FEEDBACK_STATUS_SCORE_NAME,
    FeedbackService,
)
from documind.storage.conversation_repository import ConversationRepository
from documind.storage.database import get_engine, get_session_factory
from documind.storage.feedback_repository import FeedbackRepository
from documind.storage.models import (
    ConversationModel,
    FeedbackModel,
    MembershipModel,
    MessageModel,
    UserModel,
    WorkspaceModel,
)
from documind.storage.repositories import JobRepository
from tests.doc_builders import build_docx

pytestmark = pytest.mark.integration
_ORIGIN = {"Origin": "http://localhost:8080"}


async def _register_and_create_ws(client: AsyncClient, email: str, ws_name: str) -> str:
    reg = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "strong-password-123"},
        headers=_ORIGIN,
    )
    assert reg.status_code == 201
    ws = await client.post("/api/v1/workspaces", json={"name": ws_name}, headers=_ORIGIN)
    assert ws.status_code == 201
    return str(ws.json()["id"])


async def _upload_and_index_docx(
    client: AsyncClient,
    *,
    ws_id: str,
    filename: str,
    sections: list[tuple[str, str | list[list[str]]]],
    object_store: ObjectStore,
    vector_store: VectorStore,
) -> str:
    content = build_docx(sections)
    up = await client.post(
        f"/api/v1/workspaces/{ws_id}/documents",
        files=[
            (
                "files",
                (
                    filename,
                    content,
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                ),
            )
        ],
        headers=_ORIGIN,
    )
    assert up.status_code == 202
    doc_id = str(up.json()["documents"][0]["document_id"])

    factory = get_session_factory()
    settings = get_settings()
    async with factory() as session:
        job = await JobRepository(session).claim_next_job("feedback-e2e-worker", 180)
    assert job is not None
    await process_ingestion_job(
        job,
        worker_id="feedback-e2e-worker",
        session_factory=factory,
        object_store=object_store,
        settings=settings,
        vector_store=vector_store,
    )
    return doc_id


def _wire_test_app(
    *,
    object_store: ObjectStore,
    vector_store: VectorStore,
    llm: Any,
    tracer: Any = None,
) -> Any:
    app = create_app()
    app.dependency_overrides[get_object_store] = lambda: object_store
    app.state.vector_store = vector_store
    app.state.reranker = FakeReranker(lexical_overlap=True)
    app.state.llm = llm
    if tracer is not None:
        app.state.tracer = tracer
    return app


async def test_feedback_repository_live_postgres_upsert_concurrency_delete_and_constraints(
    db_env: str,
) -> None:
    """Verify real PostgreSQL SQL upsert, row id/timestamp preservation, concurrency, and FKs."""
    _ = db_env
    factory = get_session_factory()
    repo = FeedbackRepository(factory)
    conv_repo = ConversationRepository(factory)

    user_a = uuid4()
    user_b = uuid4()
    user_c = uuid4()
    ws_a = uuid4()
    ws_b = uuid4()
    conv_a = uuid4()
    conv_empty = uuid4()
    conv_b = uuid4()

    msg_a_user = uuid4()
    msg_a_asst_1 = uuid4()
    msg_a_asst_2_legacy = uuid4()
    msg_b_asst = uuid4()
    trace_a = str(uuid4())

    async with factory() as session, session.begin():
        session.add_all(
            [
                UserModel(id=user_a, email="fb_repo_a@example.com", password_hash="h"),
                UserModel(id=user_b, email="fb_repo_b@example.com", password_hash="h"),
                UserModel(id=user_c, email="fb_repo_c@example.com", password_hash="h"),
            ]
        )
        await session.flush()
        session.add_all(
            [
                WorkspaceModel(id=ws_a, owner_id=user_a, name="FB WS A"),
                WorkspaceModel(id=ws_b, owner_id=user_b, name="FB WS B"),
            ]
        )
        await session.flush()
        session.add_all(
            [
                MembershipModel(workspace_id=ws_a, user_id=user_a, role="owner"),
                # User B belongs to WS A too, proving conversation-level ownership still blocks
                MembershipModel(workspace_id=ws_a, user_id=user_b, role="member"),
                MembershipModel(workspace_id=ws_b, user_id=user_b, role="owner"),
            ]
        )
        await session.flush()
        session.add_all(
            [
                ConversationModel(id=conv_a, workspace_id=ws_a, user_id=user_a, title="Conv A"),
                ConversationModel(id=conv_empty, workspace_id=ws_a, user_id=user_a, title="Empty"),
                ConversationModel(id=conv_b, workspace_id=ws_b, user_id=user_b, title="Conv B"),
            ]
        )
        await session.flush()
        session.add_all(
            [
                MessageModel(
                    id=msg_a_user,
                    conversation_id=conv_a,
                    seq=1,
                    role="user",
                    content="Question 1",
                ),
                MessageModel(
                    id=msg_a_asst_1,
                    conversation_id=conv_a,
                    seq=2,
                    role="assistant",
                    content="Answer 1",
                    trace_id=trace_a,
                ),
                MessageModel(
                    id=msg_a_asst_2_legacy,
                    conversation_id=conv_a,
                    seq=3,
                    role="assistant",
                    content="Legacy answer without trace",
                    trace_id=None,
                ),
                MessageModel(
                    id=msg_b_asst,
                    conversation_id=conv_b,
                    seq=1,
                    role="assistant",
                    content="Tenant B answer",
                ),
            ]
        )

    # 1. Live PG insert & verify actual SQL table contents
    sub1 = await repo.upsert_feedback(
        workspace_id=ws_a,
        user_id=user_a,
        message_id=msg_a_asst_1,
        rating="up",
        reason="Accurate summary",
    )
    assert sub1.conversation_id == conv_a
    assert sub1.trace_id == trace_a
    assert sub1.feedback.rating == "up"
    assert sub1.feedback.reason == "Accurate summary"

    # 2. Upsert rating change + reason update preserves feedback.id & original created_at
    await asyncio.sleep(0.02)
    sub2 = await repo.upsert_feedback(
        workspace_id=ws_a,
        user_id=user_a,
        message_id=msg_a_asst_1,
        rating="down",
        reason="Updated note",
    )
    assert sub2.feedback.id == sub1.feedback.id
    assert sub2.feedback.created_at == sub1.feedback.created_at
    assert sub2.feedback.rating == "down"
    assert sub2.feedback.reason == "Updated note"

    # Also rate second (legacy NULL trace) assistant message
    sub_legacy = await repo.upsert_feedback(
        workspace_id=ws_a,
        user_id=user_a,
        message_id=msg_a_asst_2_legacy,
        rating="up",
        reason=None,
    )
    assert sub_legacy.trace_id is None

    async with factory() as session:
        rows = (
            await session.execute(
                text(
                    "SELECT id, message_id, user_id, rating, reason, created_at "
                    "FROM feedback WHERE user_id = :uid ORDER BY created_at ASC"
                ),
                {"uid": user_a},
            )
        ).all()
        assert len(rows) == 2

    # 3. Concurrent duplicate submissions for the same (message_id, user_id)
    results = await asyncio.gather(
        *[
            repo.upsert_feedback(
                workspace_id=ws_a,
                user_id=user_a,
                message_id=msg_a_asst_1,
                rating=("up" if i % 2 == 0 else "down"),
                reason=f"Concurrent update {i}",
            )
            for i in range(6)
        ]
    )
    assert len(results) == 6
    assert {r.feedback.id for r in results} == {sub1.feedback.id}
    assert {r.feedback.created_at for r in results} == {sub1.feedback.created_at}

    # 4. Ownership, workspace isolation, non-member, and assistant-only guards
    with pytest.raises(NotFoundError):
        await repo.upsert_feedback(
            workspace_id=ws_a,
            user_id=user_b,  # same workspace, does NOT own conv_a
            message_id=msg_a_asst_1,
            rating="up",
        )
    with pytest.raises(NotFoundError):
        await repo.upsert_feedback(
            workspace_id=ws_a,
            user_id=user_c,  # non-member
            message_id=msg_a_asst_1,
            rating="up",
        )
    with pytest.raises(NotFoundError):
        await repo.upsert_feedback(
            workspace_id=ws_b,
            user_id=user_a,  # wrong workspace
            message_id=msg_b_asst,
            rating="up",
        )
    with pytest.raises(ValidationError) as exc_info:
        await repo.upsert_feedback(
            workspace_id=ws_a,
            user_id=user_a,
            message_id=msg_a_user,
            rating="up",
        )
    assert exc_info.value.code == "INVALID_FEEDBACK_TARGET"

    # Also verify cross-user probing of user-role message still yields 404 (not 422)
    with pytest.raises(NotFoundError):
        await repo.upsert_feedback(
            workspace_id=ws_a,
            user_id=user_b,
            message_id=msg_a_user,
            rating="up",
        )

    # 5. Batched hydration + zero cross-user leakage + empty conversation
    hydrated_a = await repo.get_feedback_map_for_messages(
        workspace_id=ws_a,
        user_id=user_a,
        message_ids=[msg_a_asst_1, msg_a_asst_2_legacy, msg_a_user],
    )
    assert set(hydrated_a.keys()) == {msg_a_asst_1, msg_a_asst_2_legacy}

    hydrated_b_same_ws = await repo.get_feedback_map_for_messages(
        workspace_id=ws_a,
        user_id=user_b,
        message_ids=[msg_a_asst_1, msg_a_asst_2_legacy],
    )
    assert hydrated_b_same_ws == {}

    empty_summary, empty_msgs = await conv_repo.get_conversation_detail(
        workspace_id=ws_a,
        user_id=user_a,
        conversation_id=conv_empty,
    )
    assert empty_summary.message_count == 0
    assert empty_msgs == []

    # 6. Service-level rollback / validation check does not write on invalid input
    service = FeedbackService(feedback_repo=repo)
    with pytest.raises(ValidationError):
        await service.submit_feedback(
            workspace_id=ws_a,
            user_id=user_a,
            message_id=msg_a_asst_1,
            rating="invalid",
        )

    # 7. DB-level CHECK & UNIQUE constraint enforcement in live PostgreSQL
    async with factory() as session:
        with pytest.raises(IntegrityError):
            session.add(
                FeedbackModel(
                    message_id=msg_a_asst_1,
                    user_id=user_a,
                    rating="up",
                )
            )
            await session.commit()
        await session.rollback()

        with pytest.raises(IntegrityError):
            session.add(
                FeedbackModel(
                    message_id=msg_b_asst,
                    user_id=user_b,
                    rating="neutral",
                )
            )
            await session.commit()
        await session.rollback()

    # 8. Delete + returned internal metadata + idempotent repeat delete
    deleted = await repo.delete_feedback(
        workspace_id=ws_a,
        user_id=user_a,
        message_id=msg_a_asst_1,
    )
    assert deleted is not None
    assert deleted.id == sub1.feedback.id
    assert deleted.message_id == msg_a_asst_1
    assert deleted.conversation_id == conv_a
    assert deleted.created_at == sub1.feedback.created_at
    assert deleted.trace_id == trace_a

    deleted_again = await repo.delete_feedback(
        workspace_id=ws_a,
        user_id=user_a,
        message_id=msg_a_asst_1,
    )
    assert deleted_again is None

    # 9. Foreign-key ON DELETE CASCADE when deleting parent conversation removes remaining feedback
    async with factory() as session, session.begin():
        await session.execute(delete(ConversationModel).where(ConversationModel.id == conv_a))
    async with factory() as session:
        remaining = (
            await session.execute(
                text("SELECT COUNT(*) FROM feedback WHERE message_id = :mid"),
                {"mid": msg_a_asst_2_legacy},
            )
        ).scalar_one()
        assert int(remaining) == 0


async def test_feedback_api_e2e_auth_csrf_isolation_and_hydration(
    db_env: str,
    monkeypatch: pytest.MonkeyPatch,
    object_store: ObjectStore,
    vector_store: VectorStore,
) -> None:
    """Exercise FastAPI feedback + conversation hydration end-to-end against documind_test."""
    _ = db_env
    monkeypatch.setenv("EMBEDDING_PROVIDER", "fake")
    monkeypatch.setenv("RERANKER_PROVIDER", "fake")
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    get_settings.cache_clear()

    llm = FakeLLM(
        responses=[
            "Reimbursements must be submitted within 30 calendar days [1].",
            "Hotel receipts over 25 dollars need itemized invoices [1].",
        ]
    )
    app = _wire_test_app(object_store=object_store, vector_store=vector_store, llm=llm)

    async with (
        AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost:8080") as client_a,
        AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost:8080") as client_b,
        AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost:8080") as anon,
    ):
        ws_a = await _register_and_create_ws(client_a, "fb_e2e_a@example.com", "FB E2E A")
        ws_b = await _register_and_create_ws(client_b, "fb_e2e_b@example.com", "FB E2E B")

        await _upload_and_index_docx(
            client_a,
            ws_id=ws_a,
            filename="expense-policy.docx",
            sections=[
                ("heading1", "Expense Rules"),
                (
                    "p",
                    "Employees must submit reimbursement claims within 30 calendar days. "
                    "Hotel receipts above 25 dollars require itemized invoices.",
                ),
            ],
            object_store=object_store,
            vector_store=vector_store,
        )

        # Turn 1 + Turn 2 via real POST /chat
        chat1 = await client_a.post(
            f"/api/v1/workspaces/{ws_a}/chat",
            json={"question": "How many days to submit expenses?"},
            headers={**_ORIGIN, "Idempotency-Key": "fb-turn-1"},
        )
        assert chat1.status_code == 200
        chat1_body = chat1.json()
        conv_id = chat1_body["conversation_id"]
        asst_msg_1 = chat1_body["message_id"]
        secret_trace_1 = chat1_body["trace_id"]
        assert secret_trace_1 is not None

        chat2 = await client_a.post(
            f"/api/v1/workspaces/{ws_a}/chat",
            json={"question": "What about hotel receipts?", "conversation_id": conv_id},
            headers={**_ORIGIN, "Idempotency-Key": "fb-turn-2"},
        )
        assert chat2.status_code == 200

        # Fetch conversation detail to inspect user & assistant message IDs
        detail_before = await client_a.get(f"/api/v1/workspaces/{ws_a}/conversations/{conv_id}")
        assert detail_before.status_code == 200
        msgs_before = detail_before.json()["messages"]
        assert [m["seq"] for m in msgs_before] == [1, 2, 3, 4]
        user_msg_1 = msgs_before[0]["id"]
        asst_msg_2 = msgs_before[3]["id"]
        assert msgs_before[1]["id"] == asst_msg_1
        assert all(m["feedback"] is None for m in msgs_before)

        fb_url = f"/api/v1/workspaces/{ws_a}/messages/{asst_msg_1}/feedback"

        # 1. Auth (401) & CSRF (403)
        unauth = await anon.post(fb_url, json={"rating": "up"}, headers=_ORIGIN)
        assert unauth.status_code == 401
        bad_csrf_post = await client_a.post(
            fb_url,
            json={"rating": "up"},
            headers={"Origin": "https://evil.example.com"},
        )
        assert bad_csrf_post.status_code == 403
        assert bad_csrf_post.json()["error"]["code"] == "CSRF_ORIGIN_MISMATCH"
        bad_csrf_del = await client_a.delete(
            fb_url,
            headers={"Origin": "https://evil.example.com"},
        )
        assert bad_csrf_del.status_code == 403

        # 2. Strict validation & extra field rejection
        assert (
            await client_a.post(
                fb_url,
                json={"rating": "up", "trace_id": "forged"},
                headers=_ORIGIN,
            )
        ).status_code == 422
        assert (
            await client_a.post(
                fb_url,
                json={"rating": "up", "user_id": str(uuid4())},
                headers=_ORIGIN,
            )
        ).status_code == 422
        assert (
            await client_a.post(
                fb_url,
                json={"rating": "sideways"},
                headers=_ORIGIN,
            )
        ).status_code == 422
        assert (
            await client_a.post(
                fb_url,
                json={"rating": "down", "reason": "x" * 1001},
                headers=_ORIGIN,
            )
        ).status_code == 422

        # User-role message returns 422 INVALID_FEEDBACK_TARGET for owner
        user_target_res = await client_a.post(
            f"/api/v1/workspaces/{ws_a}/messages/{user_msg_1}/feedback",
            json={"rating": "up"},
            headers=_ORIGIN,
        )
        assert user_target_res.status_code == 422
        assert user_target_res.json()["error"]["code"] == "INVALID_FEEDBACK_TARGET"

        # 3. Cross-tenant & cross-workspace access always indistinguishable 404
        for target_id in (asst_msg_1, user_msg_1, str(uuid4())):
            res_cross_ws = await client_b.post(
                f"/api/v1/workspaces/{ws_a}/messages/{target_id}/feedback",
                json={"rating": "up"},
                headers=_ORIGIN,
            )
            assert res_cross_ws.status_code == 404
            res_wrong_ws = await client_a.post(
                f"/api/v1/workspaces/{ws_b}/messages/{target_id}/feedback",
                json={"rating": "up"},
                headers=_ORIGIN,
            )
            assert res_wrong_ws.status_code == 404

        # 4. Authenticated POST upsert & public hygiene
        post1 = await client_a.post(
            fb_url,
            json={"rating": "up", "reason": "  \t  "},
            headers=_ORIGIN,
        )
        assert post1.status_code == 200
        body1 = post1.json()
        assert set(body1.keys()) == {"id", "message_id", "rating", "reason", "created_at"}
        assert body1["message_id"] == asst_msg_1
        assert body1["rating"] == "up"
        assert body1["reason"] is None
        assert secret_trace_1 not in post1.text

        post2 = await client_a.post(
            fb_url,
            json={"rating": "down", "reason": "  Needs citation link  "},
            headers=_ORIGIN,
        )
        assert post2.status_code == 200
        body2 = post2.json()
        assert body2["id"] == body1["id"]
        assert body2["created_at"] == body1["created_at"]
        assert body2["rating"] == "down"
        assert body2["reason"] == "Needs citation link"

        # 5. Conversation hydration query count check (bounded single feedback query; no N+1)
        sync_engine = get_engine().sync_engine
        feedback_selects: list[str] = []

        def _capture_sql(
            _conn: Any,
            _cursor: Any,
            statement: str,
            _params: Any,
            _context: Any,
            _executemany: bool,
        ) -> None:
            if "FROM feedback" in statement:
                feedback_selects.append(statement)

        event.listen(sync_engine, "before_cursor_execute", _capture_sql)
        try:
            detail_after = await client_a.get(f"/api/v1/workspaces/{ws_a}/conversations/{conv_id}")
        finally:
            event.remove(sync_engine, "before_cursor_execute", _capture_sql)

        assert detail_after.status_code == 200
        assert len(feedback_selects) == 1
        msgs_after = detail_after.json()["messages"]
        assert [m["seq"] for m in msgs_after] == [1, 2, 3, 4]
        assert msgs_after[0]["feedback"] is None
        assert msgs_after[1]["feedback"] == body2
        assert msgs_after[2]["feedback"] is None
        assert msgs_after[3]["feedback"] is None
        assert asst_msg_2 == msgs_after[3]["id"]

        # Verify load_snapshot & LLM prompt history remain completely unaffected by feedback
        conv_repo = ConversationRepository(get_session_factory())
        snapshot_msgs, max_seq = await conv_repo.load_snapshot(
            workspace_id=UUID(ws_a),
            user_id=await _get_user_id("fb_e2e_a@example.com"),
            conversation_id=UUID(conv_id),
        )
        assert max_seq == 4
        assert all(m.feedback is None for m in snapshot_msgs)

        # 6. Idempotent DELETE & re-hydration shows feedback: null
        del1 = await client_a.delete(fb_url, headers=_ORIGIN)
        assert del1.status_code == 204
        del2 = await client_a.delete(fb_url, headers=_ORIGIN)
        assert del2.status_code == 204

        detail_after_del = await client_a.get(f"/api/v1/workspaces/{ws_a}/conversations/{conv_id}")
        assert detail_after_del.status_code == 200
        assert all(m["feedback"] is None for m in detail_after_del.json()["messages"])


async def _get_user_id(email: str) -> UUID:
    factory = get_session_factory()
    async with factory() as session:
        uid = (
            await session.execute(
                text("SELECT id FROM users WHERE lower(email) = lower(:email)"),
                {"email": email},
            )
        ).scalar_one()
        return UUID(str(uid))


async def test_feedback_e2e_with_real_langfuse_sdk_mock_transport_and_isolation(
    db_env: str,
    monkeypatch: pytest.MonkeyPatch,
    object_store: ObjectStore,
    vector_store: VectorStore,
) -> None:
    """Verify live PG + FastAPI + Langfuse 5.3.0 mock transport (including 404 delete lag)."""
    _ = db_env
    monkeypatch.setenv("EMBEDDING_PROVIDER", "fake")
    monkeypatch.setenv("RERANKER_PROVIDER", "fake")
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    get_settings.cache_clear()

    captured_requests: list[tuple[str, str, bytes]] = []
    delete_returns_404 = False

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append((request.method, request.url.path, request.content))
        if request.method == "POST" and request.url.path == "/api/public/scores":
            return httpx.Response(200, json={"accepted": 1, "rejected": 0, "errors": []})
        if request.method == "DELETE" and request.url.path.startswith("/api/public/scores/"):
            if delete_returns_404:
                return httpx.Response(404, json={"message": "Score not yet indexed"})
            return httpx.Response(204)
        return httpx.Response(200, json={})

    httpx_client = httpx.Client(transport=httpx.MockTransport(_handler))
    exporter = InMemorySpanExporter()
    isolated_tp = TracerProvider()
    lf_settings = Settings(
        _env_file=None,
        database_url="postgresql+asyncpg://u:p@localhost:5433/db",
        jwt_secret="integration-test-jwt-secret-32-bytes-minimum",
        embedding_provider="fake",
        llm_provider="fake",
        reranker_provider="fake",
        langfuse_enabled=True,
        langfuse_public_key="pk-lf-int-feedback",
        langfuse_secret_key="sk-lf-int-feedback",
        langfuse_base_url="https://langfuse.invalid",
        langfuse_flush_timeout_seconds=2.0,
    )
    tracer = LangfuseTracer.from_settings(
        lf_settings,
        span_exporter=exporter,
        tracer_provider=isolated_tp,
        httpx_client=httpx_client,
    )

    llm = FakeLLM(responses=["The SLA response target is 15 minutes [1]."])
    app = _wire_test_app(
        object_store=object_store,
        vector_store=vector_store,
        llm=llm,
        tracer=tracer,
    )

    canary_question = "CANARY_LIVE_QUESTION_SECRET"
    canary_reason = "CANARY_LIVE_REASON_SECRET"

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://localhost:8080"
        ) as client:
            ws_id = await _register_and_create_ws(client, "fb_lf@example.com", "FB Langfuse WS")
            await _upload_and_index_docx(
                client,
                ws_id=ws_id,
                filename="sla.docx",
                sections=[
                    ("heading1", "SLA"),
                    ("p", "Our guaranteed SLA response target is 15 minutes for all tickets."),
                ],
                object_store=object_store,
                vector_store=vector_store,
            )

            chat_res = await client.post(
                f"/api/v1/workspaces/{ws_id}/chat",
                json={"question": canary_question},
                headers={**_ORIGIN, "Idempotency-Key": "fb-lf-1"},
            )
            assert chat_res.status_code == 200
            chat_json = chat_res.json()
            conv_id = chat_json["conversation_id"]
            msg_id = chat_json["message_id"]
            trace_id = chat_json["trace_id"]
            assert trace_id is not None

            fb_url = f"/api/v1/workspaces/{ws_id}/messages/{msg_id}/feedback"
            post_up = await client.post(fb_url, json={"rating": "up"}, headers=_ORIGIN)
            assert post_up.status_code == 200
            fb_row_id = post_up.json()["id"]
            fb_created_at = post_up.json()["created_at"]

            post_down = await client.post(
                fb_url,
                json={"rating": "down", "reason": canary_reason},
                headers=_ORIGIN,
            )
            assert post_down.status_code == 200
            assert post_down.json()["id"] == fb_row_id
            assert post_down.json()["created_at"] == fb_created_at

            # Simulate Langfuse 404 ingestion-lag race during DELETE
            delete_returns_404 = True
            del_res = await client.delete(fb_url, headers=_ORIGIN)
            assert del_res.status_code == 204

            # PostgreSQL stays strictly deleted and hydrated null despite Langfuse 404
            detail = await client.get(f"/api/v1/workspaces/{ws_id}/conversations/{conv_id}")
            assert detail.status_code == 200
            assert all(m["feedback"] is None for m in detail.json()["messages"])
    finally:
        await tracer.aclose()
        httpx_client.close()

    score_events: list[Mapping[str, Any]] = []
    delete_paths: list[str] = []
    for method, path, raw_content in captured_requests:
        if method == "POST" and path == "/api/public/scores":
            payload = json.loads(raw_content.decode("utf-8"))
            if isinstance(payload, list):
                score_events.extend(payload)
            elif isinstance(payload, dict) and isinstance(payload.get("batch"), list):
                score_events.extend(payload["batch"])
            elif isinstance(payload, dict):
                score_events.append(payload)
        elif method == "DELETE":
            delete_paths.append(path)

    expected_w3c = to_w3c_trace_id(trace_id)
    assert f"/api/public/scores/fb-{fb_row_id}" in delete_paths

    numeric_scores = [e for e in score_events if e.get("name") == FEEDBACK_SCORE_NAME]
    status_scores = [e for e in score_events if e.get("name") == FEEDBACK_STATUS_SCORE_NAME]
    assert [(s["value"], s["id"]) for s in numeric_scores] == [
        (1.0, f"fb-{fb_row_id}"),
        (0.0, f"fb-{fb_row_id}"),
    ]
    assert numeric_scores[0]["timestamp"] == numeric_scores[1]["timestamp"]
    assert all(s["traceId"] == expected_w3c for s in numeric_scores)
    assert [s["value"] for s in status_scores] == ["up", "down", "withdrawn"]

    # Zero leaks of reason text, question, or answers anywhere in Langfuse wire requests
    serialized_wire = json.dumps(score_events)
    assert canary_reason not in serialized_wire
    assert canary_question not in serialized_wire
    assert "15 minutes" not in serialized_wire
