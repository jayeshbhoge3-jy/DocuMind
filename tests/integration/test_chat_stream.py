"""End-to-end PostgreSQL + SSE integration tests for Phase 7 Slice 7.2 streaming chat."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from typing import Any
from uuid import UUID, uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text

from documind.api.app import create_app, lifespan
from documind.api.documents import get_object_store
from documind.core.errors import ServiceUnavailableError
from documind.core.logging import setup_logging
from documind.core.settings import Settings, get_settings
from documind.domain.fakes import FakeLLM, FakeReranker
from documind.domain.models import (
    ContextPassageDTO,
    LLMCompletionDTO,
    LLMStreamChunkDTO,
    LLMUsageDTO,
    RerankedSearchResultDTO,
)
from documind.domain.ports import ObjectStore, VectorStore
from documind.ingestion.pipeline import process_ingestion_job
from documind.rag.llm import build_rewrite_llm
from documind.rag.prompts import NO_EVIDENCE_TEXT
from documind.rag.rewrite import derive_rewrite_reservation_key
from documind.services.chat_service import ChatService
from documind.storage.conversation_repository import ConversationRepository
from documind.storage.database import get_session_factory
from documind.storage.idempotency_repository import HttpIdempotencyRepository
from documind.storage.quota_repository import UsageQuotaRepository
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
        job = await JobRepository(session).claim_next_job("phase7-stream-worker", 180)
    assert job is not None
    await process_ingestion_job(
        job,
        worker_id="phase7-stream-worker",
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
    rewrite_llm: Any = None,
) -> Any:
    app = create_app()
    app.dependency_overrides[get_object_store] = lambda: object_store
    app.state.vector_store = vector_store
    app.state.reranker = FakeReranker(lexical_overlap=True)
    app.state.llm = llm
    app.state.rewrite_llm = rewrite_llm
    return app


async def _collect_sse_frames(resp: Any) -> tuple[list[tuple[str, dict[str, Any]]], list[str]]:
    """Incrementally parse SSE events and comment lines from an open httpx response."""
    events: list[tuple[str, dict[str, Any]]] = []
    comments: list[str] = []
    cur_event: str | None = None
    data_lines: list[str] = []

    async for line in resp.aiter_lines():
        if line == "":
            if cur_event is not None and data_lines:
                payload = json.loads("\n".join(data_lines))
                events.append((cur_event, payload))
            cur_event = None
            data_lines = []
        elif line.startswith(":"):
            comments.append(line)
        elif line.startswith("event:"):
            cur_event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].lstrip())

    return events, comments


async def _assert_quota_invariants(user_id: UUID) -> tuple[int, int]:
    """Assert PostgreSQL daily_token_usage aggregates match SUM(token_reservations)."""
    factory = get_session_factory()
    async with factory() as session:
        row = (
            await session.execute(
                text(
                    """
                    SELECT
                        d.used_tokens,
                        d.reserved_tokens,
                        COALESCE(SUM(r.actual_tokens) FILTER (WHERE r.status = 'settled'), 0)
                            AS sum_settled,
                        COALESCE(
                            SUM(r.reserved_tokens) FILTER (
                                WHERE r.status IN ('reserved', 'dispatched')
                            ),
                            0
                        ) AS sum_active
                    FROM daily_token_usage d
                    LEFT JOIN token_reservations r
                      ON r.user_id = d.user_id AND r.usage_date = d.usage_date
                    WHERE d.user_id = :uid
                    GROUP BY d.user_id, d.usage_date, d.used_tokens, d.reserved_tokens
                    """
                ),
                {"uid": user_id},
            )
        ).one()
        assert int(row.used_tokens) == int(row.sum_settled)
        assert int(row.reserved_tokens) == int(row.sum_active)
        return int(row.used_tokens), int(row.reserved_tokens)


async def _get_user_id_by_email(email: str) -> UUID:
    factory = get_session_factory()
    async with factory() as session:
        uid = (
            await session.execute(
                text("SELECT id FROM users WHERE email = :email"),
                {"email": email},
            )
        ).scalar_one()
        return UUID(str(uid))


def _set_providers_env(monkeypatch: pytest.MonkeyPatch, **overrides: str) -> None:
    monkeypatch.setenv("EMBEDDING_PROVIDER", "fake")
    monkeypatch.setenv("RERANKER_PROVIDER", "fake")
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    for k, v in overrides.items():
        monkeypatch.setenv(k, v)
    get_settings.cache_clear()


async def test_stream_grounded_order_keepalive_replay_conflict_and_isolation(
    db_env: str,
    monkeypatch: pytest.MonkeyPatch,
    object_store: ObjectStore,
    vector_store: VectorStore,
) -> None:
    """Covers tests 1-4, 9, 14-16, 18 (partial pre-flight), and 19."""
    _set_providers_env(monkeypatch, SSE_KEEPALIVE_INTERVAL_SECONDS="1.0")

    llm1 = FakeLLM(
        responses=[
            "Reimbursements must be submitted within 30 days — café € résumé [1].",
        ],
        usage=(120, 18, 138),
        chunk_delay_seconds=0.3,
        emit_separate_usage_chunk=True,
    )
    app1 = _wire_test_app(
        object_store=object_store,
        vector_store=vector_store,
        llm=llm1,
        rewrite_llm=FakeLLM(),
    )

    async with (
        AsyncClient(
            transport=ASGITransport(app=app1), base_url="http://localhost:8080"
        ) as client_a,
        AsyncClient(
            transport=ASGITransport(app=app1), base_url="http://localhost:8080"
        ) as client_b,
        AsyncClient(
            transport=ASGITransport(app=app1), base_url="http://localhost:8080"
        ) as anon_client,
    ):
        ws_a = await _register_and_create_ws(client_a, "stream_a@example.com", "StreamWS-A")
        ws_b = await _register_and_create_ws(client_b, "stream_b@example.com", "StreamWS-B")
        uid_a = await _get_user_id_by_email("stream_a@example.com")

        doc_id = await _upload_and_index_docx(
            client_a,
            ws_id=ws_a,
            filename="travel-policy.docx",
            sections=[
                ("heading1", "Travel Policy"),
                ("p", "Reimbursements must be submitted within 30 calendar days."),
            ],
            object_store=object_store,
            vector_store=vector_store,
        )

        # Pre-flight 401 unauthenticated
        unauth = await anon_client.post(
            f"/api/v1/workspaces/{ws_a}/chat/stream",
            json={"question": "What is the reimbursement deadline?"},
            headers={**_ORIGIN, "Idempotency-Key": "unauth-1"},
        )
        assert unauth.status_code == 401

        # Pre-flight 403 CSRF bad origin
        bad_csrf = await client_a.post(
            f"/api/v1/workspaces/{ws_a}/chat/stream",
            json={"question": "What is the reimbursement deadline?"},
            headers={"Origin": "https://evil.example", "Idempotency-Key": "csrf-1"},
        )
        assert bad_csrf.status_code == 403

        # Pre-flight 422 missing / blank Idempotency-Key and empty question
        missing_key = await client_a.post(
            f"/api/v1/workspaces/{ws_a}/chat/stream",
            json={"question": "What is the reimbursement deadline?"},
            headers=_ORIGIN,
        )
        assert missing_key.status_code == 422
        assert missing_key.json()["error"]["code"] == "MISSING_IDEMPOTENCY_KEY"

        bad_body = await client_a.post(
            f"/api/v1/workspaces/{ws_a}/chat/stream",
            json={"question": "   "},
            headers={**_ORIGIN, "Idempotency-Key": "empty-q"},
        )
        assert bad_body.status_code == 422

        # Pre-flight 404 cross-tenant workspace isolation
        cross_ws = await client_b.post(
            f"/api/v1/workspaces/{ws_a}/chat/stream",
            json={"question": "What is the reimbursement deadline?"},
            headers={**_ORIGIN, "Idempotency-Key": "cross-ws-1"},
        )
        assert cross_ws.status_code == 404

        # Grounded SSE streaming turn (slow chunks trigger incremental tokens + UTF-8 + usage)
        key1 = f"stream-turn1-{uuid4()}"
        async with client_a.stream(
            "POST",
            f"/api/v1/workspaces/{ws_a}/chat/stream",
            json={"question": "What is the reimbursement deadline?"},
            headers={**_ORIGIN, "Idempotency-Key": key1},
        ) as resp:
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("text/event-stream")
            assert "no-cache" in resp.headers["cache-control"]
            assert resp.headers["x-accel-buffering"] == "no"
            assert resp.headers.get("x-request-id")
            events, _comments = await _collect_sse_frames(resp)

        names = [e[0] for e in events]
        assert names[0] == "meta"
        assert events[0][1]["mode"] == "stream"
        trace_id = events[0][1]["trace_id"]
        assert isinstance(trace_id, str) and str(UUID(trace_id)) == trace_id
        assert "status" in names
        stages = [p["stage"] for n, p in events if n == "status"]
        assert stages == ["retrieving", "reranking", "generating"]
        token_chunks = [p["text"] for n, p in events if n == "token"]
        assert len(token_chunks) > 1  # incremental, not buffered dump
        assembled = "".join(token_chunks)
        assert assembled == "Reimbursements must be submitted within 30 days — café € résumé [1]."
        assert names[-2:] == ["citations", "done"]

        citations_ev = events[-2][1]
        assert citations_ev["insufficient_evidence"] is False
        assert citations_ev["warnings"] == []
        assert "final_answer" not in citations_ev
        assert len(citations_ev["citations"]) == 1
        assert citations_ev["citations"][0]["document_id"] == doc_id

        done_ev = events[-1][1]
        conv_id = done_ev["conversation_id"]
        msg_id = done_ev["message_id"]
        assert done_ev["snapshot_max_seq"] == 0
        assert done_ev["trace_id"] == trace_id
        assert done_ev["pipeline_version"].startswith("chunk=rc-")

        # Exact final usage chunk reconciled into DB + persisted message tokens & trace_id
        used, reserved = await _assert_quota_invariants(uid_a)
        assert used == 138
        assert reserved == 0
        factory = get_session_factory()
        async with factory() as session:
            msg_row = (
                await session.execute(
                    text(
                        "SELECT content, prompt_tokens, completion_tokens, trace_id, "
                        "pipeline_version FROM messages WHERE id = :id"
                    ),
                    {"id": UUID(msg_id)},
                )
            ).one()
            assert msg_row.content == assembled
            assert int(msg_row.prompt_tokens) == 120
            assert int(msg_row.completion_tokens) == 18
            assert msg_row.trace_id == trace_id
            assert msg_row.pipeline_version == done_ev["pipeline_version"]

            snap_body = (
                await session.execute(
                    text(
                        "SELECT response_body FROM http_idempotency_keys "
                        "WHERE user_id = :uid AND idempotency_key = :ikey"
                    ),
                    {"uid": uid_a, "ikey": key1},
                )
            ).scalar_one()
            assert snap_body["trace_id"] == trace_id

        # Cross-tenant conversation_id isolation on /chat/stream -> 404 before SSE
        cross_conv = await client_b.post(
            f"/api/v1/workspaces/{ws_b}/chat/stream",
            json={"question": "Any deadline?", "conversation_id": conv_id},
            headers={**_ORIGIN, "Idempotency-Key": "cross-conv-1"},
        )
        assert cross_conv.status_code == 404

        # Cross-worker idempotent replay (separate app instance, 0 LLM calls, 0 quota change)
        llm2 = FakeLLM("Must not be called [1].")
        app2 = _wire_test_app(
            object_store=object_store,
            vector_store=vector_store,
            llm=llm2,
            rewrite_llm=FakeLLM(),
        )
        async with AsyncClient(
            transport=ASGITransport(app=app2), base_url="http://localhost:8080"
        ) as worker2_client:
            worker2_client.cookies = client_a.cookies
            async with worker2_client.stream(
                "POST",
                f"/api/v1/workspaces/{ws_a}/chat/stream",
                json={"question": "What is the reimbursement deadline?"},
                headers={**_ORIGIN, "Idempotency-Key": key1},
            ) as replay_resp:
                assert replay_resp.status_code == 200
                replay_events, _ = await _collect_sse_frames(replay_resp)
        assert llm2.call_count == 0
        assert [e[0] for e in replay_events] == ["meta", "status", "token", "citations", "done"]
        assert replay_events[0][1]["trace_id"] == trace_id
        assert replay_events[2][1]["text"] == assembled
        assert replay_events[4][1]["message_id"] == msg_id
        assert replay_events[4][1]["trace_id"] == trace_id
        used_after_replay, reserved_after_replay = await _assert_quota_invariants(uid_a)
        assert used_after_replay == 138
        assert reserved_after_replay == 0

        # Legacy idempotency snapshot without trace_id replays cleanly with trace_id=None
        async with factory() as session:
            await session.execute(
                text(
                    "UPDATE http_idempotency_keys "
                    "SET response_body = response_body - 'trace_id' "
                    "WHERE user_id = :uid AND idempotency_key = :ikey"
                ),
                {"uid": uid_a, "ikey": key1},
            )
            await session.commit()
        async with client_a.stream(
            "POST",
            f"/api/v1/workspaces/{ws_a}/chat/stream",
            json={"question": "What is the reimbursement deadline?"},
            headers={**_ORIGIN, "Idempotency-Key": key1},
        ) as legacy_resp:
            assert legacy_resp.status_code == 200
            legacy_events, _ = await _collect_sse_frames(legacy_resp)
        assert legacy_events[0][1]["trace_id"] is None
        assert legacy_events[-1][1]["trace_id"] is None

        # Same key reused on /chat (non-streaming) -> 409 IDEMPOTENCY_KEY_CONFLICT
        cross_mode = await client_a.post(
            f"/api/v1/workspaces/{ws_a}/chat",
            json={"question": "What is the reimbursement deadline?"},
            headers={**_ORIGIN, "Idempotency-Key": key1},
        )
        assert cross_mode.status_code == 409
        assert cross_mode.json()["error"]["code"] == "IDEMPOTENCY_KEY_CONFLICT"

        # Fingerprint mismatch with different question -> 409 IDEMPOTENCY_KEY_CONFLICT
        fp_mismatch = await client_a.post(
            f"/api/v1/workspaces/{ws_a}/chat/stream",
            json={"question": "Completely different question?"},
            headers={**_ORIGIN, "Idempotency-Key": key1},
        )
        assert fp_mismatch.status_code == 409
        assert fp_mismatch.json()["error"]["code"] == "IDEMPOTENCY_KEY_CONFLICT"


async def test_stream_keepalive_strict_citation_fallback_and_missing_usage_settlement(
    db_env: str,
    monkeypatch: pytest.MonkeyPatch,
    object_store: ObjectStore,
    vector_store: VectorStore,
) -> None:
    """Covers keep-alive comment pings, strict fallback final_answer parity, and missing usage."""
    _set_providers_env(monkeypatch, SSE_KEEPALIVE_INTERVAL_SECONDS="1.0")

    # Slow first chunk (> 1.0s) guarantees ': keep-alive'; uncited triggers strict fallback.
    # Missing usage (None, None, None) triggers local fallback settlement.
    uncited_slow_llm = FakeLLM(
        "Uncited confident claim that should trigger strict fallback.",
        usage=(None, None, None),
        chunk_delay_seconds=1.15,
    )
    app = _wire_test_app(
        object_store=object_store,
        vector_store=vector_store,
        llm=uncited_slow_llm,
        rewrite_llm=FakeLLM(),
    )

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://localhost:8080"
    ) as client:
        ws = await _register_and_create_ws(client, "strict_fallback@example.com", "StrictWS")
        uid = await _get_user_id_by_email("strict_fallback@example.com")
        await _upload_and_index_docx(
            client,
            ws_id=ws,
            filename="handbook.docx",
            sections=[("p", "Annual leave accrues at 2 days per month for full-time staff.")],
            object_store=object_store,
            vector_store=vector_store,
        )

        async with client.stream(
            "POST",
            f"/api/v1/workspaces/{ws}/chat/stream",
            json={"question": "How fast does annual leave accrue?"},
            headers={**_ORIGIN, "Idempotency-Key": f"strict-{uuid4()}"},
        ) as resp:
            assert resp.status_code == 200
            events, comments = await _collect_sse_frames(resp)

        assert any(c.startswith(": keep-alive") for c in comments)
        names = [e[0] for e in events]
        assert names[-2:] == ["citations", "done"]

        cit_ev = events[-2][1]
        assert cit_ev["insufficient_evidence"] is True
        assert cit_ev["citations"] == []
        assert "answer_lacks_valid_citations" in cit_ev["warnings"]
        assert cit_ev["final_answer"] == NO_EVIDENCE_TEXT

        done_ev = events[-1][1]
        msg_id = UUID(done_ev["message_id"])
        factory = get_session_factory()
        async with factory() as session:
            saved_content = (
                await session.execute(
                    text("SELECT content FROM messages WHERE id = :id"),
                    {"id": msg_id},
                )
            ).scalar_one()
            res_row = (
                await session.execute(
                    text(
                        "SELECT status, resolution_reason, actual_tokens "
                        "FROM token_reservations WHERE user_id = :uid"
                    ),
                    {"uid": uid},
                )
            ).one()
            assert saved_content == cit_ev["final_answer"] == NO_EVIDENCE_TEXT
            assert res_row.status == "settled"
            assert res_row.resolution_reason == "provider_usage_missing_estimate"
            assert int(res_row.actual_tokens) > 0

        used, reserved = await _assert_quota_invariants(uid)
        assert used == int(res_row.actual_tokens)
        assert reserved == 0


async def test_stream_no_evidence_and_rewrite_paths_and_accounting(
    db_env: str,
    monkeypatch: pytest.MonkeyPatch,
    object_store: ObjectStore,
    vector_store: VectorStore,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Covers tests 6, 7, 8 + rewrite key DB constraint & rewrite/HMAC telemetry."""
    setup_logging(log_level="INFO", json_output=False)
    root_logger = logging.getLogger()
    if caplog.handler not in root_logger.handlers:
        root_logger.addHandler(caplog.handler)
    strong_secret = "R9$kL2#mW7!qP4@zT8^nV5&xB3*cF6hJ"
    _set_providers_env(monkeypatch, RERANK_MIN_SCORE="0.1", JWT_SECRET=strong_secret)

    answer_llm = FakeLLM(
        responses=[
            "Annual contracts include a 14 calendar day refund window [1].",
            "Annual contracts include priority ticket support [1].",
        ],
        usage=(80, 15, 95),
    )
    rewrite_llm = FakeLLM(
        responses=[
            "Annual contract support response SLA",
            "totally unmatched quantum subspace topic xyz999",
        ],
        usage=(30, 8, 38),
    )
    app = _wire_test_app(
        object_store=object_store,
        vector_store=vector_store,
        llm=answer_llm,
        rewrite_llm=rewrite_llm,
    )

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://localhost:8080"
    ) as client:
        ws = await _register_and_create_ws(client, "rewrite_stream@example.com", "RewriteWS")
        uid = await _get_user_id_by_email("rewrite_stream@example.com")
        await _upload_and_index_docx(
            client,
            ws_id=ws,
            filename="contracts.docx",
            sections=[
                (
                    "p",
                    "Annual contracts include a 14 calendar day refund window "
                    "and priority ticket support.",
                )
            ],
            object_store=object_store,
            vector_store=vector_store,
        )

        # Turn 0: Empty-hit query or low-relevance query short-circuits before generation
        async with client.stream(
            "POST",
            f"/api/v1/workspaces/{ws}/chat/stream",
            json={"question": "What are the submarine cafeteria hours zzz404?"},
            headers={**_ORIGIN, "Idempotency-Key": "noev-first-1"},
        ) as resp0:
            assert resp0.status_code == 200
            ev0, _ = await _collect_sse_frames(resp0)
        assert answer_llm.call_count == 0
        assert rewrite_llm.call_count == 0
        noev_stages = [p["stage"] for n, p in ev0 if n == "status"]
        assert "retrieving" in noev_stages
        assert "generating" not in noev_stages
        assert "".join(p["text"] for n, p in ev0 if n == "token") == NO_EVIDENCE_TEXT
        assert ev0[-2][1]["insufficient_evidence"] is True
        used0, res0 = await _assert_quota_invariants(uid)
        assert used0 == 0 and res0 == 0

        # Turn 1: Grounded first turn (establishes conversation history; no rewrite on first turn)
        async with client.stream(
            "POST",
            f"/api/v1/workspaces/{ws}/chat/stream",
            json={"question": "What is the annual contract refund window?"},
            headers={**_ORIGIN, "Idempotency-Key": "rw-turn1"},
        ) as resp1:
            assert resp1.status_code == 200
            ev1, _ = await _collect_sse_frames(resp1)
        conv_id = ev1[-1][1]["conversation_id"]
        assert rewrite_llm.call_count == 0
        assert answer_llm.call_count == 1
        used1, _ = await _assert_quota_invariants(uid)
        assert used1 == 95

        # Turn 2: Standalone detailed follow-up skips rewrite cleanly (0 extra rewrite calls!)
        async with client.stream(
            "POST",
            f"/api/v1/workspaces/{ws}/chat/stream",
            json={
                "question": "Does priority ticket support apply to annual contracts?",
                "conversation_id": conv_id,
            },
            headers={**_ORIGIN, "Idempotency-Key": "rw-standalone"},
        ) as resp2:
            assert resp2.status_code == 200
            ev2, _ = await _collect_sse_frames(resp2)
        assert "rewriting" not in [p["stage"] for n, p in ev2 if n == "status"]
        assert rewrite_llm.call_count == 0
        assert answer_llm.call_count == 2
        used2, _ = await _assert_quota_invariants(uid)
        assert used2 == 190

        # Turn 3: Context-dependent follow-up triggers rewrite and persists original question
        original_followup = "And priority support for those?"
        with caplog.at_level(logging.INFO):
            async with client.stream(
                "POST",
                f"/api/v1/workspaces/{ws}/chat/stream",
                json={"question": original_followup, "conversation_id": conv_id},
                headers={**_ORIGIN, "Idempotency-Key": "rw-trigger"},
            ) as resp3:
                assert resp3.status_code == 200
                ev3, _ = await _collect_sse_frames(resp3)
        rw_logs = f"{caplog.text}\n{capsys.readouterr().out}"
        assert "rewrite_prompt_tokens=30" in rw_logs
        assert "rewrite_completion_tokens=8" in rw_logs
        assert "question_hmac=" in rw_logs
        assert strong_secret not in rw_logs
        assert original_followup not in rw_logs
        assert [p["stage"] for n, p in ev3 if n == "status"] == [
            "rewriting",
            "retrieving",
            "reranking",
            "generating",
        ]
        assert rewrite_llm.call_count == 1
        assert answer_llm.call_count == 3
        used3, res3 = await _assert_quota_invariants(uid)
        assert used3 == 190 + 38 + 95  # both rewrite (38) and answer (95) charged
        assert res3 == 0

        # Persisted user message kept exact original_followup (never rewritten text)
        detail = await client.get(f"/api/v1/workspaces/{ws}/conversations/{conv_id}")
        user_msgs = [m["content"] for m in detail.json()["messages"] if m["role"] == "user"]
        assert original_followup in user_msgs

        # Turn 4: Follow-up triggers rewrite, then retrieval has no evidence!
        # Rewrite hold settles (38 tokens) while main hold releases (0 billed).
        async with client.stream(
            "POST",
            f"/api/v1/workspaces/{ws}/chat/stream",
            json={"question": "What about that zzz?", "conversation_id": conv_id},
            headers={**_ORIGIN, "Idempotency-Key": "rw-noev"},
        ) as resp4:
            assert resp4.status_code == 200
            ev4, _ = await _collect_sse_frames(resp4)
        assert rewrite_llm.call_count == 2
        assert answer_llm.call_count == 3  # no answer LLM invoked!
        rw_noev_stages = [p["stage"] for n, p in ev4 if n == "status"]
        assert rw_noev_stages[:2] == ["rewriting", "retrieving"]
        assert "generating" not in rw_noev_stages
        assert "".join(p["text"] for n, p in ev4 if n == "token") == NO_EVIDENCE_TEXT
        used4, res4 = await _assert_quota_invariants(uid)
        assert used4 == used3 + 38  # rewrite usage settled cleanly despite main hold released
        assert res4 == 0

        # Verify rewrite reservation key format & uniqueness constraints in PG
        factory = get_session_factory()
        async with factory() as session:
            rw_rows = (
                await session.execute(
                    text(
                        "SELECT idempotency_key, status, actual_tokens FROM token_reservations "
                        "WHERE user_id = :uid AND idempotency_key LIKE 'rw:%'"
                    ),
                    {"uid": uid},
                )
            ).all()
            assert len(rw_rows) == 2
            for r in rw_rows:
                assert len(r.idempotency_key) == 67
                assert r.status == "settled"
                assert int(r.actual_tokens) == 38
            assert derive_rewrite_reservation_key("sample-key").startswith("rw:")

        # Turn 5: Rewrite provider failure falls back to original question cleanly
        class _BrokenRewriteLLM(FakeLLM):
            async def complete_with_usage(
                self,
                messages: list[dict[str, str]],
                *,
                model: str = "fake",
                timeout: float = 10.0,
                max_tokens: int | None = None,
            ) -> LLMCompletionDTO:
                raise ServiceUnavailableError("rewrite failed", code="LLM_UNAVAILABLE")

        app.state.chat_service = None  # force DI rebuild with broken rewrite LLM
        app.state.rewrite_llm = _BrokenRewriteLLM()
        async with client.stream(
            "POST",
            f"/api/v1/workspaces/{ws}/chat/stream",
            json={
                "question": "Does it mention 14 calendar day refund?",
                "conversation_id": conv_id,
            },
            headers={**_ORIGIN, "Idempotency-Key": "rw-fallback-err"},
        ) as resp5:
            assert resp5.status_code == 200
            ev5, _ = await _collect_sse_frames(resp5)
        assert ev5[-1][0] == "done"
        assert ev5[-2][1]["insufficient_evidence"] is False


async def test_stream_failures_mid_stream_error_idle_timeout_cancel_and_shutdown(
    db_env: str,
    monkeypatch: pytest.MonkeyPatch,
    object_store: ObjectStore,
    vector_store: VectorStore,
) -> None:
    """Covers tests 11-13, 15, and 20 (error, idle timeout, cancel, dup, shutdown)."""
    _set_providers_env(
        monkeypatch,
        LLM_CONCURRENCY="1",
        LLM_STREAM_IDLE_TIMEOUT_SECONDS="0.15",
        LLM_STREAM_TIMEOUT_SECONDS="5.0",
    )

    class _MockStreamLLM:
        def __init__(self) -> None:
            self.mode = "partial_error"
            self.stream_started = asyncio.Event()
            self.iter_closed = False
            self.calls = 0

        async def stream(
            self, messages: list[dict[str, str]], *, model: str = ""
        ) -> AsyncIterator[str]:
            yield ""

        async def complete(
            self,
            messages: list[dict[str, str]],
            *,
            model: str = "",
            timeout: float = 5.0,
            max_tokens: int | None = None,
        ) -> str:
            return ""

        async def complete_with_usage(
            self,
            messages: list[dict[str, str]],
            *,
            model: str = "",
            timeout: float = 5.0,
            max_tokens: int | None = None,
        ) -> LLMCompletionDTO:
            return LLMCompletionDTO("", LLMUsageDTO(None, None, None), model)

        async def stream_with_usage(
            self,
            messages: list[dict[str, str]],
            *,
            model: str = "",
            timeout: float = 5.0,
            max_tokens: int | None = None,
            idle_timeout: float | None = None,
        ) -> AsyncIterator[LLMStreamChunkDTO]:
            self.calls += 1
            self.iter_closed = False
            self.stream_started.set()
            try:
                if self.mode == "partial_error":
                    yield LLMStreamChunkDTO(delta="Partial token ", model=model)
                    await asyncio.sleep(0.02)
                    raise ServiceUnavailableError("mid-stream 502 error", code="LLM_UNAVAILABLE")
                if self.mode == "idle_timeout":
                    yield LLMStreamChunkDTO(delta="First ", model=model)
                    await asyncio.sleep((idle_timeout or 0.15) + 0.2)
                    raise ServiceUnavailableError(
                        "LLM stream idle timeout.", code="LLM_UNAVAILABLE"
                    )
                if self.mode == "wait_forever":
                    yield LLMStreamChunkDTO(delta="Half ", model=model)
                    await asyncio.sleep(10.0)
                if self.mode == "ok":
                    yield LLMStreamChunkDTO(
                        delta="Clean grounded reply [1].",
                        usage=LLMUsageDTO(40, 10, 50),
                        finish_reason="stop",
                        model=model,
                    )
            finally:
                self.iter_closed = True

    mock_llm = _MockStreamLLM()
    app = _wire_test_app(
        object_store=object_store,
        vector_store=vector_store,
        llm=mock_llm,
        rewrite_llm=None,
    )

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://localhost:8080"
    ) as client:
        ws = await _register_and_create_ws(client, "cancel_fail@example.com", "FailWS")
        uid = await _get_user_id_by_email("cancel_fail@example.com")
        await _upload_and_index_docx(
            client,
            ws_id=ws,
            filename="guide.docx",
            sections=[("p", "Disaster recovery RTO is 4 hours with automated backups.")],
            object_store=object_store,
            vector_store=vector_store,
        )

        # 1. Provider error after partial output
        key_err = f"partial-err-{uuid4()}"
        async with client.stream(
            "POST",
            f"/api/v1/workspaces/{ws}/chat/stream",
            json={"question": "What is disaster recovery RTO?"},
            headers={**_ORIGIN, "Idempotency-Key": key_err},
        ) as resp_err:
            assert resp_err.status_code == 200
            ev_err, _ = await _collect_sse_frames(resp_err)
        assert "Partial token " in [p["text"] for n, p in ev_err if n == "token"]
        assert ev_err[-1][0] == "error"
        assert ev_err[-1][1]["code"] == "LLM_UNAVAILABLE"
        assert all(n not in ("citations", "done") for n, _ in ev_err)
        assert mock_llm.iter_closed is True

        factory = get_session_factory()
        async with factory() as session:
            msg_count = (await session.execute(text("SELECT count(*) FROM messages"))).scalar_one()
            assert int(msg_count) == 0
            hk_status = (
                await session.execute(
                    text("SELECT status FROM http_idempotency_keys WHERE idempotency_key = :k"),
                    {"k": key_err},
                )
            ).scalar_one()
            assert hk_status == "failed"

        # 2. Idle timeout aborts stream cleanly & frees semaphore
        mock_llm.mode = "idle_timeout"
        key_idle = f"idle-{uuid4()}"
        async with client.stream(
            "POST",
            f"/api/v1/workspaces/{ws}/chat/stream",
            json={"question": "What is disaster recovery RTO?"},
            headers={**_ORIGIN, "Idempotency-Key": key_idle},
        ) as resp_idle:
            assert resp_idle.status_code == 200
            ev_idle, _ = await _collect_sse_frames(resp_idle)
        assert ev_idle[-1][0] == "error"
        assert ev_idle[-1][1]["code"] == "LLM_UNAVAILABLE"
        assert mock_llm.iter_closed is True

        # 3. True live ASGI browser disconnect mid-stream + concurrent 409 + semaphore recovery
        mock_llm.mode = "wait_forever"
        mock_llm.stream_started.clear()
        key_cancel = f"cancel-{uuid4()}"

        cookie_header = "; ".join(f"{k}={v}" for k, v in client.cookies.items())
        body_bytes = json.dumps({"question": "What is disaster recovery RTO?"}).encode("utf-8")
        receive_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        receive_queue.put_nowait({"type": "http.request", "body": body_bytes, "more_body": False})
        send_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "path": f"/api/v1/workspaces/{ws}/chat/stream",
            "raw_path": f"/api/v1/workspaces/{ws}/chat/stream".encode(),
            "query_string": b"",
            "headers": [
                (b"host", b"localhost:8080"),
                (b"origin", b"http://localhost:8080"),
                (b"content-type", b"application/json"),
                (b"idempotency-key", key_cancel.encode("utf-8")),
                (b"cookie", cookie_header.encode("utf-8")),
            ],
            "client": ("127.0.0.1", 50000),
            "server": ("localhost", 8080),
            "scheme": "http",
        }

        async def _live_receive() -> dict[str, Any]:
            return await receive_queue.get()

        async def _live_send(message: dict[str, Any]) -> None:
            send_queue.put_nowait(message)

        asgi_task = asyncio.create_task(app(scope, _live_receive, _live_send))

        # Wait until live stream emits the partial token chunk while provider is still open
        seen_live_bytes = b""
        while b"Half " not in seen_live_bytes:
            msg = await asyncio.wait_for(send_queue.get(), timeout=5.0)
            if msg["type"] == "http.response.start":
                assert msg["status"] == 200
            elif msg["type"] == "http.response.body":
                seen_live_bytes += msg.get("body", b"")

        # Concurrent duplicate while live stream holds active claim -> 409 IDEMPOTENCY_IN_PROGRESS
        dup = await client.post(
            f"/api/v1/workspaces/{ws}/chat/stream",
            json={"question": "What is disaster recovery RTO?"},
            headers={**_ORIGIN, "Idempotency-Key": key_cancel},
        )
        assert dup.status_code == 409
        assert dup.json()["error"]["code"] == "IDEMPOTENCY_IN_PROGRESS"

        # Simulate browser AbortController closing the HTTP connection -> http.disconnect
        receive_queue.put_nowait({"type": "http.disconnect"})
        await asyncio.wait_for(asgi_task, timeout=5.0)
        assert mock_llm.iter_closed is True

        # Retry with cancelled key must fail 409 IDEMPOTENCY_CLAIM_ABANDONED (never completed)
        retry_cancelled = await client.post(
            f"/api/v1/workspaces/{ws}/chat/stream",
            json={"question": "What is disaster recovery RTO?"},
            headers={**_ORIGIN, "Idempotency-Key": key_cancel},
        )
        assert retry_cancelled.status_code == 409
        assert retry_cancelled.json()["error"]["code"] == "IDEMPOTENCY_CLAIM_ABANDONED"

        async with factory() as session:
            msg_count_after_cancel = (
                await session.execute(text("SELECT count(*) FROM messages"))
            ).scalar_one()
            assert int(msg_count_after_cancel) == 0
            cancel_res = (
                await session.execute(
                    text(
                        "SELECT r.status, r.actual_tokens "
                        "FROM token_reservations r "
                        "JOIN http_idempotency_keys k ON k.reservation_id = r.reservation_id "
                        "WHERE k.idempotency_key = :k"
                    ),
                    {"k": key_cancel},
                )
            ).one()
            assert cancel_res.status == "settled"
            assert int(cancel_res.actual_tokens) > 0

        # 4. Semaphore capacity (concurrency=1) MUST be free: next request succeeds!
        mock_llm.mode = "ok"
        async with client.stream(
            "POST",
            f"/api/v1/workspaces/{ws}/chat/stream",
            json={"question": "What is disaster recovery RTO?"},
            headers={**_ORIGIN, "Idempotency-Key": f"after-cancel-{uuid4()}"},
        ) as resp_ok:
            assert resp_ok.status_code == 200
            ev_ok, _ = await _collect_sse_frames(resp_ok)
        assert ev_ok[-1][0] == "done"

        # 5. Application shutdown with active stream cleanly settles quota & closes resources
        mock_llm.mode = "wait_forever"
        mock_llm.stream_started.clear()
        shutdown_key = f"shutdown-{uuid4()}"
        active_events: list[Any] = []

        # Drive prepare_chat_stream + producer task directly via ChatService.aclose()
        factory = get_session_factory()
        chat_svc: ChatService = app.state.chat_service
        prepared = await chat_svc.prepare_chat_stream(
            workspace_id=UUID(ws),
            user_id=uid,
            question="What is disaster recovery RTO?",
            conversation_id=None,
            idempotency_key=shutdown_key,
            request_id="req-shutdown",
        )
        prod_task = asyncio.create_task(
            chat_svc.run_prepared_stream(prepared, active_events.append)
        )
        chat_svc.track_stream_task(prod_task)
        await asyncio.wait_for(mock_llm.stream_started.wait(), timeout=5.0)
        await asyncio.sleep(0.05)

        await chat_svc.aclose()
        await asyncio.gather(prod_task, return_exceptions=True)
        assert mock_llm.iter_closed is True
        assert any(e.event == "error" for e in active_events)

        async with factory() as session:
            hk_shutdown = (
                await session.execute(
                    text("SELECT status FROM http_idempotency_keys WHERE idempotency_key = :k"),
                    {"k": shutdown_key},
                )
            ).scalar_one()
            assert hk_shutdown == "failed"

        await _assert_quota_invariants(uid)


async def test_stream_rate_limit_quota_and_lease_overrun_fencing(
    db_env: str,
    monkeypatch: pytest.MonkeyPatch,
    object_store: ObjectStore,
    vector_store: VectorStore,
) -> None:
    """Covers tests 17 (lease fencing/overrun) and 18 (429 rate limit + 429 quota)."""
    _set_providers_env(
        monkeypatch,
        RATE_LIMIT_CHAT_PER_MIN="1",
        DAILY_TOKEN_CAP="20000",
    )

    app = _wire_test_app(
        object_store=object_store,
        vector_store=vector_store,
        llm=FakeLLM("Grounded answer [1].", usage=(50, 10, 60)),
        rewrite_llm=None,
    )

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://localhost:8080"
    ) as client:
        ws = await _register_and_create_ws(client, "limits_stream@example.com", "LimitsWS")
        uid = await _get_user_id_by_email("limits_stream@example.com")
        await _upload_and_index_docx(
            client,
            ws_id=ws,
            filename="limits.docx",
            sections=[("p", "API rate limits protect backend capacity safely.")],
            object_store=object_store,
            vector_store=vector_store,
        )

        # Request 1 succeeds (consumes 1/1 RPM)
        async with client.stream(
            "POST",
            f"/api/v1/workspaces/{ws}/chat/stream",
            json={"question": "Why are rate limits used?"},
            headers={**_ORIGIN, "Idempotency-Key": "rpm-1"},
        ) as r1:
            assert r1.status_code == 200
            ev1, _ = await _collect_sse_frames(r1)
        assert ev1[-1][0] == "done"

        # Request 2 hits HTTP 429 RATE_LIMITED + Retry-After BEFORE SSE opens
        r2 = await client.post(
            f"/api/v1/workspaces/{ws}/chat/stream",
            json={"question": "Why are rate limits used?"},
            headers={**_ORIGIN, "Idempotency-Key": "rpm-2"},
        )
        assert r2.status_code == 429
        assert r2.json()["error"]["code"] == "RATE_LIMITED"
        assert int(r2.headers["retry-after"]) >= 1

        # Lower DAILY_TOKEN_CAP & raise RPM -> hits HTTP 429 QUOTA_EXCEEDED + Retry-After
        _set_providers_env(
            monkeypatch,
            RATE_LIMIT_CHAT_PER_MIN="20",
            DAILY_TOKEN_CAP="100",
        )
        app_quota = _wire_test_app(
            object_store=object_store,
            vector_store=vector_store,
            llm=FakeLLM("Should not run [1]."),
            rewrite_llm=None,
        )
        async with AsyncClient(
            transport=ASGITransport(app=app_quota), base_url="http://localhost:8080"
        ) as client_q:
            client_q.cookies = client.cookies
            r3 = await client_q.post(
                f"/api/v1/workspaces/{ws}/chat/stream",
                json={"question": "Why are rate limits used?"},
                headers={**_ORIGIN, "Idempotency-Key": "quota-1"},
            )
            assert r3.status_code == 429
            assert r3.json()["error"]["code"] == "QUOTA_EXCEEDED"
            assert int(r3.headers["retry-after"]) >= 1

    # Lease overrun fencing before Step 7 persistence -> LeaseLostError rolls back & fences claim
    factory = get_session_factory()
    idemp_repo = HttpIdempotencyRepository(factory)
    quota_repo = UsageQuotaRepository(factory)
    conv_repo = ConversationRepository(factory)
    overrun_settings = Settings(
        environment="test",
        database_url=db_env,
        jwt_secret="integration-test-jwt-secret-key-minimum-32-bytes-long",
        llm_provider="fake",
        daily_token_cap=100_000,
        rate_limit_chat_per_min=100,
        http_pre_dispatch_lease_seconds=10.0,
        http_heartbeat_interval_seconds=2.0,
        http_dispatch_lease_seconds=30.0,
        http_claim_max_lifetime_seconds=45.0,
        llm_stream_timeout_seconds=5.0,
        llm_stream_idle_timeout_seconds=5.0,
        llm_completion_safety_seconds=5.0,
        quota_reservation_pre_dispatch_ttl_seconds=15.0,
        quota_reservation_dispatch_ttl_seconds=30.0,
    )

    class _SlowOverrunLLM(FakeLLM):
        async def stream_with_usage(
            self,
            messages: list[dict[str, str]],
            *,
            model: str = "fake",
            timeout: float = 5.0,
            max_tokens: int | None = None,
            idle_timeout: float | None = None,
        ) -> AsyncIterator[LLMStreamChunkDTO]:
            # Force claim lease_expires_at into the past while stream runs!
            async with factory() as session, session.begin():
                await session.execute(
                    text(
                        "UPDATE http_idempotency_keys "
                        "SET lease_expires_at = now() - interval '1 second' "
                        "WHERE idempotency_key = 'overrun-stream-key'"
                    )
                )
            yield LLMStreamChunkDTO(
                delta="Late answer [1].",
                usage=LLMUsageDTO(30, 10, 40),
                finish_reason="stop",
                model=model,
            )

    class _StaticRetrieval:
        async def retrieve_and_rerank(
            self,
            *,
            workspace_id: Any,
            query: str,
            top_k: int | None = None,
            rerank: bool = True,
            apply_min_score: bool = False,
        ) -> RerankedSearchResultDTO:
            passage = ContextPassageDTO(
                citation_index=1,
                chunk_id=uuid4(),
                document_id=uuid4(),
                workspace_id=UUID(ws),
                filename="limits.docx",
                source_url=None,
                page=1,
                heading=None,
                content="API rate limits protect backend capacity safely.",
                token_count=10,
                score=0.9,
            )
            return RerankedSearchResultDTO(
                hits=[],
                context_passages=[passage],
                degraded_branches=[],
                dense_candidates=1,
                bm25_candidates=1,
                fused_candidates=1,
                rerank_candidates=1,
                reranked=True,
                reranker_model="fake",
                reranker_state="ready",
                has_relevant_evidence=True,
                latency_ms=1.0,
                rerank_latency_ms=0.5,
            )

    svc = ChatService(
        settings=overrun_settings,
        retrieval_service=_StaticRetrieval(),
        llm=_SlowOverrunLLM(),
        conversation_repo=conv_repo,
        quota_repo=quota_repo,
        idempotency_repo=idemp_repo,
    )
    prepared = await svc.prepare_chat_stream(
        workspace_id=UUID(ws),
        user_id=uid,
        question="Overrun test question?",
        conversation_id=None,
        idempotency_key="overrun-stream-key",
        request_id="req-overrun",
    )
    overrun_events: list[Any] = []
    await svc.run_prepared_stream(prepared, overrun_events.append)
    assert overrun_events[-1].event == "error"
    assert overrun_events[-1].data["code"] == "IDEMPOTENCY_CLAIM_ABANDONED"

    async with factory() as session:
        claim_row = (
            await session.execute(
                text(
                    "SELECT status FROM http_idempotency_keys "
                    "WHERE idempotency_key = 'overrun-stream-key'"
                )
            )
        ).scalar_one()
        assert claim_row == "abandoned"
        overrun_msgs = (
            await session.execute(
                text("SELECT count(*) FROM messages WHERE content = 'Overrun test question?'")
            )
        ).scalar_one()
        assert int(overrun_msgs) == 0

    await _assert_quota_invariants(uid)


async def test_stream_lifespan_starts_and_closes_cleanly(
    db_env: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify create_app + FastAPI lifespan initializes rewrite_llm cleanly."""
    _set_providers_env(monkeypatch)
    app = create_app()
    async with lifespan(app):
        assert app.state.llm is not None
        assert app.state.rewrite_llm is not None
        assert app.state.chat_service is not None


async def test_phase7_e2e_user_journey_deletion_and_structured_log_privacy(
    db_env: str,
    monkeypatch: pytest.MonkeyPatch,
    object_store: ObjectStore,
    vector_store: VectorStore,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify signed download, doc deletion -> no longer retrieved, and zero secret/content logs."""
    setup_logging(log_level="INFO", json_output=False)
    root_logger = logging.getLogger()
    if caplog.handler not in root_logger.handlers:
        root_logger.addHandler(caplog.handler)
    chunk_marker = "CONFIDENTIAL_CHUNK_MARKER_991"
    question_marker = "CONFIDENTIAL_QUERY_MARKER_887"
    provider_credential = "dummy-provider-token-marker-777"
    _set_providers_env(monkeypatch, LLM_API_KEY=provider_credential)

    answer_llm = FakeLLM(
        "Found confidential onboarding SLA of 15 minutes [1].",
        usage=(70, 14, 84),
    )
    app = _wire_test_app(
        object_store=object_store,
        vector_store=vector_store,
        llm=answer_llm,
        rewrite_llm=FakeLLM(),
    )

    with caplog.at_level(logging.INFO):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://localhost:8080"
        ) as client:
            ws = await _register_and_create_ws(client, "audit_e2e@example.com", "AuditWS")
            doc_id = await _upload_and_index_docx(
                client,
                ws_id=ws,
                filename="onboarding-sla.docx",
                sections=[
                    (
                        "p",
                        f"Enterprise onboarding SLA responds in 15 minutes {chunk_marker}.",
                    )
                ],
                object_store=object_store,
                vector_store=vector_store,
            )

            # 1. Grounded stream with explicit X-Request-ID correlation header
            req_id = f"req-audit-{uuid4()}"
            async with client.stream(
                "POST",
                f"/api/v1/workspaces/{ws}/chat/stream",
                json={"question": f"What is onboarding SLA {question_marker}?"},
                headers={
                    **_ORIGIN,
                    "Idempotency-Key": "audit-turn-1",
                    "X-Request-ID": req_id,
                },
            ) as r1:
                assert r1.status_code == 200
                assert r1.headers["x-request-id"] == req_id
                ev1, _ = await _collect_sse_frames(r1)
            assert ev1[0][1]["request_id"] == req_id
            assert ev1[-1][0] == "done"

            # 2. Signed download link works cleanly for cited document_id
            cit_doc_id = ev1[-2][1]["citations"][0]["document_id"]
            assert cit_doc_id == doc_id
            dl_resp = await client.get(f"/api/v1/documents/{cit_doc_id}/file")
            assert dl_resp.status_code == 200
            dl_json = dl_resp.json()
            assert dl_json["url"].startswith(("http://", "https://"))
            assert dl_json["filename"] == "onboarding-sla.docx"

            # 3. Delete document + run worker deletion cleanup -> subsequent query finds no evidence
            del_resp = await client.delete(
                f"/api/v1/documents/{doc_id}",
                headers=_ORIGIN,
            )
            assert del_resp.status_code == 202
            factory = get_session_factory()
            settings = get_settings()
            async with factory() as session:
                del_job = await JobRepository(session).claim_next_job("audit-delete-worker", 180)
            assert del_job is not None
            await process_ingestion_job(
                del_job,
                worker_id="audit-delete-worker",
                session_factory=factory,
                object_store=object_store,
                settings=settings,
                vector_store=vector_store,
            )

            async with client.stream(
                "POST",
                f"/api/v1/workspaces/{ws}/chat/stream",
                json={"question": "What is onboarding SLA?"},
                headers={**_ORIGIN, "Idempotency-Key": "audit-after-delete"},
            ) as r2:
                assert r2.status_code == 200
                ev2, _ = await _collect_sse_frames(r2)
            assert answer_llm.call_count == 1  # not invoked after doc deletion
            assert ev2[-2][1]["insufficient_evidence"] is True
            assert "".join(p["text"] for n, p in ev2 if n == "token") == NO_EVIDENCE_TEXT

    # Structured telemetry & privacy assertions across both caplog and structlog stdout
    import hashlib

    captured_out = capsys.readouterr().out
    combined_logs = f"{caplog.text}\n{captured_out}"
    assert req_id in combined_logs
    assert "http_request_completed" in combined_logs
    assert "chat_stream_completed" in combined_logs
    assert "retrieval_pipeline_completed" in combined_logs
    assert "trace_id=" in combined_logs
    assert "pipeline_version=" in combined_logs
    assert "index_version=" in combined_logs
    assert "top_rerank_score=" in combined_logs
    assert "rerank_ms=" in combined_logs
    assert "dense_ms=" in combined_logs
    assert "bm25_ms=" in combined_logs
    assert "pg_verify_ms=" in combined_logs
    assert "question_len=" in combined_logs
    # Integration fixture configures a 42-byte non-placeholder JWT_SECRET, so keyed HMAC emits
    assert "question_hmac=" in combined_logs
    raw_unsalted = hashlib.sha256(
        f"What is onboarding SLA {question_marker}?".encode()
    ).hexdigest()[:16]
    assert raw_unsalted not in combined_logs
    assert "stream_ms=" in combined_logs
    assert "validate_ms=" in combined_logs
    assert "settle_ms=" in combined_logs
    assert "persist_ms=" in combined_logs
    assert "strong-password-123" not in combined_logs
    assert provider_credential not in combined_logs
    assert chunk_marker not in combined_logs
    assert question_marker not in combined_logs
    assert "Found confidential onboarding SLA" not in combined_logs


async def test_stream_fake_rewriter_preserves_followup_and_unset_threshold_keeps_evidence_guard(
    db_env: str,
    monkeypatch: pytest.MonkeyPatch,
    object_store: ObjectStore,
    vector_store: VectorStore,
) -> None:
    """Unscripted build_rewrite_llm under FakeLLM preserves short follow-ups and strict fallback."""
    _set_providers_env(monkeypatch, RERANK_MIN_SCORE="")
    settings = get_settings()
    assert settings.rerank_min_score is None
    assert settings.llm_provider == "fake"

    # Build unscripted default FakeLLM from factory (simulating live dev LLM_PROVIDER=fake)
    unscripted_rewrite_llm = build_rewrite_llm(settings)
    answer_llm = FakeLLM(
        responses=[
            "The uploaded report covers the Client Dashboard System [1].",
            "The document is Business Analysis (BA) Report for Client Dashboard System [1].",
            NO_EVIDENCE_TEXT,
        ],
        usage=(40, 12, 52),
    )

    app = _wire_test_app(
        object_store=object_store,
        vector_store=vector_store,
        llm=answer_llm,
        rewrite_llm=unscripted_rewrite_llm,
    )
    app.state.reranker = FakeReranker(scores={})

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://localhost:8080"
    ) as client:
        ws = await _register_and_create_ws(client, "fake_rw_safe@example.com", "SafeWS")
        uid = await _get_user_id_by_email("fake_rw_safe@example.com")
        await _upload_and_index_docx(
            client,
            ws_id=ws,
            filename="BA Report - Propulsion.docx",
            sections=[
                (
                    "p",
                    "Business Analysis (BA) Report. Project: Client Dashboard System.",
                )
            ],
            object_store=object_store,
            vector_store=vector_store,
        )

        # Turn 1: Grounded response with RERANK_MIN_SCORE=None
        async with client.stream(
            "POST",
            f"/api/v1/workspaces/{ws}/chat/stream",
            json={"question": "what this report is about"},
            headers={**_ORIGIN, "Idempotency-Key": "fake-safe-1"},
        ) as r1:
            assert r1.status_code == 200
            ev1, _ = await _collect_sse_frames(r1)
        conv_id = ev1[-1][1]["conversation_id"]
        assert ev1[-2][1]["citations"][0]["filename"] == "BA Report - Propulsion.docx"

        # Turn 2: Short follow-up -> unscripted FakeLLM rewriter skipped (query not corrupted)
        async with client.stream(
            "POST",
            f"/api/v1/workspaces/{ws}/chat/stream",
            json={"question": "name of the report", "conversation_id": conv_id},
            headers={**_ORIGIN, "Idempotency-Key": "fake-safe-2"},
        ) as r2:
            assert r2.status_code == 200
            ev2, _ = await _collect_sse_frames(r2)
        stages2 = [p["stage"] for n, p in ev2 if n == "status"]
        assert "rewriting" not in stages2
        assert unscripted_rewrite_llm.call_count == 0
        # Verify the answer LLM prompt received the original "name of the report" question
        assert "Question: name of the report" in answer_llm.calls[1]["messages"][-1]["content"]

        # Turn 3: Irrelevant authorized chunk (RERANK_MIN_SCORE=None) still returns NO_EVIDENCE
        async with client.stream(
            "POST",
            f"/api/v1/workspaces/{ws}/chat/stream",
            json={
                "question": "What is the submarine cafeteria schedule?",
                "conversation_id": conv_id,
            },
            headers={**_ORIGIN, "Idempotency-Key": "fake-safe-3"},
        ) as r3:
            assert r3.status_code == 200
            ev3, _ = await _collect_sse_frames(r3)
        assert ev3[-2][1]["insufficient_evidence"] is True
        assert ev3[-2][1]["citations"] == []
        assert "".join(p["text"] for n, p in ev3 if n == "token") == NO_EVIDENCE_TEXT

        detail = await client.get(f"/api/v1/workspaces/{ws}/conversations/{conv_id}")
        assert detail.status_code == 200
        assert [m["content"] for m in detail.json()["messages"] if m["role"] == "user"] == [
            "what this report is about",
            "name of the report",
            "What is the submarine cafeteria schedule?",
        ]
        used, reserved = await _assert_quota_invariants(uid)
        assert used == 156  # 3 answer calls * 52, zero fake rewrite quota spent
        assert reserved == 0
