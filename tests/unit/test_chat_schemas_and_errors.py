"""Unit tests for Slice 6.1 chat DTOs, schemas, error Retry-After forwarding, and ORM metadata."""

from __future__ import annotations

from datetime import UTC, date, datetime
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError as PydanticValidationError
from sqlalchemy import Table

from documind.api.app import create_app
from documind.api.schemas import (
    ChatRequest,
    ChatResponse,
    CitationResponse,
    ConversationDetailResponse,
    ConversationSummaryResponse,
    MessageResponse,
)
from documind.core.errors import QuotaExceededError, RateLimitError
from documind.domain.models import (
    ChatResultDTO,
    CitationDTO,
    ConversationMessageDTO,
    HttpIdempotencyClaimDTO,
    TokenReservationDTO,
)
from documind.storage.models import (
    ChatRateLimitModel,
    DailyTokenUsageModel,
    HttpIdempotencyKeyModel,
    MessageModel,
    TokenReservationModel,
)


def test_chat_request_enforces_chars_and_utf8_byte_limits() -> None:
    req = ChatRequest(question="  What does the policy say?  ")
    assert req.question == "What does the policy say?"
    assert req.conversation_id is None

    with pytest.raises(PydanticValidationError):
        ChatRequest(question="   ")

    with pytest.raises(PydanticValidationError):
        ChatRequest(question="a" * 2001)

    # 1,500 4-byte emojis: < 2,000 chars, but 6,000 UTF-8 bytes > 4,096 byte cap
    emoji_question = "\U0001f680" * 1500
    assert len(emoji_question) < 2000
    with pytest.raises(PydanticValidationError, match="4096 UTF-8 bytes"):
        ChatRequest(question=emoji_question)


def test_chat_response_and_domain_dto_serialization() -> None:
    now = datetime.now(UTC)
    uid = uuid4()
    ws_id = uuid4()
    conv_id = uuid4()
    msg_id = uuid4()
    res_id = uuid4()
    claim_id = uuid4()
    tok = uuid4()
    doc_id = uuid4()
    chunk_id = uuid4()

    citation = CitationResponse(
        citation_index=1,
        chunk_id=chunk_id,
        document_id=doc_id,
        filename="policy.pdf",
        page=3,
    )
    resp = ChatResponse(
        conversation_id=conv_id,
        message_id=msg_id,
        answer="Grounded reply [1].",
        insufficient_evidence=False,
        citations=[citation],
        warnings=[],
        degraded_branches=[],
        snapshot_max_seq=2,
        prompt_version="rag-v1",
        pipeline_version="phase6-v1",
        latency_ms=42.5,
    )
    dumped = resp.model_dump(mode="json")
    assert dumped["snapshot_max_seq"] == 2
    assert dumped["citations"][0]["citation_index"] == 1

    conv_summary = ConversationSummaryResponse(
        id=conv_id,
        workspace_id=ws_id,
        title="Policy Q&A",
        message_count=2,
        snapshot_max_seq=2,
        created_at=now,
        updated_at=now,
    )
    detail = ConversationDetailResponse(
        id=conv_summary.id,
        workspace_id=ws_id,
        title="Policy Q&A",
        snapshot_max_seq=2,
        messages=[
            MessageResponse(
                id=msg_id,
                seq=1,
                role="user",
                content="Hello",
                created_at=now,
            )
        ],
        created_at=now,
        updated_at=now,
    )
    assert detail.messages[0].seq == 1

    dto_res = TokenReservationDTO(
        reservation_id=res_id,
        user_id=uid,
        usage_date=date(2026, 12, 2),
        idempotency_key="key-1",
        reserved_tokens=2000,
        actual_tokens=None,
        status="reserved",
        created_at=now,
        dispatched_at=None,
        expires_at=now,
        resolved_at=None,
        resolution_reason=None,
    )
    assert dto_res.status == "reserved"

    dto_claim = HttpIdempotencyClaimDTO(
        id=claim_id,
        user_id=uid,
        workspace_id=ws_id,
        operation="chat",
        usage_date=date(2026, 12, 2),
        idempotency_key="http-1",
        request_fingerprint="abc123",
        status="in_progress",
        lease_token=tok,
        lease_generation=1,
        lease_expires_at=now,
        dispatch_started=False,
        reservation_id=res_id,
        response_status=None,
        response_body=None,
        created_at=now,
        expires_at=now,
        updated_at=now,
    )
    assert dto_claim.lease_generation == 1

    msg_dto = ConversationMessageDTO(
        id=msg_id,
        conversation_id=conv_id,
        seq=2,
        role="assistant",
        content="Grounded [1].",
        citations=[CitationDTO(citation_index=1, chunk_id=chunk_id, document_id=doc_id)],
    )
    chat_dto = ChatResultDTO(
        conversation_id=conv_id,
        message_id=msg_dto.id,
        answer=msg_dto.content,
        insufficient_evidence=False,
        citations=msg_dto.citations,
        warnings=[],
        degraded_branches=[],
        snapshot_max_seq=0,
        prompt_version="rag-v1",
        pipeline_version="phase6-v1",
        latency_ms=12.0,
    )
    assert chat_dto.message_id == msg_id


async def test_error_handler_propagates_retry_after_header() -> None:
    app = create_app()

    @app.get("/_test/rate-limit")
    async def _rate_limit() -> None:
        raise RateLimitError(retry_after=17)

    @app.get("/_test/quota-exceeded")
    async def _quota_exceeded() -> None:
        raise QuotaExceededError(retry_after=420)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r_rate = await client.get("/_test/rate-limit")
        assert r_rate.status_code == 429
        assert r_rate.headers.get("Retry-After") == "17"
        assert r_rate.json()["error"]["code"] == "RATE_LIMITED"

        r_quota = await client.get("/_test/quota-exceeded")
        assert r_quota.status_code == 429
        assert r_quota.headers.get("Retry-After") == "420"
        assert r_quota.json()["error"]["code"] == "QUOTA_EXCEEDED"


def test_orm_models_match_migration_0005_constraints_and_indexes() -> None:
    assert set(ChatRateLimitModel.__table__.columns.keys()) == {
        "user_id",
        "window_start",
        "request_count",
    }
    assert set(DailyTokenUsageModel.__table__.columns.keys()) == {
        "user_id",
        "usage_date",
        "used_tokens",
        "reserved_tokens",
        "updated_at",
    }

    res_table = TokenReservationModel.__table__
    assert isinstance(res_table, Table)
    res_constraints = {c.name for c in res_table.constraints}
    assert {
        "fk_token_reservations_daily_usage",
        "uq_token_reservations_user_date_idempotency",
        "ck_token_reservations_idempotency_key_nonempty",
        "ck_token_reservations_reserved_pos",
        "ck_token_reservations_actual_nonneg",
        "ck_token_reservations_status",
        "ck_token_reservations_dispatched_ts",
        "ck_token_reservations_no_release_after_dispatch",
        "ck_token_reservations_terminal_resolved",
    }.issubset(res_constraints)

    http_table = HttpIdempotencyKeyModel.__table__
    assert isinstance(http_table, Table)
    http_constraints = {c.name for c in http_table.constraints}
    assert {
        "uq_http_idempotency_scope",
        "ck_http_idempotency_op",
        "ck_http_idempotency_status",
        "ck_http_idempotency_gen_pos",
        "ck_http_idempotency_key_len",
        "ck_http_idempotency_completed_payload",
    }.issubset(http_constraints)
    http_indexes = {idx.name for idx in http_table.indexes}
    assert {"ix_http_idempotency_lease_active", "ix_http_idempotency_retention"}.issubset(
        http_indexes
    )

    msg_table = MessageModel.__table__
    assert isinstance(msg_table, Table)
    msg_constraints = {c.name for c in msg_table.constraints}
    assert {
        "ck_messages_seq_pos",
        "ck_messages_prompt_tokens_nonneg",
        "ck_messages_completion_tokens_nonneg",
        "uq_messages_conv_seq",
    }.issubset(msg_constraints)
    msg_indexes = {idx.name for idx in msg_table.indexes}
    assert "ix_messages_conv_seq" not in msg_indexes
