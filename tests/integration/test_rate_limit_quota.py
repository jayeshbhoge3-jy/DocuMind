"""PostgreSQL integration tests for chat rate limiting, token quota ledger, FSM, and retry."""

from __future__ import annotations

import asyncio
from datetime import UTC, date, datetime
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from documind.core.errors import (
    LeaseLostError,
    QuotaExceededError,
    RateLimitError,
    ServiceUnavailableError,
)
from documind.core.settings import Settings
from documind.domain.fakes import FakeLLM
from documind.domain.models import (
    CitationDTO,
    ContextPassageDTO,
    RerankedSearchResultDTO,
)
from documind.services.chat_service import ChatService
from documind.storage.conversation_repository import ConversationRepository
from documind.storage.database import get_session_factory
from documind.storage.idempotency_repository import HttpIdempotencyRepository
from documind.storage.models import (
    MembershipModel,
    UserModel,
    WorkspaceModel,
)
from documind.storage.quota_repository import UsageQuotaRepository, run_ledger_txn_with_retry

pytestmark = pytest.mark.integration


async def _create_user_and_workspace(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    role: str = "owner",
) -> tuple[UUID, UUID]:
    user_id = uuid4()
    ws_id = uuid4()
    async with session_factory() as session, session.begin():
        session.add(
            UserModel(
                id=user_id,
                email=f"user-{user_id.hex[:8]}@example.com",
                password_hash="not-used-in-repo-test",
                status="active",
            )
        )
        await session.flush()
        session.add(
            WorkspaceModel(
                id=ws_id,
                owner_id=user_id,
                name=f"Workspace {ws_id.hex[:8]}",
            )
        )
        await session.flush()
        session.add(
            MembershipModel(
                workspace_id=ws_id,
                user_id=user_id,
                role=role,
            )
        )
    return user_id, ws_id


async def _assert_ledger_invariants(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    user_id: UUID,
    usage_date: date,
) -> tuple[int, int]:
    async with session_factory() as session:
        parent = (
            await session.execute(
                text(
                    """
                    SELECT used_tokens, reserved_tokens
                    FROM daily_token_usage
                    WHERE user_id = :uid AND usage_date = :udate
                    """
                ),
                {"uid": user_id, "udate": usage_date},
            )
        ).one_or_none()
        if parent is None:
            return (0, 0)

        agg = (
            await session.execute(
                text(
                    """
                    SELECT
                        COALESCE(SUM(
                            CASE
                                WHEN status IN ('reserved', 'dispatched') THEN reserved_tokens
                                ELSE 0
                            END
                        ), 0) AS expected_reserved,
                        COALESCE(SUM(
                            CASE
                                WHEN status = 'settled' THEN COALESCE(actual_tokens, 0)
                                ELSE 0
                            END
                        ), 0) AS expected_used
                    FROM token_reservations
                    WHERE user_id = :uid AND usage_date = :udate
                    """
                ),
                {"uid": user_id, "udate": usage_date},
            )
        ).one()

        assert int(parent.reserved_tokens) == int(agg.expected_reserved)
        assert int(parent.used_tokens) == int(agg.expected_used)
        assert int(parent.reserved_tokens) >= 0
        assert int(parent.used_tokens) >= 0
        return int(parent.used_tokens), int(parent.reserved_tokens)


def _test_settings(db_url: str, *, daily_token_cap: int = 100_000) -> Settings:
    return Settings(
        environment="test",
        database_url=db_url,
        jwt_secret="integration-test-jwt-secret-key-minimum-32-bytes-long",
        llm_provider="fake",
        daily_token_cap=daily_token_cap,
        rate_limit_chat_per_min=50,
    )


class _StaticRetrievalRunner:
    def __init__(self, workspace_id: UUID) -> None:
        self._workspace_id = workspace_id

    async def retrieve_and_rerank(
        self,
        *,
        workspace_id: UUID,
        query: str,
        top_k: int | None = None,
        rerank: bool = True,
        apply_min_score: bool = False,
    ) -> RerankedSearchResultDTO:
        return RerankedSearchResultDTO(
            hits=[],
            context_passages=[
                ContextPassageDTO(
                    citation_index=1,
                    chunk_id=UUID("00000000-0000-0000-0000-000000000001"),
                    document_id=UUID("00000000-0000-0000-0000-000000000010"),
                    workspace_id=self._workspace_id,
                    filename="guide.pdf",
                    source_url=None,
                    page=1,
                    heading="Guide",
                    content="DocuMind verifies quota reservations monotonically.",
                    token_count=9,
                    score=0.95,
                )
            ],
            degraded_branches=[],
            dense_candidates=1,
            bm25_candidates=1,
            fused_candidates=1,
            rerank_candidates=1,
            reranked=True,
            reranker_model="fake-reranker",
            reranker_state="ready",
            has_relevant_evidence=True,
            latency_ms=4.0,
            rerank_latency_ms=1.0,
        )


async def test_chat_rate_limit_enforces_utc_minute_window_and_user_isolation(db_env: str) -> None:
    factory = get_session_factory()
    user_a, _ = await _create_user_and_workspace(factory)
    user_b, _ = await _create_user_and_workspace(factory)
    repo = UsageQuotaRepository(factory)

    counts = await asyncio.gather(
        *[
            repo.check_and_increment_chat_rate_limit(user_id=user_a, limit_per_min=5)
            for _ in range(5)
        ]
    )
    assert sorted(counts) == [1, 2, 3, 4, 5]

    with pytest.raises(RateLimitError) as exc_info:
        await repo.check_and_increment_chat_rate_limit(user_id=user_a, limit_per_min=5)
    assert exc_info.value.status_code == 429
    assert exc_info.value.detail["retry_after"] >= 1

    # Another user retains their own fresh minute budget
    assert await repo.check_and_increment_chat_rate_limit(user_id=user_b, limit_per_min=5) == 1


async def test_reservation_fsm_transitions_and_pg_trigger_immutability(db_env: str) -> None:
    factory = get_session_factory()
    user_id, _ = await _create_user_and_workspace(factory)
    repo = UsageQuotaRepository(factory)
    today = datetime.now(UTC).date()

    res = await repo.reserve_quota(
        user_id=user_id,
        usage_date=today,
        idempotency_key="fsm-happy-key",
        reserve_tokens=400,
        daily_token_cap=10_000,
    )
    assert res.status == "reserved"
    assert res.reserved_tokens == 400
    assert await _assert_ledger_invariants(factory, user_id=user_id, usage_date=today) == (0, 400)

    dispatched, _ = await repo.mark_dispatched(
        reservation_id=res.reservation_id,
        tight_reserve_tokens=250,
        daily_token_cap=10_000,
    )
    assert dispatched.status == "dispatched"
    assert dispatched.reserved_tokens == 250
    assert await _assert_ledger_invariants(factory, user_id=user_id, usage_date=today) == (0, 250)

    # DB trigger blocks increasing reserved_tokens or dispatched -> released revert
    async with factory() as session:
        with pytest.raises(DBAPIError):
            await session.execute(
                text(
                    "UPDATE token_reservations SET reserved_tokens = 300 "
                    "WHERE reservation_id = :rid"
                ),
                {"rid": res.reservation_id},
            )
        await session.rollback()

        with pytest.raises(DBAPIError):
            await session.execute(
                text(
                    "UPDATE token_reservations SET status = 'released', actual_tokens = 0, "
                    "resolved_at = now() WHERE reservation_id = :rid"
                ),
                {"rid": res.reservation_id},
            )
        await session.rollback()

    settled, already = await repo.settle_reservation(
        reservation_id=res.reservation_id,
        actual_tokens=180,
    )
    assert already is False
    assert settled.status == "settled"
    assert settled.actual_tokens == 180
    assert await _assert_ledger_invariants(factory, user_id=user_id, usage_date=today) == (180, 0)

    # DB trigger blocks settled -> dispatched and decreasing actual_tokens
    async with factory() as session:
        with pytest.raises(DBAPIError):
            await session.execute(
                text(
                    "UPDATE token_reservations SET status = 'dispatched' "
                    "WHERE reservation_id = :rid"
                ),
                {"rid": res.reservation_id},
            )
        await session.rollback()

        with pytest.raises(DBAPIError):
            await session.execute(
                text(
                    "UPDATE token_reservations SET actual_tokens = 90 WHERE reservation_id = :rid"
                ),
                {"rid": res.reservation_id},
            )
        await session.rollback()


async def test_concurrent_reserve_idempotent_replay_and_expired_reserve_rejection(
    db_env: str,
) -> None:
    factory = get_session_factory()
    user_id, _ = await _create_user_and_workspace(factory)
    repo = UsageQuotaRepository(factory)
    today = datetime.now(UTC).date()

    # Cap allows at most 3 x 400 = 1200 tokens
    outcomes = await asyncio.gather(
        *[
            repo.reserve_quota(
                user_id=user_id,
                usage_date=today,
                idempotency_key=f"conc-key-{i}",
                reserve_tokens=400,
                daily_token_cap=1200,
            )
            for i in range(6)
        ],
        return_exceptions=True,
    )
    succeeded = [o for o in outcomes if not isinstance(o, BaseException)]
    quota_errors = [o for o in outcomes if isinstance(o, QuotaExceededError)]
    assert len(succeeded) == 3
    assert len(quota_errors) == 3
    assert await _assert_ledger_invariants(factory, user_id=user_id, usage_date=today) == (0, 1200)

    # Active replay returns identical reservation_id without double-charging
    first = succeeded[0]
    replay = await repo.reserve_quota(
        user_id=user_id,
        usage_date=today,
        idempotency_key=first.idempotency_key,
        reserve_tokens=400,
        daily_token_cap=1200,
    )
    assert replay.idempotent_replay is True
    assert replay.reservation_id == first.reservation_id
    assert replay.status == "reserved"
    assert await _assert_ledger_invariants(factory, user_id=user_id, usage_date=today) == (0, 1200)

    # Expire one reserved hold in DB and verify reserve_quota transitions it to released
    async with factory() as session, session.begin():
        await session.execute(
            text(
                "UPDATE token_reservations SET expires_at = now() - interval '10 seconds' "
                "WHERE reservation_id = :rid"
            ),
            {"rid": first.reservation_id},
        )

    expired_replay = await repo.reserve_quota(
        user_id=user_id,
        usage_date=today,
        idempotency_key=first.idempotency_key,
        reserve_tokens=400,
        daily_token_cap=1200,
    )
    assert expired_replay.idempotent_replay is True
    assert expired_replay.status == "released"
    assert expired_replay.resolution_reason == "expired_pre_dispatch"
    assert await _assert_ledger_invariants(factory, user_id=user_id, usage_date=today) == (0, 800)

    # Calling mark_dispatched on an expired reserved row commits release and raises 503
    second = succeeded[1]
    async with factory() as session, session.begin():
        await session.execute(
            text(
                "UPDATE token_reservations SET expires_at = now() - interval '5 seconds' "
                "WHERE reservation_id = :rid"
            ),
            {"rid": second.reservation_id},
        )
    with pytest.raises(ServiceUnavailableError):
        await repo.mark_dispatched(
            reservation_id=second.reservation_id,
            tight_reserve_tokens=200,
            daily_token_cap=1200,
        )
    # Idempotent subsequent release is safe and maintains exact invariants
    assert await repo.release_reservation(reservation_id=second.reservation_id) is not None
    assert await _assert_ledger_invariants(factory, user_id=user_id, usage_date=today) == (0, 400)


async def test_overage_at_settlement_rejects_second_dispatch_with_single_release(
    db_env: str,
) -> None:
    factory = get_session_factory()
    user_id, _ = await _create_user_and_workspace(factory)
    repo = UsageQuotaRepository(factory)
    today = datetime.now(UTC).date()
    cap = 1000

    r1 = await repo.reserve_quota(
        user_id=user_id,
        usage_date=today,
        idempotency_key="r1-overage",
        reserve_tokens=500,
        daily_token_cap=cap,
    )
    r2 = await repo.reserve_quota(
        user_id=user_id,
        usage_date=today,
        idempotency_key="r2-waiting",
        reserve_tokens=500,
        daily_token_cap=cap,
    )
    await repo.mark_dispatched(
        reservation_id=r1.reservation_id,
        tight_reserve_tokens=400,
        daily_token_cap=cap,
    )
    # R1 overage pushes used_tokens to 850; R2's 400 would make 1250 > 1000
    await repo.settle_reservation(reservation_id=r1.reservation_id, actual_tokens=850)
    assert await _assert_ledger_invariants(factory, user_id=user_id, usage_date=today) == (850, 500)

    with pytest.raises(QuotaExceededError):
        await repo.mark_dispatched(
            reservation_id=r2.reservation_id,
            tight_reserve_tokens=400,
            daily_token_cap=cap,
        )

    # R2 must already be 'released' once; repeating release_reservation is an idempotent no-op
    released = await repo.release_reservation(reservation_id=r2.reservation_id)
    assert released is not None
    assert released.status == "released"
    assert released.resolution_reason == "dispatch_quota_exhausted"
    assert await _assert_ledger_invariants(factory, user_id=user_id, usage_date=today) == (850, 0)


async def test_conservative_settlement_late_overage_and_concurrent_reconcile(
    db_env: str,
) -> None:
    factory = get_session_factory()
    user_id, _ = await _create_user_and_workspace(factory)
    repo = UsageQuotaRepository(factory)
    today = datetime.now(UTC).date()

    res = await repo.reserve_quota(
        user_id=user_id,
        usage_date=today,
        idempotency_key="late-overage-key",
        reserve_tokens=600,
        daily_token_cap=2000,
    )
    await repo.mark_dispatched(
        reservation_id=res.reservation_id,
        tight_reserve_tokens=300,
        daily_token_cap=2000,
    )

    # Force dispatch TTL expiry, then run concurrent reconcilers
    async with factory() as session, session.begin():
        await session.execute(
            text(
                "UPDATE token_reservations SET expires_at = now() - interval '2 seconds' "
                "WHERE reservation_id = :rid"
            ),
            {"rid": res.reservation_id},
        )

    reconcile_results = await asyncio.gather(*[repo.reconcile_expired() for _ in range(5)])
    total_settled = sum(s for _, s in reconcile_results)
    assert total_settled == 1
    assert await _assert_ledger_invariants(factory, user_id=user_id, usage_date=today) == (300, 0)

    # Late provider completion with higher actual_tokens applies monotonic positive overage
    settled, prior = await repo.settle_reservation(
        reservation_id=res.reservation_id,
        actual_tokens=475,
    )
    assert prior is True
    assert settled.actual_tokens == 475
    assert settled.resolution_reason == "late_overage_reconciled"
    assert await _assert_ledger_invariants(factory, user_id=user_id, usage_date=today) == (475, 0)

    # Lower late token count must never decrement already-settled conservative usage
    settled_lower, prior2 = await repo.settle_reservation(
        reservation_id=res.reservation_id,
        actual_tokens=120,
    )
    assert prior2 is True
    assert settled_lower.actual_tokens == 475
    assert await _assert_ledger_invariants(factory, user_id=user_id, usage_date=today) == (475, 0)


async def test_concurrent_dispatch_and_settlement_interleaving_zero_deadlocks(db_env: str) -> None:
    factory = get_session_factory()
    user_id, _ = await _create_user_and_workspace(factory)
    repo = UsageQuotaRepository(factory)
    today = datetime.now(UTC).date()

    reservations = []
    for i in range(6):
        r = await repo.reserve_quota(
            user_id=user_id,
            usage_date=today,
            idempotency_key=f"interleave-{i}",
            reserve_tokens=200,
            daily_token_cap=5000,
        )
        reservations.append(r)

    async def _run_lifecycle(idx: int, rid: UUID) -> None:
        await repo.mark_dispatched(
            reservation_id=rid,
            tight_reserve_tokens=120,
            daily_token_cap=5000,
        )
        await repo.settle_reservation(reservation_id=rid, actual_tokens=100 + idx * 15)

    await asyncio.gather(*[_run_lifecycle(i, r.reservation_id) for i, r in enumerate(reservations)])
    expected_used = sum(100 + i * 15 for i in range(6))
    assert await _assert_ledger_invariants(factory, user_id=user_id, usage_date=today) == (
        expected_used,
        0,
    )


async def test_retry_policy_retries_only_40p01_40001_and_rejects_ambiguous_errors() -> None:
    class _FakeOrigError(Exception):
        def __init__(self, sqlstate: str) -> None:
            super().__init__(f"pg sqlstate={sqlstate}")
            self.sqlstate = sqlstate

    # Confirmed 40P01 and 40001 retry up to max_attempts and preserve caller logic
    attempts_deadlock = 0

    async def _deadlock_then_ok() -> str:
        nonlocal attempts_deadlock
        attempts_deadlock += 1
        if attempts_deadlock < 3:
            raise DBAPIError("stmt", {}, _FakeOrigError("40P01"))
        return "committed"

    assert await run_ledger_txn_with_retry(_deadlock_then_ok, max_attempts=3) == "committed"
    assert attempts_deadlock == 3

    attempts_serial = 0

    async def _serial_then_ok() -> str:
        nonlocal attempts_serial
        attempts_serial += 1
        if attempts_serial == 1:
            raise DBAPIError("stmt", {}, _FakeOrigError("40001"))
        return "ok-40001"

    assert await run_ledger_txn_with_retry(_serial_then_ok, max_attempts=3) == "ok-40001"
    assert attempts_serial == 2

    # Non-retryable connection / ambiguous commit error MUST NOT retry
    attempts_conn = 0

    async def _connection_dropped() -> str:
        nonlocal attempts_conn
        attempts_conn += 1
        raise OSError("connection reset after COMMIT sent")

    with pytest.raises(ServiceUnavailableError):
        await run_ledger_txn_with_retry(_connection_dropped, max_attempts=3)
    assert attempts_conn == 1


async def test_chat_service_missing_provider_usage_uses_fallback_settlement(db_env: str) -> None:
    factory = get_session_factory()
    user_id, ws_id = await _create_user_and_workspace(factory)
    settings = _test_settings(db_env, daily_token_cap=50_000)

    chat_svc = ChatService(
        settings=settings,
        retrieval_service=_StaticRetrievalRunner(ws_id),
        llm=FakeLLM("Grounded answer [1].", usage=(None, None, None)),
        conversation_repo=ConversationRepository(factory),
        quota_repo=UsageQuotaRepository(factory),
        idempotency_repo=HttpIdempotencyRepository(factory),
    )

    result = await chat_svc.chat(
        workspace_id=ws_id,
        user_id=user_id,
        question="How does fallback usage work?",
        idempotency_key=f"fallback-usage-{uuid4()}",
    )
    assert result.insufficient_evidence is False
    used, reserved = await _assert_ledger_invariants(
        factory,
        user_id=user_id,
        usage_date=datetime.now(UTC).date(),
    )
    assert reserved == 0
    assert used > 0


async def test_conversation_repository_concurrency_history_bounds_and_atomic_rollback(
    db_env: str,
) -> None:
    factory = get_session_factory()
    user_id, ws_id = await _create_user_and_workspace(factory)
    other_user_id, _ = await _create_user_and_workspace(factory)
    conv_repo = ConversationRepository(factory)

    # First turn creates conversation
    conv_id, _, _, max_seq = await conv_repo.persist_turn(
        workspace_id=ws_id,
        user_id=user_id,
        conversation_id=None,
        question="Turn 1 question",
        answer="Turn 1 answer [1]",
        citations=[
            CitationDTO(
                citation_index=1,
                chunk_id=UUID("00000000-0000-0000-0000-000000000001"),
                document_id=UUID("00000000-0000-0000-0000-000000000010"),
                filename="guide.pdf",
                page=1,
            )
        ],
        prompt_tokens=20,
        completion_tokens=10,
        prompt_version="p6-v1",
        pipeline_version="phase6-v1",
    )
    assert max_seq == 2

    # Concurrent appends to the same conversation serialize cleanly with gap-free seq 3..8
    await asyncio.gather(
        *[
            conv_repo.persist_turn(
                workspace_id=ws_id,
                user_id=user_id,
                conversation_id=conv_id,
                question=f"Concurrent Q{i}",
                answer=f"Concurrent A{i}",
                citations=[],
                prompt_tokens=10,
                completion_tokens=5,
                prompt_version="p6-v1",
                pipeline_version="phase6-v1",
            )
            for i in range(3)
        ]
    )

    # Seed extra turns so total > 12 messages and verify <=12 & <=4096B ascending snapshot
    for i in range(4):
        await conv_repo.persist_turn(
            workspace_id=ws_id,
            user_id=user_id,
            conversation_id=conv_id,
            question=f"Tail Q{i} " + ("x" * 100),
            answer=f"Tail A{i} " + ("y" * 100),
            citations=[],
            prompt_tokens=10,
            completion_tokens=5,
            prompt_version="p6-v1",
            pipeline_version="phase6-v1",
        )

    history, snap_max = await conv_repo.load_snapshot(
        workspace_id=ws_id,
        user_id=user_id,
        conversation_id=conv_id,
        max_history_messages=12,
        max_history_bytes=4096,
    )
    assert snap_max == 16
    assert len(history) <= 12
    assert [m.seq for m in history] == sorted(m.seq for m in history)
    assert sum(len(m.content.encode("utf-8")) for m in history) <= 4096

    # Non-member user receives NotFound (not conversation leak)
    from documind.core.errors import NotFoundError

    with pytest.raises(NotFoundError):
        await conv_repo.load_snapshot(
            workspace_id=ws_id,
            user_id=other_user_id,
            conversation_id=conv_id,
        )

    # Failed http_claim_proof rolls back BOTH user and assistant messages atomically
    fake_claim_id = uuid4()
    fake_token = uuid4()
    with pytest.raises(LeaseLostError):
        await conv_repo.persist_turn(
            workspace_id=ws_id,
            user_id=user_id,
            conversation_id=conv_id,
            question="Should roll back completely",
            answer="Must never persist",
            citations=[],
            prompt_tokens=10,
            completion_tokens=5,
            prompt_version="p6-v1",
            pipeline_version="phase6-v1",
            http_claim_proof=(fake_claim_id, fake_token, 1, lambda cid, aid: {}),
        )

    async with factory() as session:
        msg_count = (
            await session.execute(
                text("SELECT COUNT(*) FROM messages WHERE conversation_id = :cid"),
                {"cid": conv_id},
            )
        ).scalar_one()
        assert int(msg_count) == 16
