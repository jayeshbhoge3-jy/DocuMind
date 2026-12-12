"""PostgreSQL integration tests for HTTP idempotency leases, heartbeats, and CTE cleanup."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from documind.core.errors import ConflictError
from documind.core.settings import Settings
from documind.domain.fakes import FakeLLM
from documind.domain.models import (
    ContextPassageDTO,
    LLMCompletionDTO,
    LLMUsageDTO,
    RerankedSearchResultDTO,
)
from documind.services.chat_service import ChatService
from documind.storage.conversation_repository import ConversationRepository
from documind.storage.database import get_session_factory
from documind.storage.idempotency_repository import (
    HttpIdempotencyRepository,
    compute_request_fingerprint,
)
from documind.storage.models import (
    HttpIdempotencyKeyModel,
    MembershipModel,
    UserModel,
    WorkspaceModel,
)
from documind.storage.quota_repository import UsageQuotaRepository

pytestmark = pytest.mark.integration


async def _create_user_and_workspace(
    session_factory: async_sessionmaker[AsyncSession],
) -> tuple[UUID, UUID]:
    user_id = uuid4()
    ws_id = uuid4()
    async with session_factory() as session, session.begin():
        session.add(
            UserModel(
                id=user_id,
                email=f"idem-{user_id.hex[:8]}@example.com",
                password_hash="not-used",
                status="active",
            )
        )
        await session.flush()
        session.add(
            WorkspaceModel(
                id=ws_id,
                owner_id=user_id,
                name=f"WS-{ws_id.hex[:8]}",
            )
        )
        await session.flush()
        session.add(
            MembershipModel(
                workspace_id=ws_id,
                user_id=user_id,
                role="owner",
            )
        )
    return user_id, ws_id


def _settings(
    db_url: str,
    *,
    pre_lease: float = 30.0,
    heartbeat: float = 10.0,
    dispatch_lease: float = 95.0,
    max_lifetime: float = 120.0,
    llm_timeout: float = 20.0,
    safety: float = 15.0,
    res_pre_ttl: float = 30.0,
    res_disp_ttl: float = 90.0,
    concurrency: int = 4,
) -> Settings:
    return Settings(
        environment="test",
        database_url=db_url,
        jwt_secret="integration-test-jwt-secret-key-minimum-32-bytes-long",
        llm_provider="fake",
        daily_token_cap=100_000,
        rate_limit_chat_per_min=100,
        http_pre_dispatch_lease_seconds=pre_lease,
        http_heartbeat_interval_seconds=heartbeat,
        http_dispatch_lease_seconds=dispatch_lease,
        http_claim_max_lifetime_seconds=max_lifetime,
        llm_timeout_seconds=llm_timeout,
        llm_completion_safety_seconds=safety,
        quota_reservation_pre_dispatch_ttl_seconds=res_pre_ttl,
        quota_reservation_dispatch_ttl_seconds=res_disp_ttl,
        llm_concurrency=concurrency,
    )


class _StubRetrieval:
    def __init__(
        self,
        workspace_id: UUID,
        *,
        delay_seconds: float = 0.0,
        started_event: asyncio.Event | None = None,
        proceed_event: asyncio.Event | None = None,
    ) -> None:
        self._workspace_id = workspace_id
        self._delay_seconds = delay_seconds
        self._started_event = started_event
        self._proceed_event = proceed_event

    async def retrieve_and_rerank(
        self,
        *,
        workspace_id: UUID,
        query: str,
        top_k: int | None = None,
        rerank: bool = True,
        apply_min_score: bool = False,
    ) -> RerankedSearchResultDTO:
        if self._started_event is not None:
            self._started_event.set()
        if self._proceed_event is not None:
            await self._proceed_event.wait()
        if self._delay_seconds > 0:
            await asyncio.sleep(self._delay_seconds)
        return RerankedSearchResultDTO(
            hits=[],
            context_passages=[
                ContextPassageDTO(
                    citation_index=1,
                    chunk_id=UUID("00000000-0000-0000-0000-000000000001"),
                    document_id=UUID("00000000-0000-0000-0000-000000000010"),
                    workspace_id=self._workspace_id,
                    filename="policy.pdf",
                    source_url="https://docs.example.com/policy.pdf",
                    page=1,
                    heading="Retention",
                    content="Claims are bounded strictly to a 120-second maximum lifetime.",
                    token_count=10,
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
            latency_ms=3.0,
            rerank_latency_ms=1.0,
        )


def _make_chat_service(
    *,
    factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    retrieval: Any,
    llm: Any,
    conv_repo: ConversationRepository | None = None,
    quota_repo: UsageQuotaRepository | None = None,
    idem_repo: HttpIdempotencyRepository | None = None,
) -> ChatService:
    return ChatService(
        settings=settings,
        retrieval_service=retrieval,
        llm=llm,
        conversation_repo=conv_repo or ConversationRepository(factory),
        quota_repo=quota_repo or UsageQuotaRepository(factory),
        idempotency_repo=idem_repo or HttpIdempotencyRepository(factory),
    )


async def test_idempotent_replay_across_workers_and_fingerprint_conflict(db_env: str) -> None:
    factory = get_session_factory()
    user_id, ws_id = await _create_user_and_workspace(factory)
    settings = _settings(db_env)

    llm1 = FakeLLM("Claims have a 120-second ceiling [1].")
    svc1 = _make_chat_service(
        factory=factory,
        settings=settings,
        retrieval=_StubRetrieval(ws_id),
        llm=llm1,
    )
    key = f"idem-replay-{uuid4()}"
    first = await svc1.chat(
        workspace_id=ws_id,
        user_id=user_id,
        question="What is the claim ceiling?",
        idempotency_key=key,
    )
    assert llm1.call_count == 1

    # Fresh worker replays exact cached ChatResultDTO with zero LLM invocations
    llm2 = FakeLLM("Must not be called [1].")
    svc2 = _make_chat_service(
        factory=factory,
        settings=settings,
        retrieval=_StubRetrieval(ws_id),
        llm=llm2,
    )
    replayed = await svc2.chat(
        workspace_id=ws_id,
        user_id=user_id,
        question="What is the claim ceiling?",
        idempotency_key=key,
    )
    assert llm2.call_count == 0
    assert replayed.conversation_id == first.conversation_id
    assert replayed.message_id == first.message_id
    assert replayed.answer == first.answer
    assert replayed.citations == first.citations

    # Conflicting request body with same Idempotency-Key raises 409 IDEMPOTENCY_KEY_CONFLICT
    with pytest.raises(ConflictError) as exc_info:
        await svc2.chat(
            workspace_id=ws_id,
            user_id=user_id,
            question="Different question body!",
            idempotency_key=key,
        )
    assert exc_info.value.status_code == 409
    assert exc_info.value.code == "IDEMPOTENCY_KEY_CONFLICT"
    assert llm2.call_count == 0

    async with factory() as session:
        msg_cnt = (
            await session.execute(
                text("SELECT COUNT(*) FROM messages WHERE conversation_id = :cid"),
                {"cid": first.conversation_id},
            )
        ).scalar_one()
        res_cnt = (
            await session.execute(
                text("SELECT COUNT(*) FROM token_reservations WHERE user_id = :uid"),
                {"uid": user_id},
            )
        ).scalar_one()
        assert int(msg_cnt) == 2
        assert int(res_cnt) == 1


async def test_concurrent_duplicate_chat_runs_once_and_usage_date_scope_separates_days(
    db_env: str,
) -> None:
    factory = get_session_factory()
    user_id, ws_id = await _create_user_and_workspace(factory)
    settings = _settings(db_env)

    llm = FakeLLM("Single concurrent execution [1].")
    svc = _make_chat_service(
        factory=factory,
        settings=settings,
        retrieval=_StubRetrieval(ws_id, delay_seconds=0.25),
        llm=llm,
    )
    key = f"conc-dup-{uuid4()}"

    r1, r2 = await asyncio.gather(
        svc.chat(workspace_id=ws_id, user_id=user_id, question="Concurrent?", idempotency_key=key),
        svc.chat(workspace_id=ws_id, user_id=user_id, question="Concurrent?", idempotency_key=key),
        return_exceptions=True,
    )
    results = [r for r in (r1, r2) if not isinstance(r, BaseException)]
    conflicts = [r for r in (r1, r2) if isinstance(r, ConflictError)]
    assert len(results) == 1
    assert len(conflicts) == 1
    assert conflicts[0].code == "IDEMPOTENCY_IN_PROGRESS"
    assert llm.call_count == 1

    # Row from yesterday UTC with the same idempotency_key must not collide with today
    yesterday_key = f"yesterday-scope-{uuid4()}"
    yesterday = datetime.now(UTC).date() - timedelta(days=1)
    fp = compute_request_fingerprint(
        workspace_id=ws_id,
        conversation_id=None,
        question="Same key across UTC date boundary",
    )
    async with factory() as session, session.begin():
        session.add(
            HttpIdempotencyKeyModel(
                user_id=user_id,
                workspace_id=ws_id,
                operation="chat",
                usage_date=yesterday,
                idempotency_key=yesterday_key,
                request_fingerprint=fp,
                status="completed",
                lease_token=uuid4(),
                lease_generation=1,
                lease_expires_at=datetime.now(UTC),
                dispatch_started=True,
                expires_at=datetime.now(UTC) + timedelta(hours=1),
                response_status=200,
                response_body={"answer": "old-day"},
            )
        )

    today_res = await svc.chat(
        workspace_id=ws_id,
        user_id=user_id,
        question="Same key across UTC date boundary",
        idempotency_key=yesterday_key,
    )
    assert today_res.answer == "Single concurrent execution [1]."
    assert llm.call_count == 2


async def test_pre_dispatch_and_post_dispatch_crash_recovery(db_env: str) -> None:
    factory = get_session_factory()
    user_id, ws_id = await _create_user_and_workspace(factory)
    quota_repo = UsageQuotaRepository(factory)
    idem_repo = HttpIdempotencyRepository(factory)
    today = datetime.now(UTC).date()

    # 1) Pre-dispatch crash recovery via duplicate arrival
    pre_key = f"pre-crash-{uuid4()}"
    fp_pre = compute_request_fingerprint(workspace_id=ws_id, conversation_id=None, question="Q pre")
    claim_pre, outcome = await idem_repo.acquire_or_lookup_claim(
        user_id=user_id,
        workspace_id=ws_id,
        usage_date=today,
        idempotency_key=pre_key,
        request_fingerprint=fp_pre,
        pre_dispatch_lease_seconds=30.0,
        quota_repo=quota_repo,
    )
    assert outcome == "claimed"
    res_pre = await quota_repo.reserve_quota(
        user_id=user_id,
        usage_date=today,
        idempotency_key=f"res-{pre_key}",
        reserve_tokens=500,
        daily_token_cap=50_000,
    )
    assert await idem_repo.link_reservation(
        claim_id=claim_pre.id,
        lease_token=claim_pre.lease_token,
        lease_generation=claim_pre.lease_generation,
        reservation_id=res_pre.reservation_id,
    )

    # Expire claim lease in DB to simulate process crash
    async with factory() as session, session.begin():
        await session.execute(
            text(
                "UPDATE http_idempotency_keys SET lease_expires_at = now() - interval '2 seconds' "
                "WHERE id = :cid"
            ),
            {"cid": claim_pre.id},
        )

    llm = FakeLLM("Must not invoke LLM on abandoned duplicate [1].")
    svc = _make_chat_service(
        factory=factory,
        settings=_settings(db_env),
        retrieval=_StubRetrieval(ws_id),
        llm=llm,
        quota_repo=quota_repo,
        idem_repo=idem_repo,
    )
    with pytest.raises(ConflictError) as exc_info:
        await svc.chat(
            workspace_id=ws_id,
            user_id=user_id,
            question="Q pre",
            idempotency_key=pre_key,
        )
    assert exc_info.value.code == "IDEMPOTENCY_CLAIM_ABANDONED"
    assert llm.call_count == 0

    reloaded_pre = await idem_repo.get_claim_by_id(claim_pre.id)
    assert reloaded_pre is not None
    assert reloaded_pre.status == "abandoned"
    assert reloaded_pre.lease_generation == 2
    assert reloaded_pre.lease_token != claim_pre.lease_token
    assert await quota_repo.get_daily_usage(user_id=user_id, usage_date=today) == (0, 0)

    # 2) Post-dispatch crash recovery via reconcile_abandoned_claims sweep
    post_key = f"post-crash-{uuid4()}"
    fp_post = compute_request_fingerprint(
        workspace_id=ws_id, conversation_id=None, question="Q post"
    )
    claim_post, _ = await idem_repo.acquire_or_lookup_claim(
        user_id=user_id,
        workspace_id=ws_id,
        usage_date=today,
        idempotency_key=post_key,
        request_fingerprint=fp_post,
        pre_dispatch_lease_seconds=30.0,
        quota_repo=quota_repo,
    )
    res_post = await quota_repo.reserve_quota(
        user_id=user_id,
        usage_date=today,
        idempotency_key=f"res-{post_key}",
        reserve_tokens=600,
        daily_token_cap=50_000,
    )
    assert (
        await idem_repo.begin_dispatch(
            claim_id=claim_post.id,
            lease_token=claim_post.lease_token,
            lease_generation=claim_post.lease_generation,
            reservation_id=res_post.reservation_id,
        )
        is not None
    )
    await quota_repo.mark_dispatched(
        reservation_id=res_post.reservation_id,
        tight_reserve_tokens=320,
        daily_token_cap=50_000,
    )
    async with factory() as session, session.begin():
        await session.execute(
            text(
                "UPDATE http_idempotency_keys SET lease_expires_at = now() - interval '2 seconds' "
                "WHERE id = :cid"
            ),
            {"cid": claim_post.id},
        )
        await session.execute(
            text(
                "UPDATE token_reservations SET expires_at = now() - interval '2 seconds' "
                "WHERE reservation_id = :rid"
            ),
            {"rid": res_post.reservation_id},
        )

    fenced = await idem_repo.reconcile_abandoned_claims(quota_repo=quota_repo)
    assert any(cid == claim_post.id and disp for cid, _, disp in fenced)
    assert await quota_repo.get_daily_usage(user_id=user_id, usage_date=today) == (320, 0)

    # Duplicate arrival on post-dispatch abandoned claim still fails 409 without second LLM call
    with pytest.raises(ConflictError) as exc_post:
        await svc.chat(
            workspace_id=ws_id,
            user_id=user_id,
            question="Q post",
            idempotency_key=post_key,
        )
    assert exc_post.value.code == "IDEMPOTENCY_CLAIM_ABANDONED"
    assert llm.call_count == 0


async def test_immediate_heartbeat_keeps_claim_alive_across_slow_history_and_quota(
    db_env: str,
) -> None:
    factory = get_session_factory()
    user_id, ws_id = await _create_user_and_workspace(factory)
    settings = _settings(
        db_env,
        pre_lease=0.5,
        heartbeat=0.12,
        dispatch_lease=10.0,
        max_lifetime=15.0,
        llm_timeout=3.0,
        safety=5.0,
        res_pre_ttl=15.0,
        res_disp_ttl=10.0,
    )
    conv_repo = ConversationRepository(factory)
    quota_repo = UsageQuotaRepository(factory)
    idem_repo = HttpIdempotencyRepository(factory)

    orig_load = conv_repo.load_snapshot
    orig_reserve = quota_repo.reserve_quota
    observed_linked: list[UUID | None] = []

    async def _slow_load(*args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(0.75)  # Exceeds initial 0.5s lease!
        return await orig_load(*args, **kwargs)

    async def _slow_reserve(*args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(0.75)  # Exceeds another 0.5s rolling window!
        return await orig_reserve(*args, **kwargs)

    conv_repo.load_snapshot = _slow_load  # type: ignore[method-assign]
    quota_repo.reserve_quota = _slow_reserve  # type: ignore[method-assign]

    class _CheckingRetrieval(_StubRetrieval):
        async def retrieve_and_rerank(self, **kwargs: Any) -> RerankedSearchResultDTO:
            async with factory() as session:
                rid = (
                    await session.execute(
                        text(
                            "SELECT reservation_id FROM http_idempotency_keys "
                            "WHERE user_id = :uid LIMIT 1"
                        ),
                        {"uid": user_id},
                    )
                ).scalar_one()
                observed_linked.append(rid)
            return await super().retrieve_and_rerank(**kwargs)

    llm = FakeLLM("Survived slow pre-dispatch under active heartbeat [1].")
    svc = _make_chat_service(
        factory=factory,
        settings=settings,
        retrieval=_CheckingRetrieval(ws_id),
        llm=llm,
        conv_repo=conv_repo,
        quota_repo=quota_repo,
        idem_repo=idem_repo,
    )
    res = await svc.chat(
        workspace_id=ws_id,
        user_id=user_id,
        question="Slow snapshot + quota test",
        idempotency_key=f"hb-alive-{uuid4()}",
    )
    assert res.answer == "Survived slow pre-dispatch under active heartbeat [1]."
    assert observed_linked and observed_linked[0] is not None
    assert llm.call_count == 1


@pytest.mark.parametrize("stage", ["history", "quota", "retrieval", "semaphore"])
async def test_lease_loss_mid_pre_dispatch_stages_aborts_before_llm(
    db_env: str,
    stage: str,
) -> None:
    factory = get_session_factory()
    user_id, ws_id = await _create_user_and_workspace(factory)
    settings = _settings(
        db_env,
        pre_lease=0.5,
        heartbeat=0.08,
        dispatch_lease=10.0,
        max_lifetime=15.0,
        llm_timeout=3.0,
        safety=5.0,
        res_pre_ttl=15.0,
        res_disp_ttl=10.0,
        concurrency=1,
    )
    conv_repo = ConversationRepository(factory)
    quota_repo = UsageQuotaRepository(factory)
    idem_repo = HttpIdempotencyRepository(factory)

    async def _steal_lease() -> None:
        async with factory() as session, session.begin():
            await session.execute(
                text(
                    "UPDATE http_idempotency_keys "
                    "SET status = 'abandoned', lease_generation = lease_generation + 1 "
                    "WHERE user_id = :uid AND status = 'in_progress'"
                ),
                {"uid": user_id},
            )

    orig_load = conv_repo.load_snapshot
    orig_reserve = quota_repo.reserve_quota

    async def _load_hook(*args: Any, **kwargs: Any) -> Any:
        if stage == "history":
            await _steal_lease()
            await asyncio.sleep(0.25)
        return await orig_load(*args, **kwargs)

    async def _reserve_hook(*args: Any, **kwargs: Any) -> Any:
        res = await orig_reserve(*args, **kwargs)
        if stage == "quota":
            await _steal_lease()
            await asyncio.sleep(0.25)
        return res

    conv_repo.load_snapshot = _load_hook  # type: ignore[method-assign]
    quota_repo.reserve_quota = _reserve_hook  # type: ignore[method-assign]

    class _StageRetrieval(_StubRetrieval):
        async def retrieve_and_rerank(self, **kwargs: Any) -> RerankedSearchResultDTO:
            if stage == "retrieval":
                await _steal_lease()
                await asyncio.sleep(0.25)
            return await super().retrieve_and_rerank(**kwargs)

    llm = FakeLLM("Must never dispatch [1].")
    svc = _make_chat_service(
        factory=factory,
        settings=settings,
        retrieval=_StageRetrieval(ws_id),
        llm=llm,
        conv_repo=conv_repo,
        quota_repo=quota_repo,
        idem_repo=idem_repo,
    )

    key = f"loss-{stage}-{uuid4()}"
    if stage == "semaphore":
        await svc._llm_semaphore.acquire()

        async def _steal_during_sem_wait() -> None:
            await asyncio.sleep(0.2)
            await _steal_lease()

        stealer = asyncio.create_task(_steal_during_sem_wait())
        try:
            with pytest.raises(ConflictError) as exc_info:
                await svc.chat(
                    workspace_id=ws_id,
                    user_id=user_id,
                    question="Semaphore wait lease loss",
                    idempotency_key=key,
                )
        finally:
            await stealer
            svc._llm_semaphore.release()
    else:
        with pytest.raises(ConflictError) as exc_info:
            await svc.chat(
                workspace_id=ws_id,
                user_id=user_id,
                question=f"Lease loss at {stage}",
                idempotency_key=key,
            )

    assert exc_info.value.code == "IDEMPOTENCY_CLAIM_ABANDONED"
    assert llm.call_count == 0
    assert await quota_repo.get_daily_usage(
        user_id=user_id, usage_date=datetime.now(UTC).date()
    ) == (
        0,
        0,
    )


async def test_cancellation_mid_retrieval_releases_reservation_marks_failed_and_stops_heartbeat(
    db_env: str,
) -> None:
    factory = get_session_factory()
    user_id, ws_id = await _create_user_and_workspace(factory)
    settings = _settings(db_env, pre_lease=2.0, heartbeat=0.08)
    quota_repo = UsageQuotaRepository(factory)
    idem_repo = HttpIdempotencyRepository(factory)

    started_evt = asyncio.Event()
    proceed_evt = asyncio.Event()
    llm = FakeLLM("Must not run [1].")
    svc = _make_chat_service(
        factory=factory,
        settings=settings,
        retrieval=_StubRetrieval(ws_id, started_event=started_evt, proceed_event=proceed_evt),
        llm=llm,
        quota_repo=quota_repo,
        idem_repo=idem_repo,
    )

    tasks_before = set(asyncio.all_tasks())
    task = asyncio.create_task(
        svc.chat(
            workspace_id=ws_id,
            user_id=user_id,
            question="Cancel me mid-retrieval",
            idempotency_key=f"cancel-key-{uuid4()}",
        )
    )
    await asyncio.wait_for(started_evt.wait(), timeout=3.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert llm.call_count == 0
    assert await quota_repo.get_daily_usage(
        user_id=user_id, usage_date=datetime.now(UTC).date()
    ) == (
        0,
        0,
    )
    async with factory() as session:
        status = (
            await session.execute(
                text("SELECT status FROM http_idempotency_keys WHERE user_id = :uid"),
                {"uid": user_id},
            )
        ).scalar_one()
        assert status == "failed"

    # Give event loop a tick and verify zero leftover background heartbeat tasks
    await asyncio.sleep(0.05)
    remaining = {t for t in asyncio.all_tasks() - tasks_before if not t.done()}
    assert remaining == set()


async def test_claim_age_boundaries_and_double_bounded_timeout(db_env: str) -> None:
    factory = get_session_factory()
    user_id, ws_id = await _create_user_and_workspace(factory)
    quota_repo = UsageQuotaRepository(factory)
    idem_repo = HttpIdempotencyRepository(factory)
    today = datetime.now(UTC).date()

    # Exact 120s ceiling + 95s dispatch + 20s LLM timeout + 15s safety (35s required window)
    cases = [
        (25, True, 95.0),
        (30, True, 90.0),
        (60, True, 60.0),
        (84, True, 36.0),  # Just inside 35s minimum window without clock jitter
        (90, False, 0.0),  # 30s left < 35s required
        (115, False, 0.0),  # 5s left < 35s required
    ]
    for age_secs, expected_ok, expected_rem in cases:
        key = f"age-{age_secs}-{uuid4()}"
        fp = compute_request_fingerprint(workspace_id=ws_id, conversation_id=None, question=key)
        claim, _ = await idem_repo.acquire_or_lookup_claim(
            user_id=user_id,
            workspace_id=ws_id,
            usage_date=today,
            idempotency_key=key,
            request_fingerprint=fp,
            pre_dispatch_lease_seconds=30.0,
            quota_repo=quota_repo,
        )
        res = await quota_repo.reserve_quota(
            user_id=user_id,
            usage_date=today,
            idempotency_key=f"res-{key}",
            reserve_tokens=100,
            daily_token_cap=100_000,
        )
        async with factory() as session, session.begin():
            await session.execute(
                text(
                    "UPDATE http_idempotency_keys "
                    "SET created_at = now() - make_interval(secs => :age), "
                    "    lease_expires_at = now() + interval '30 seconds' "
                    "WHERE id = :cid"
                ),
                {"age": float(age_secs), "cid": claim.id},
            )
        fence = await idem_repo.begin_dispatch(
            claim_id=claim.id,
            lease_token=claim.lease_token,
            lease_generation=claim.lease_generation,
            reservation_id=res.reservation_id,
            dispatch_lease_seconds=95.0,
            max_lifetime_seconds=120.0,
            llm_timeout_seconds=20.0,
            completion_safety_seconds=15.0,
        )
        if expected_ok:
            assert fence is not None
            lease_exp, db_now = fence
            rem = (lease_exp - db_now).total_seconds()
            assert abs(rem - expected_rem) <= 2.0
        else:
            assert fence is None
            await quota_repo.release_reservation(
                reservation_id=res.reservation_id,
                reason="rejected_age_test",
            )

    # End-to-end ChatService double-bounded timeout clamping:
    # Delay slightly between begin_dispatch and mark_dispatched so remaining HTTP lease
    # strictly clamps timeout below settings.llm_timeout_seconds (6.0s).
    settings_clamp = _settings(
        db_env,
        pre_lease=5.0,
        heartbeat=2.0,
        dispatch_lease=11.3,
        max_lifetime=11.3,
        llm_timeout=6.0,
        safety=5.0,
        res_pre_ttl=5.0,
        res_disp_ttl=11.3,
    )
    clamp_quota_repo = UsageQuotaRepository(factory)
    orig_mark_dispatched = clamp_quota_repo.mark_dispatched

    async def _delayed_mark_dispatched(*args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(0.45)
        return await orig_mark_dispatched(*args, **kwargs)

    clamp_quota_repo.mark_dispatched = _delayed_mark_dispatched  # type: ignore[method-assign]
    clamp_llm = FakeLLM("Timeout clamped cleanly [1].")
    svc_clamp = _make_chat_service(
        factory=factory,
        settings=settings_clamp,
        retrieval=_StubRetrieval(ws_id),
        llm=clamp_llm,
        quota_repo=clamp_quota_repo,
    )
    await svc_clamp.chat(
        workspace_id=ws_id,
        user_id=user_id,
        question="Check double-bounded timeout",
        idempotency_key=f"clamp-{uuid4()}",
    )
    assert clamp_llm.call_count == 1
    assert 5.4 <= clamp_llm.calls[0]["timeout"] < 6.0


async def test_provider_completion_budget_inside_vs_overrun_rollback(db_env: str) -> None:
    factory = get_session_factory()
    user_id, ws_id = await _create_user_and_workspace(factory)
    quota_repo = UsageQuotaRepository(factory)
    today = datetime.now(UTC).date()

    # 1) Just inside completion budget -> persists turn and marks claim completed
    settings_ok = _settings(
        db_env,
        pre_lease=2.0,
        heartbeat=0.5,
        dispatch_lease=10.0,
        max_lifetime=15.0,
        llm_timeout=2.0,
        safety=5.0,
        res_pre_ttl=10.0,
        res_disp_ttl=10.0,
    )
    ok_res = await _make_chat_service(
        factory=factory,
        settings=settings_ok,
        retrieval=_StubRetrieval(ws_id),
        llm=FakeLLM("Completed inside budget [1]."),
        quota_repo=quota_repo,
    ).chat(
        workspace_id=ws_id,
        user_id=user_id,
        question="Inside completion budget?",
        idempotency_key=f"budget-in-{uuid4()}",
    )
    assert ok_res.answer == "Completed inside budget [1]."
    used_after_ok, reserved_after_ok = await quota_repo.get_daily_usage(
        user_id=user_id, usage_date=today
    )
    assert used_after_ok > 0 and reserved_after_ok == 0

    # 2) Overrun past 120s HTTP claim ceiling before Step 7 commit ->
    # Step 6 settles quota, Step 7 ownership CAS fails & rolls back ALL messages, fences 'abandoned'
    class _OverrunningLLM:
        def __init__(self) -> None:
            self.call_count = 0

        async def complete_with_usage(
            self,
            messages: list[dict[str, str]],
            *,
            model: str = "fake",
            timeout: float = 20.0,
            max_tokens: int = 1024,
        ) -> LLMCompletionDTO:
            self.call_count += 1
            # Simulate provider call completing just after HTTP claim's max lifetime expired
            async with factory() as session, session.begin():
                await session.execute(
                    text(
                        "UPDATE http_idempotency_keys "
                        "SET lease_expires_at = now() - interval '1 second', "
                        "    created_at = now() - interval '125 seconds' "
                        "WHERE user_id = :uid AND status = 'in_progress'"
                    ),
                    {"uid": user_id},
                )
            return LLMCompletionDTO(
                content="Overran lease before commit [1].",
                usage=LLMUsageDTO(prompt_tokens=60, completion_tokens=25, total_tokens=85),
                model=model,
                finish_reason="stop",
            )

    overrun_llm = _OverrunningLLM()
    svc_overrun = _make_chat_service(
        factory=factory,
        settings=settings_ok,
        retrieval=_StubRetrieval(ws_id),
        llm=overrun_llm,
        quota_repo=quota_repo,
    )
    overrun_key = f"budget-over-{uuid4()}"
    with pytest.raises(ConflictError) as exc_over:
        await svc_overrun.chat(
            workspace_id=ws_id,
            user_id=user_id,
            question="Overrun completion budget?",
            idempotency_key=overrun_key,
        )
    assert exc_over.value.code == "IDEMPOTENCY_CLAIM_ABANDONED"
    assert overrun_llm.call_count == 1

    # Zero messages persisted from the overrun turn; claim fenced 'abandoned'; quota settled (+85)
    async with factory() as session:
        conv_cnt = (
            await session.execute(
                text("SELECT COUNT(*) FROM conversations WHERE user_id = :uid"),
                {"uid": user_id},
            )
        ).scalar_one()
        row = (
            await session.execute(
                text(
                    "SELECT status, lease_expires_at <= now() AS expired "
                    "FROM http_idempotency_keys WHERE idempotency_key = :k"
                ),
                {"k": overrun_key},
            )
        ).one()
        assert int(conv_cnt) == 1  # Only the first successful turn exists
        assert row.status == "abandoned"
        assert row.expired is True

    used_after_over, reserved_after_over = await quota_repo.get_daily_usage(
        user_id=user_id, usage_date=today
    )
    assert used_after_over == used_after_ok + 85
    assert reserved_after_over == 0

    # Duplicate arrival receives 409 without invoking a second LLM call
    with pytest.raises(ConflictError) as exc_dup:
        await svc_overrun.chat(
            workspace_id=ws_id,
            user_id=user_id,
            question="Overrun completion budget?",
            idempotency_key=overrun_key,
        )
    assert exc_dup.value.code == "IDEMPOTENCY_CLAIM_ABANDONED"
    assert overrun_llm.call_count == 1


async def test_concurrent_cte_cleanup_deletes_only_expired_terminal_rows(db_env: str) -> None:
    factory = get_session_factory()
    user_id, ws_id = await _create_user_and_workspace(factory)
    idem_repo = HttpIdempotencyRepository(factory)
    today = datetime.now(UTC).date()
    now = datetime.now(UTC)

    async with factory() as session, session.begin():
        # 20 expired terminal rows (completed / failed / abandoned)
        statuses = ["completed", "failed", "abandoned"]
        for i in range(20):
            status_val = statuses[i % 3]
            session.add(
                HttpIdempotencyKeyModel(
                    user_id=user_id,
                    workspace_id=ws_id,
                    operation="chat",
                    usage_date=today,
                    idempotency_key=f"doomed-{i}",
                    request_fingerprint=f"fp-doomed-{i}",
                    status=status_val,
                    lease_token=uuid4(),
                    lease_generation=1,
                    lease_expires_at=now - timedelta(hours=2),
                    dispatch_started=(i % 2 == 0),
                    response_status=200 if status_val == "completed" else None,
                    response_body={"answer": "expired"} if status_val == "completed" else None,
                    expires_at=now - timedelta(minutes=10 + i),
                )
            )
        # Active in_progress rows (including one whose retention expires_at <= now()) must survive!
        for i, exp_delta in enumerate((timedelta(hours=1), timedelta(minutes=-5))):
            session.add(
                HttpIdempotencyKeyModel(
                    user_id=user_id,
                    workspace_id=ws_id,
                    operation="chat",
                    usage_date=today,
                    idempotency_key=f"active-keep-{i}",
                    request_fingerprint=f"fp-active-{i}",
                    status="in_progress",
                    lease_token=uuid4(),
                    lease_generation=1,
                    lease_expires_at=now + timedelta(seconds=30),
                    dispatch_started=False,
                    expires_at=now + exp_delta,
                )
            )
        # Unexpired completed row must also survive
        session.add(
            HttpIdempotencyKeyModel(
                user_id=user_id,
                workspace_id=ws_id,
                operation="chat",
                usage_date=today,
                idempotency_key="fresh-completed",
                request_fingerprint="fp-fresh",
                status="completed",
                lease_token=uuid4(),
                lease_generation=1,
                lease_expires_at=now,
                dispatch_started=True,
                response_status=200,
                response_body={"answer": "fresh"},
                expires_at=now + timedelta(hours=12),
            )
        )

    deleted_batches = await asyncio.gather(
        *[idem_repo.cleanup_expired_terminal_rows(batch_size=5) for _ in range(6)]
    )
    assert sum(deleted_batches) == 20

    async with factory() as session:
        surviving_keys = set(
            (
                await session.execute(
                    text("SELECT idempotency_key FROM http_idempotency_keys WHERE user_id = :uid"),
                    {"uid": user_id},
                )
            )
            .scalars()
            .all()
        )
        assert surviving_keys == {"active-keep-0", "active-keep-1", "fresh-completed"}
