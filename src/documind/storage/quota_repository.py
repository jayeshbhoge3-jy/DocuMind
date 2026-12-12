"""PostgreSQL rate-limiting and quota-reservation repository (Phase 6 §3.1–§3.5, §6.1)."""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from datetime import UTC, date, datetime, time, timedelta
from uuid import UUID

from sqlalchemy import func, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from documind.core.errors import (
    ConflictError,
    DocuMindError,
    QuotaExceededError,
    RateLimitError,
    ServiceUnavailableError,
)
from documind.core.logging import get_logger
from documind.domain.models import ReservationStatus, TokenReservationDTO
from documind.storage.models import DailyTokenUsageModel, TokenReservationModel

logger = get_logger(__name__)

_RETRYABLE_PG_SQLSTATES = frozenset({"40P01", "40001"})
_MAX_LEDGER_TXN_ATTEMPTS = 3


def _extract_pg_sqlstate(exc: BaseException) -> str | None:
    cur: BaseException | None = exc
    while cur is not None:
        state = getattr(cur, "sqlstate", None)
        if isinstance(state, str) and state:
            return state
        orig = getattr(cur, "orig", None)
        if isinstance(orig, BaseException) and orig is not cur:
            cur = orig
            continue
        cur = cur.__cause__
    return None


async def run_ledger_txn_with_retry[T](
    operation: Callable[[], Awaitable[T]],
    *,
    max_attempts: int = _MAX_LEDGER_TXN_ATTEMPTS,
) -> T:
    """Retry ledger transactions ONLY on confirmed PG 40P01/40001 rollback SQLSTATEs.

    Never retries connection drops, pool failures, timeouts, or ambiguous commit outcomes.
    """
    attempt = 0
    while True:
        attempt += 1
        try:
            return await operation()
        except DocuMindError:
            raise
        except DBAPIError as exc:
            sqlstate = _extract_pg_sqlstate(exc)
            if sqlstate in _RETRYABLE_PG_SQLSTATES and attempt < max_attempts:
                delay_s = random.uniform(0.01, 0.05)  # noqa: S311
                logger.warning(
                    "quota_ledger_txn_retry",
                    sqlstate=sqlstate,
                    attempt=attempt,
                    delay_ms=round(delay_s * 1000, 1),
                )
                await asyncio.sleep(delay_s)
                continue
            logger.warning(
                "quota_ledger_db_error",
                sqlstate=sqlstate,
                error_type=type(exc).__name__,
                attempt=attempt,
            )
            raise ServiceUnavailableError(
                "Quota ledger temporarily unavailable.",
                code="LLM_UNAVAILABLE",
            ) from exc
        except Exception as exc:
            logger.warning(
                "quota_ledger_unexpected_error",
                error_type=type(exc).__name__,
                attempt=attempt,
            )
            raise ServiceUnavailableError(
                "Quota ledger temporarily unavailable.",
                code="LLM_UNAVAILABLE",
            ) from exc


def _to_reservation_dto(
    row: TokenReservationModel,
    *,
    idempotent_replay: bool = False,
) -> TokenReservationDTO:
    status: ReservationStatus = row.status  # type: ignore[assignment]
    return TokenReservationDTO(
        reservation_id=row.reservation_id,
        user_id=row.user_id,
        usage_date=row.usage_date,
        idempotency_key=row.idempotency_key,
        reserved_tokens=int(row.reserved_tokens),
        actual_tokens=int(row.actual_tokens) if row.actual_tokens is not None else None,
        status=status,
        created_at=row.created_at,
        dispatched_at=row.dispatched_at,
        expires_at=row.expires_at,
        resolved_at=row.resolved_at,
        resolution_reason=row.resolution_reason,
        idempotent_replay=idempotent_replay,
    )


def _seconds_until_next_utc_day(usage_date: date, db_now: datetime) -> int:
    next_midnight = datetime.combine(usage_date + timedelta(days=1), time.min, tzinfo=UTC)
    now_utc = db_now.astimezone(UTC) if db_now.tzinfo else db_now.replace(tzinfo=UTC)
    remaining = int((next_midnight - now_utc).total_seconds())
    return max(1, remaining)


class UsageQuotaRepository:
    """PostgreSQL rate-limiting & four-state quota reservation ledger (parent-first locking)."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def check_and_increment_chat_rate_limit(
        self,
        *,
        user_id: UUID,
        limit_per_min: int,
    ) -> int:
        """Atomically increment the current UTC-minute counter or raise 429 RateLimitError."""
        if limit_per_min <= 0:
            raise RateLimitError(retry_after=60)

        async def _op() -> int:
            async with self._session_factory() as session, session.begin():
                stmt = text(
                    """
                    WITH window_info AS (
                        SELECT
                            date_trunc('minute', now() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC'
                                AS win_start,
                            GREATEST(
                                1,
                                CEIL(
                                    EXTRACT(
                                        EPOCH FROM (
                                            date_trunc('minute', now() AT TIME ZONE 'UTC')
                                            + interval '1 minute'
                                            - (now() AT TIME ZONE 'UTC')
                                        )
                                    )
                                )
                            )::int AS retry_secs
                    ),
                    upserted AS (
                        INSERT INTO chat_rate_limits (user_id, window_start, request_count)
                        SELECT :uid, win_start, 1 FROM window_info
                        ON CONFLICT (user_id, window_start)
                        DO UPDATE SET request_count = chat_rate_limits.request_count + 1
                        WHERE chat_rate_limits.request_count < :limit
                        RETURNING chat_rate_limits.request_count
                    )
                    SELECT
                        (SELECT request_count FROM upserted) AS req_count,
                        (SELECT retry_secs FROM window_info) AS retry_after
                    """
                )
                row = (await session.execute(stmt, {"uid": user_id, "limit": limit_per_min})).one()
                if row.req_count is None:
                    raise RateLimitError(retry_after=int(row.retry_after))
                return int(row.req_count)

        return await run_ledger_txn_with_retry(_op)

    async def _discover_bucket(self, reservation_id: UUID) -> tuple[UUID, date] | None:
        """Non-locking identity lookup (zero locks held before parent lock)."""
        async with self._session_factory() as session:
            stmt = select(
                TokenReservationModel.user_id,
                TokenReservationModel.usage_date,
            ).where(TokenReservationModel.reservation_id == reservation_id)
            row = (await session.execute(stmt)).one_or_none()
            if row is None:
                return None
            return row.user_id, row.usage_date

    @staticmethod
    async def _lock_parent_and_now(
        session: AsyncSession,
        *,
        user_id: UUID,
        usage_date: date,
    ) -> tuple[DailyTokenUsageModel, datetime]:
        parent = (
            await session.execute(
                select(DailyTokenUsageModel)
                .where(
                    DailyTokenUsageModel.user_id == user_id,
                    DailyTokenUsageModel.usage_date == usage_date,
                )
                .with_for_update()
            )
        ).scalar_one_or_none()
        if parent is None:
            logger.error(
                "quota_parent_missing",
                user_id=str(user_id),
                usage_date=usage_date.isoformat(),
            )
            raise ServiceUnavailableError(
                "Daily quota ledger integrity check failed.",
                code="LLM_UNAVAILABLE",
            )
        db_now: datetime = (await session.execute(select(func.now()))).scalar_one()
        return parent, db_now

    @staticmethod
    async def _lock_reservation(
        session: AsyncSession,
        *,
        reservation_id: UUID,
        expected_user_id: UUID,
        expected_usage_date: date,
    ) -> TokenReservationModel:
        row = (
            await session.execute(
                select(TokenReservationModel)
                .where(TokenReservationModel.reservation_id == reservation_id)
                .with_for_update()
            )
        ).scalar_one_or_none()
        if row is None or row.user_id != expected_user_id or row.usage_date != expected_usage_date:
            logger.warning(
                "quota_reservation_missing",
                reservation_id=str(reservation_id),
            )
            raise ServiceUnavailableError(
                "Quota reservation record not found.",
                code="LLM_UNAVAILABLE",
            )
        return row

    @staticmethod
    async def _reconcile_locked_expired_bucket(
        session: AsyncSession,
        *,
        parent: DailyTokenUsageModel,
        db_now: datetime,
        exclude_reservation_id: UUID | None = None,
    ) -> tuple[int, int]:
        stmt = (
            select(TokenReservationModel)
            .where(
                TokenReservationModel.user_id == parent.user_id,
                TokenReservationModel.usage_date == parent.usage_date,
                TokenReservationModel.status.in_(("reserved", "dispatched")),
                TokenReservationModel.expires_at <= db_now,
            )
            .order_by(TokenReservationModel.reservation_id.asc())
            .with_for_update()
        )
        expired_rows = (await session.execute(stmt)).scalars().all()
        released = 0
        settled = 0
        for row in expired_rows:
            if exclude_reservation_id is not None and row.reservation_id == exclude_reservation_id:
                continue
            if row.status == "reserved":
                row.status = "released"
                row.actual_tokens = 0
                row.resolved_at = db_now
                row.resolution_reason = "expired_pre_dispatch"
                parent.reserved_tokens -= int(row.reserved_tokens)
                released += 1
            elif row.status == "dispatched":
                conservative_actual = int(row.reserved_tokens)
                row.status = "settled"
                row.actual_tokens = conservative_actual
                row.resolved_at = db_now
                row.resolution_reason = "expired_dispatched_conservative"
                parent.reserved_tokens -= int(row.reserved_tokens)
                parent.used_tokens += conservative_actual
                settled += 1
        if released or settled:
            parent.updated_at = db_now
        return released, settled

    async def reserve_quota(
        self,
        *,
        user_id: UUID,
        usage_date: date,
        idempotency_key: str,
        reserve_tokens: int,
        daily_token_cap: int,
        pre_dispatch_ttl_seconds: float = 30.0,
    ) -> TokenReservationDTO:
        """Atomically admit or replay a quota reservation under parent-first locking."""
        if reserve_tokens <= 0:
            raise ValueError("reserve_tokens must be > 0")
        if not idempotency_key.strip():
            raise ValueError("idempotency_key must not be blank")

        async def _op() -> TokenReservationDTO:
            rejected_err: QuotaExceededError | None = None
            result: TokenReservationDTO | None = None
            async with self._session_factory() as session, session.begin():
                ensure_stmt = (
                    pg_insert(DailyTokenUsageModel)
                    .values(user_id=user_id, usage_date=usage_date)
                    .on_conflict_do_nothing(index_elements=["user_id", "usage_date"])
                )
                await session.execute(ensure_stmt)

                parent, db_now = await self._lock_parent_and_now(
                    session,
                    user_id=user_id,
                    usage_date=usage_date,
                )

                # Lock matching idempotency row second if present
                existing = (
                    await session.execute(
                        select(TokenReservationModel)
                        .where(
                            TokenReservationModel.user_id == user_id,
                            TokenReservationModel.usage_date == usage_date,
                            TokenReservationModel.idempotency_key == idempotency_key,
                        )
                        .with_for_update()
                    )
                ).scalar_one_or_none()

                if existing is not None:
                    if existing.status == "reserved" and existing.expires_at <= db_now:
                        existing.status = "released"
                        existing.actual_tokens = 0
                        existing.resolved_at = db_now
                        existing.resolution_reason = "expired_pre_dispatch"
                        parent.reserved_tokens -= int(existing.reserved_tokens)
                        parent.updated_at = db_now
                        await session.flush()
                    result = _to_reservation_dto(existing, idempotent_replay=True)
                else:
                    await self._reconcile_locked_expired_bucket(
                        session,
                        parent=parent,
                        db_now=db_now,
                    )

                    if (
                        int(parent.used_tokens) + int(parent.reserved_tokens) + reserve_tokens
                        > daily_token_cap
                    ):
                        await session.flush()
                        retry_after = _seconds_until_next_utc_day(usage_date, db_now)
                        rejected_err = QuotaExceededError(retry_after=retry_after)
                    else:
                        row = TokenReservationModel(
                            user_id=user_id,
                            usage_date=usage_date,
                            idempotency_key=idempotency_key,
                            reserved_tokens=reserve_tokens,
                            status="reserved",
                            expires_at=db_now + timedelta(seconds=pre_dispatch_ttl_seconds),
                        )
                        session.add(row)
                        parent.reserved_tokens += reserve_tokens
                        parent.updated_at = db_now
                        await session.flush()
                        await session.refresh(row)
                        result = _to_reservation_dto(row, idempotent_replay=False)

            if rejected_err is not None:
                raise rejected_err
            assert result is not None
            return result

        return await run_ledger_txn_with_retry(_op)

    async def mark_dispatched(
        self,
        *,
        reservation_id: UUID,
        tight_reserve_tokens: int,
        daily_token_cap: int,
        dispatch_ttl_seconds: float = 90.0,
        http_lease_expires_at: datetime | None = None,
        completion_safety_seconds: float = 15.0,
    ) -> tuple[TokenReservationDTO, datetime]:
        """Fail-closed dispatch gate with fresh dispatch-time quota recheck."""
        if tight_reserve_tokens <= 0:
            raise ValueError("tight_reserve_tokens must be > 0")

        bucket = await self._discover_bucket(reservation_id)
        if bucket is None:
            logger.warning("quota_reservation_missing", reservation_id=str(reservation_id))
            raise ServiceUnavailableError("Quota reservation not found.", code="LLM_UNAVAILABLE")
        uid, udate = bucket

        async def _op() -> tuple[TokenReservationDTO, datetime]:
            rejected_err: DocuMindError | None = None
            outcome: tuple[TokenReservationDTO, datetime] | None = None
            async with self._session_factory() as session, session.begin():
                parent, db_now = await self._lock_parent_and_now(
                    session,
                    user_id=uid,
                    usage_date=udate,
                )
                row = await self._lock_reservation(
                    session,
                    reservation_id=reservation_id,
                    expected_user_id=uid,
                    expected_usage_date=udate,
                )

                old_reserved = int(row.reserved_tokens)
                if row.status != "reserved":
                    rejected_err = ServiceUnavailableError(
                        "Reservation is not in reserved state.",
                        code="LLM_UNAVAILABLE",
                    )
                elif row.expires_at <= db_now:
                    row.status = "released"
                    row.actual_tokens = 0
                    row.resolved_at = db_now
                    row.resolution_reason = "expired_pre_dispatch"
                    parent.reserved_tokens -= old_reserved
                    parent.updated_at = db_now
                    rejected_err = ServiceUnavailableError(
                        "Quota reservation expired prior to dispatch.",
                        code="LLM_UNAVAILABLE",
                    )
                elif (
                    http_lease_expires_at is not None
                    and (http_lease_expires_at - db_now).total_seconds()
                    <= completion_safety_seconds
                ):
                    row.status = "released"
                    row.actual_tokens = 0
                    row.resolved_at = db_now
                    row.resolution_reason = "http_lease_window_insufficient"
                    parent.reserved_tokens -= old_reserved
                    parent.updated_at = db_now
                    rejected_err = ServiceUnavailableError(
                        "HTTP lease remaining cannot preserve completion budget.",
                        code="LLM_UNAVAILABLE",
                    )
                elif tight_reserve_tokens > old_reserved:
                    row.status = "released"
                    row.actual_tokens = 0
                    row.resolved_at = db_now
                    row.resolution_reason = "tightening_exceeded_reservation"
                    parent.reserved_tokens -= old_reserved
                    parent.updated_at = db_now
                    logger.warning(
                        "quota_tightening_exceeded",
                        reservation_id=str(reservation_id),
                        old_reserved=old_reserved,
                        tight_reserved=tight_reserve_tokens,
                    )
                    rejected_err = ServiceUnavailableError(
                        "Pre-dispatch prompt bound exceeded initial quota reservation.",
                        code="LLM_UNAVAILABLE",
                    )
                else:
                    other_reserved = int(parent.reserved_tokens) - old_reserved
                    projected_total = (
                        int(parent.used_tokens) + other_reserved + tight_reserve_tokens
                    )
                    if projected_total > daily_token_cap:
                        row.status = "released"
                        row.actual_tokens = 0
                        row.resolved_at = db_now
                        row.resolution_reason = "dispatch_quota_exhausted"
                        parent.reserved_tokens = other_reserved
                        parent.updated_at = db_now
                        retry_after = _seconds_until_next_utc_day(udate, db_now)
                        rejected_err = QuotaExceededError(retry_after=retry_after)
                    else:
                        row.reserved_tokens = tight_reserve_tokens
                        row.status = "dispatched"
                        row.dispatched_at = db_now
                        row.expires_at = db_now + timedelta(seconds=dispatch_ttl_seconds)
                        parent.reserved_tokens = other_reserved + tight_reserve_tokens
                        parent.updated_at = db_now
                        await session.flush()
                        outcome = (_to_reservation_dto(row), db_now)

            if rejected_err is not None:
                raise rejected_err
            assert outcome is not None
            return outcome

        return await run_ledger_txn_with_retry(_op)

    @staticmethod
    async def _release_locked_row(
        session: AsyncSession,
        *,
        parent: DailyTokenUsageModel,
        row: TokenReservationModel,
        db_now: datetime,
        reason: str,
    ) -> TokenReservationDTO:
        if row.status == "reserved":
            row.status = "released"
            row.actual_tokens = 0
            row.resolved_at = db_now
            row.resolution_reason = reason
            parent.reserved_tokens -= int(row.reserved_tokens)
            parent.updated_at = db_now
            await session.flush()
            return _to_reservation_dto(row)
        if row.status in ("released", "settled"):
            return _to_reservation_dto(row, idempotent_replay=True)
        raise ConflictError(
            code="RESERVATION_ALREADY_DISPATCHED",
            message="Dispatched reservation cannot be released; use conservative settle.",
        )

    async def release_reservation(
        self,
        *,
        reservation_id: UUID,
        reason: str = "released_pre_dispatch",
    ) -> TokenReservationDTO | None:
        """Release a pre-dispatch 'reserved' hold with zero tokens charged (idempotent)."""
        bucket = await self._discover_bucket(reservation_id)
        if bucket is None:
            logger.warning("quota_reservation_missing", reservation_id=str(reservation_id))
            return None
        uid, udate = bucket

        async def _op() -> TokenReservationDTO:
            async with self._session_factory() as session, session.begin():
                parent, db_now = await self._lock_parent_and_now(
                    session,
                    user_id=uid,
                    usage_date=udate,
                )
                row = await self._lock_reservation(
                    session,
                    reservation_id=reservation_id,
                    expected_user_id=uid,
                    expected_usage_date=udate,
                )
                return await self._release_locked_row(
                    session,
                    parent=parent,
                    row=row,
                    db_now=db_now,
                    reason=reason,
                )

        return await run_ledger_txn_with_retry(_op)

    async def release_reservation_by_key(
        self,
        *,
        user_id: UUID,
        usage_date: date,
        idempotency_key: str,
        reason: str = "aborted_pre_dispatch",
    ) -> TokenReservationDTO | None:
        """Release an in-flight pre-dispatch hold identified by idempotency key if present."""

        async def _op() -> TokenReservationDTO | None:
            async with self._session_factory() as session, session.begin():
                parent_row = (
                    await session.execute(
                        select(DailyTokenUsageModel)
                        .where(
                            DailyTokenUsageModel.user_id == user_id,
                            DailyTokenUsageModel.usage_date == usage_date,
                        )
                        .with_for_update()
                    )
                ).scalar_one_or_none()
                if parent_row is None:
                    return None
                db_now: datetime = (await session.execute(select(func.now()))).scalar_one()
                row = (
                    await session.execute(
                        select(TokenReservationModel)
                        .where(
                            TokenReservationModel.user_id == user_id,
                            TokenReservationModel.usage_date == usage_date,
                            TokenReservationModel.idempotency_key == idempotency_key,
                        )
                        .with_for_update()
                    )
                ).scalar_one_or_none()
                if row is None:
                    return None
                return await self._release_locked_row(
                    session,
                    parent=parent_row,
                    row=row,
                    db_now=db_now,
                    reason=reason,
                )

        return await run_ledger_txn_with_retry(_op)

    async def settle_reservation(
        self,
        *,
        reservation_id: UUID,
        actual_tokens: int,
        reason: str = "provider_reported",
    ) -> tuple[TokenReservationDTO, bool]:
        """Settle a dispatched reservation or apply monotonic overage if already settled.

        Returns ``(dto, already_settled_prior)`` where ``already_settled_prior`` is True
        when the row had already transitioned to terminal ``settled`` before this call.
        """
        charged = max(0, int(actual_tokens))
        bucket = await self._discover_bucket(reservation_id)
        if bucket is None:
            logger.warning("quota_reservation_missing", reservation_id=str(reservation_id))
            raise ServiceUnavailableError("Quota reservation not found.", code="LLM_UNAVAILABLE")
        uid, udate = bucket

        async def _op() -> tuple[TokenReservationDTO, bool]:
            async with self._session_factory() as session, session.begin():
                parent, db_now = await self._lock_parent_and_now(
                    session,
                    user_id=uid,
                    usage_date=udate,
                )
                row = await self._lock_reservation(
                    session,
                    reservation_id=reservation_id,
                    expected_user_id=uid,
                    expected_usage_date=udate,
                )

                if row.status == "dispatched":
                    reserved = int(row.reserved_tokens)
                    if charged > reserved:
                        logger.warning(
                            "quota_reservation_overage",
                            reservation_id=str(reservation_id),
                            reserved_tokens=reserved,
                            actual_tokens=charged,
                        )
                    parent.reserved_tokens -= reserved
                    parent.used_tokens += charged
                    parent.updated_at = db_now
                    row.status = "settled"
                    row.actual_tokens = charged
                    row.resolved_at = db_now
                    row.resolution_reason = reason
                    await session.flush()
                    return _to_reservation_dto(row), False

                if row.status == "settled":
                    prev_actual = int(row.actual_tokens or 0)
                    if charged > prev_actual:
                        delta = charged - prev_actual
                        parent.used_tokens += delta
                        parent.updated_at = db_now
                        row.actual_tokens = charged
                        row.resolution_reason = "late_overage_reconciled"
                        logger.warning(
                            "quota_late_overage_reconciled",
                            reservation_id=str(reservation_id),
                            previous_actual=prev_actual,
                            reported_actual=charged,
                            delta=delta,
                        )
                        await session.flush()
                    return _to_reservation_dto(row, idempotent_replay=True), True

                return _to_reservation_dto(row, idempotent_replay=True), True

        return await run_ledger_txn_with_retry(_op)

    async def settle_conservative(
        self,
        *,
        reservation_id: UUID,
        reason: str = "post_dispatch_conservative",
    ) -> TokenReservationDTO | None:
        """Settle dispatched hold conservatively at reserved_tokens (or release if reserved)."""
        bucket = await self._discover_bucket(reservation_id)
        if bucket is None:
            logger.warning("quota_reservation_missing", reservation_id=str(reservation_id))
            return None
        uid, udate = bucket

        async def _op() -> TokenReservationDTO:
            async with self._session_factory() as session, session.begin():
                parent, db_now = await self._lock_parent_and_now(
                    session,
                    user_id=uid,
                    usage_date=udate,
                )
                row = await self._lock_reservation(
                    session,
                    reservation_id=reservation_id,
                    expected_user_id=uid,
                    expected_usage_date=udate,
                )
                if row.status == "dispatched":
                    reserved = int(row.reserved_tokens)
                    parent.reserved_tokens -= reserved
                    parent.used_tokens += reserved
                    parent.updated_at = db_now
                    row.status = "settled"
                    row.actual_tokens = reserved
                    row.resolved_at = db_now
                    row.resolution_reason = reason
                    await session.flush()
                    return _to_reservation_dto(row)
                if row.status == "reserved":
                    parent.reserved_tokens -= int(row.reserved_tokens)
                    parent.updated_at = db_now
                    row.status = "released"
                    row.actual_tokens = 0
                    row.resolved_at = db_now
                    row.resolution_reason = reason
                    await session.flush()
                    return _to_reservation_dto(row)
                return _to_reservation_dto(row, idempotent_replay=True)

        return await run_ledger_txn_with_retry(_op)

    async def reconcile_late_overage(
        self,
        *,
        reservation_id: UUID,
        actual_tokens: int,
    ) -> TokenReservationDTO:
        """Apply monotonic positive overage delta on an already-settled reservation."""
        dto, _already = await self.settle_reservation(
            reservation_id=reservation_id,
            actual_tokens=actual_tokens,
            reason="late_overage_reconciled",
        )
        return dto

    async def reconcile_expired(self) -> tuple[int, int]:
        """Sweep expired reserved/dispatched rows per bucket in canonical lock order."""
        async with self._session_factory() as session:
            buckets = (
                await session.execute(
                    select(
                        TokenReservationModel.user_id,
                        TokenReservationModel.usage_date,
                    )
                    .where(
                        TokenReservationModel.status.in_(("reserved", "dispatched")),
                        TokenReservationModel.expires_at <= func.now(),
                    )
                    .distinct()
                    .order_by(
                        TokenReservationModel.user_id.asc(),
                        TokenReservationModel.usage_date.asc(),
                    )
                )
            ).all()

        total_released = 0
        total_settled = 0
        for uid, udate in buckets:

            async def _sweep_bucket(
                bucket_uid: UUID = uid,
                bucket_date: date = udate,
            ) -> tuple[int, int]:
                async with self._session_factory() as session, session.begin():
                    parent, db_now = await self._lock_parent_and_now(
                        session,
                        user_id=bucket_uid,
                        usage_date=bucket_date,
                    )
                    rel, setl = await self._reconcile_locked_expired_bucket(
                        session,
                        parent=parent,
                        db_now=db_now,
                    )
                    await session.flush()
                    return rel, setl

            rel, setl = await run_ledger_txn_with_retry(_sweep_bucket)
            total_released += rel
            total_settled += setl

        return total_released, total_settled

    async def get_daily_usage(self, *, user_id: UUID, usage_date: date) -> tuple[int, int]:
        """Read current (used_tokens, reserved_tokens) for a (user_id, usage_date) bucket."""
        async with self._session_factory() as session:
            row = (
                await session.execute(
                    select(DailyTokenUsageModel).where(
                        DailyTokenUsageModel.user_id == user_id,
                        DailyTokenUsageModel.usage_date == usage_date,
                    )
                )
            ).scalar_one_or_none()
            if row is None:
                return 0, 0
            return int(row.used_tokens), int(row.reserved_tokens)

    async def cleanup_expired_rate_limits(
        self,
        *,
        retention_hours: int = 24,
        batch_size: int = 500,
    ) -> int:
        """Delete bounded batches of stale chat_rate_limits windows with SKIP LOCKED."""
        if retention_hours < 1 or batch_size < 1:
            return 0
        async with self._session_factory() as session, session.begin():
            stmt = text(
                """
                WITH doomed AS (
                    SELECT user_id, window_start
                    FROM chat_rate_limits
                    WHERE window_start <= now() - make_interval(hours => :retention_hours)
                    ORDER BY window_start ASC, user_id ASC
                    LIMIT :batch_size
                    FOR UPDATE SKIP LOCKED
                )
                DELETE FROM chat_rate_limits AS target
                USING doomed
                WHERE target.user_id = doomed.user_id
                  AND target.window_start = doomed.window_start
                """
            )
            res = await session.execute(
                stmt,
                {"retention_hours": retention_hours, "batch_size": batch_size},
            )
            return int(getattr(res, "rowcount", 0) or 0)
