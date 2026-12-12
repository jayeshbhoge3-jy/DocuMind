"""PostgreSQL leased HTTP-level idempotency repository (Phase 6 §5.1)."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, date, datetime, time, timedelta
from typing import Literal
from uuid import UUID, uuid4

from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from documind.core.errors import ConflictError, ValidationError
from documind.core.logging import get_logger
from documind.domain.models import HttpIdempotencyClaimDTO, HttpIdempotencyStatus
from documind.storage.models import HttpIdempotencyKeyModel
from documind.storage.quota_repository import UsageQuotaRepository

logger = get_logger(__name__)

_MAX_IDEMPOTENCY_KEY_LENGTH = 128


def validate_http_idempotency_key(raw_key: str) -> str:
    """Validate optional HTTP Idempotency-Key header (1..128 printable chars)."""
    trimmed = raw_key.strip()
    if not trimmed or len(raw_key) > _MAX_IDEMPOTENCY_KEY_LENGTH:
        raise ValidationError(
            "INVALID_IDEMPOTENCY_KEY",
            "Idempotency-Key header must be 1..128 non-blank characters.",
        )
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_key):
        raise ValidationError(
            "INVALID_IDEMPOTENCY_KEY",
            "Idempotency-Key header contains invalid control characters.",
        )
    return trimmed


def compute_request_fingerprint(
    *,
    workspace_id: UUID,
    conversation_id: UUID | None,
    question: str,
    mode: str | None = None,
) -> str:
    """Return canonical SHA-256 fingerprint preventing key reuse across different payloads."""
    payload: dict[str, str | None] = {
        "conversation_id": str(conversation_id) if conversation_id is not None else None,
        "question": question.strip(),
        "workspace_id": str(workspace_id),
    }
    if mode is not None:
        payload["mode"] = mode
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _to_claim_dto(row: HttpIdempotencyKeyModel) -> HttpIdempotencyClaimDTO:
    status: HttpIdempotencyStatus = row.status  # type: ignore[assignment]
    return HttpIdempotencyClaimDTO(
        id=row.id,
        user_id=row.user_id,
        workspace_id=row.workspace_id,
        operation=row.operation,
        usage_date=row.usage_date,
        idempotency_key=row.idempotency_key,
        request_fingerprint=row.request_fingerprint,
        status=status,
        lease_token=row.lease_token,
        lease_generation=int(row.lease_generation),
        lease_expires_at=row.lease_expires_at,
        dispatch_started=bool(row.dispatch_started),
        reservation_id=row.reservation_id,
        response_status=row.response_status,
        response_body=dict(row.response_body) if row.response_body is not None else None,
        created_at=row.created_at,
        expires_at=row.expires_at,
        updated_at=row.updated_at,
    )


class HttpIdempotencyRepository:
    """Leased cross-worker HTTP idempotency claims, heartbeat renewal, fencing, and CTE purge."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def acquire_or_lookup_claim(
        self,
        *,
        user_id: UUID,
        workspace_id: UUID,
        usage_date: date,
        idempotency_key: str,
        request_fingerprint: str,
        pre_dispatch_lease_seconds: float = 30.0,
        quota_repo: UsageQuotaRepository | None = None,
    ) -> tuple[HttpIdempotencyClaimDTO, Literal["claimed", "replay_completed"]]:
        """Atomically claim a new HTTP request or resolve conflict/replay/abandoned lease."""
        clean_key = validate_http_idempotency_key(idempotency_key)
        initial_lease_token = uuid4()
        row_expires_at = datetime.combine(usage_date + timedelta(days=1), time(1, 0), tzinfo=UTC)

        conflict_err: ConflictError | None = None
        fenced_res_info: tuple[UUID | None, bool] | None = None
        result: tuple[HttpIdempotencyClaimDTO, Literal["claimed", "replay_completed"]] | None = None

        async with self._session_factory() as session, session.begin():
            insert_stmt = text(
                """
                INSERT INTO http_idempotency_keys (
                    user_id,
                    workspace_id,
                    operation,
                    usage_date,
                    idempotency_key,
                    request_fingerprint,
                    status,
                    lease_token,
                    lease_generation,
                    lease_expires_at,
                    dispatch_started,
                    expires_at
                )
                VALUES (
                    :uid,
                    :ws,
                    'chat',
                    :udate,
                    :ikey,
                    :fp,
                    'in_progress',
                    :tok,
                    1,
                    now() + make_interval(secs => :pre_lease_secs),
                    FALSE,
                    :expires_at
                )
                ON CONFLICT (user_id, workspace_id, operation, usage_date, idempotency_key)
                DO NOTHING
                RETURNING id
                """
            )
            inserted_id = (
                await session.execute(
                    insert_stmt,
                    {
                        "uid": user_id,
                        "ws": workspace_id,
                        "udate": usage_date,
                        "ikey": clean_key,
                        "fp": request_fingerprint,
                        "tok": initial_lease_token,
                        "pre_lease_secs": pre_dispatch_lease_seconds,
                        "expires_at": row_expires_at,
                    },
                )
            ).scalar_one_or_none()

            if inserted_id is not None:
                row = (
                    await session.execute(
                        select(HttpIdempotencyKeyModel).where(
                            HttpIdempotencyKeyModel.id == inserted_id
                        )
                    )
                ).scalar_one()
                result = (_to_claim_dto(row), "claimed")
            else:
                existing = (
                    await session.execute(
                        select(HttpIdempotencyKeyModel)
                        .where(
                            HttpIdempotencyKeyModel.user_id == user_id,
                            HttpIdempotencyKeyModel.workspace_id == workspace_id,
                            HttpIdempotencyKeyModel.operation == "chat",
                            HttpIdempotencyKeyModel.usage_date == usage_date,
                            HttpIdempotencyKeyModel.idempotency_key == clean_key,
                        )
                        .with_for_update()
                    )
                ).scalar_one()
                db_now: datetime = (await session.execute(select(func.now()))).scalar_one()

                if existing.request_fingerprint != request_fingerprint:
                    conflict_err = ConflictError(
                        code="IDEMPOTENCY_KEY_CONFLICT",
                        message="Idempotency-Key was already used with a different request.",
                    )
                elif existing.status == "completed":
                    result = (_to_claim_dto(existing), "replay_completed")
                elif existing.status in ("abandoned", "failed"):
                    conflict_err = ConflictError(
                        code="IDEMPOTENCY_CLAIM_ABANDONED",
                        message=(
                            "Previous request with this Idempotency-Key failed or expired; "
                            "submit a new Idempotency-Key."
                        ),
                    )
                elif existing.lease_expires_at > db_now:
                    conflict_err = ConflictError(
                        code="IDEMPOTENCY_IN_PROGRESS",
                        message="A request with this Idempotency-Key is currently in progress.",
                    )
                else:
                    existing.status = "abandoned"
                    existing.lease_generation = int(existing.lease_generation) + 1
                    existing.lease_token = uuid4()
                    existing.updated_at = db_now
                    fenced_res_info = (existing.reservation_id, bool(existing.dispatch_started))
                    conflict_err = ConflictError(
                        code="IDEMPOTENCY_CLAIM_ABANDONED",
                        message=(
                            "Previous request lease expired; submit a new Idempotency-Key "
                            "to retry safely."
                        ),
                    )

        if fenced_res_info is not None and quota_repo is not None:
            res_id, disp_started = fenced_res_info
            if res_id is not None and not disp_started:
                await quota_repo.release_reservation(
                    reservation_id=res_id,
                    reason="abandoned_http_claim",
                )
            elif disp_started:
                await quota_repo.reconcile_expired()

        if conflict_err is not None:
            raise conflict_err
        assert result is not None
        return result

    async def link_reservation(
        self,
        *,
        claim_id: UUID,
        lease_token: UUID,
        lease_generation: int,
        reservation_id: UUID,
    ) -> bool:
        """Immediately link a committed quota reservation onto the owning pre-dispatch claim."""
        async with self._session_factory() as session, session.begin():
            stmt = text(
                """
                UPDATE http_idempotency_keys
                SET reservation_id = :rid,
                    updated_at = now()
                WHERE id = :hk_id
                  AND status = 'in_progress'
                  AND dispatch_started = FALSE
                  AND lease_token = :tok
                  AND lease_generation = :gen
                  AND lease_expires_at > now()
                RETURNING id
                """
            )
            updated = (
                await session.execute(
                    stmt,
                    {
                        "hk_id": claim_id,
                        "tok": lease_token,
                        "gen": lease_generation,
                        "rid": reservation_id,
                    },
                )
            ).scalar_one_or_none()
            return updated is not None

    async def renew_pre_dispatch_lease(
        self,
        *,
        claim_id: UUID,
        lease_token: UUID,
        lease_generation: int,
        rolling_lease_seconds: float = 30.0,
        max_lifetime_seconds: float = 120.0,
    ) -> bool:
        """Heartbeat CAS renewal capped strictly at created_at + max_lifetime_seconds."""
        async with self._session_factory() as session, session.begin():
            stmt = text(
                """
                UPDATE http_idempotency_keys
                SET lease_expires_at = LEAST(
                        now() + make_interval(secs => :rolling_secs),
                        created_at + make_interval(secs => :max_lifetime_secs)
                    ),
                    updated_at = now()
                WHERE id = :hk_id
                  AND status = 'in_progress'
                  AND dispatch_started = FALSE
                  AND lease_token = :tok
                  AND lease_generation = :gen
                  AND lease_expires_at > now()
                  AND created_at + make_interval(secs => :max_lifetime_secs) > now()
                RETURNING id
                """
            )
            updated = (
                await session.execute(
                    stmt,
                    {
                        "hk_id": claim_id,
                        "tok": lease_token,
                        "gen": lease_generation,
                        "rolling_secs": rolling_lease_seconds,
                        "max_lifetime_secs": max_lifetime_seconds,
                    },
                )
            ).scalar_one_or_none()
            return updated is not None

    async def begin_dispatch(
        self,
        *,
        claim_id: UUID,
        lease_token: UUID,
        lease_generation: int,
        reservation_id: UUID,
        dispatch_lease_seconds: float = 95.0,
        max_lifetime_seconds: float = 120.0,
        llm_timeout_seconds: float = 20.0,
        completion_safety_seconds: float = 15.0,
    ) -> tuple[datetime, datetime] | None:
        """Prove ownership, enforce 120s cap + completion safety budget, and start dispatch."""
        required_window_seconds = llm_timeout_seconds + completion_safety_seconds
        async with self._session_factory() as session, session.begin():
            stmt = text(
                """
                UPDATE http_idempotency_keys
                SET dispatch_started = TRUE,
                    reservation_id = COALESCE(reservation_id, :rid),
                    lease_expires_at = LEAST(
                        now() + make_interval(secs => :dispatch_lease_secs),
                        created_at + make_interval(secs => :max_lifetime_secs)
                    ),
                    updated_at = now()
                WHERE id = :hk_id
                  AND status = 'in_progress'
                  AND lease_token = :tok
                  AND lease_generation = :gen
                  AND lease_expires_at > now()
                  AND LEAST(
                        now() + make_interval(secs => :dispatch_lease_secs),
                        created_at + make_interval(secs => :max_lifetime_secs)
                      ) >= now() + make_interval(secs => :required_window_secs)
                RETURNING lease_expires_at, now() AS db_now
                """
            )
            row = (
                await session.execute(
                    stmt,
                    {
                        "hk_id": claim_id,
                        "tok": lease_token,
                        "gen": lease_generation,
                        "rid": reservation_id,
                        "dispatch_lease_secs": dispatch_lease_seconds,
                        "max_lifetime_secs": max_lifetime_seconds,
                        "required_window_secs": required_window_seconds,
                    },
                )
            ).one_or_none()
            if row is None:
                return None
            return row.lease_expires_at, row.db_now

    async def mark_failed(
        self,
        *,
        claim_id: UUID,
        lease_token: UUID,
        lease_generation: int,
    ) -> bool:
        """CAS-mark an owned active claim failed after a clean pre-commit error."""
        async with self._session_factory() as session, session.begin():
            stmt = text(
                """
                UPDATE http_idempotency_keys
                SET status = 'failed',
                    updated_at = now()
                WHERE id = :hk_id
                  AND status = 'in_progress'
                  AND lease_token = :tok
                  AND lease_generation = :gen
                  AND lease_expires_at > now()
                RETURNING id
                """
            )
            updated = (
                await session.execute(
                    stmt,
                    {
                        "hk_id": claim_id,
                        "tok": lease_token,
                        "gen": lease_generation,
                    },
                )
            ).scalar_one_or_none()
            return updated is not None

    async def fence_expired_claim(
        self,
        *,
        claim_id: UUID,
        lease_token: UUID,
        lease_generation: int,
    ) -> bool:
        """Fence an expired in-progress claim to terminal 'abandoned' after overrun."""
        async with self._session_factory() as session, session.begin():
            stmt = text(
                """
                UPDATE http_idempotency_keys
                SET status = 'abandoned',
                    lease_generation = lease_generation + 1,
                    lease_token = gen_random_uuid(),
                    updated_at = now()
                WHERE id = :hk_id
                  AND status = 'in_progress'
                  AND lease_token = :tok
                  AND lease_generation = :gen
                  AND lease_expires_at <= now()
                RETURNING id
                """
            )
            updated = (
                await session.execute(
                    stmt,
                    {
                        "hk_id": claim_id,
                        "tok": lease_token,
                        "gen": lease_generation,
                    },
                )
            ).scalar_one_or_none()
            return updated is not None

    async def reconcile_abandoned_claims(
        self,
        *,
        quota_repo: UsageQuotaRepository | None = None,
    ) -> list[tuple[UUID, UUID | None, bool]]:
        """Startup/periodic sweep fencing expired 'in_progress' HTTP claims to 'abandoned'."""
        fenced: list[tuple[UUID, UUID | None, bool]] = []
        async with self._session_factory() as session, session.begin():
            stmt = text(
                """
                WITH expired AS (
                    SELECT id
                    FROM http_idempotency_keys
                    WHERE status = 'in_progress'
                      AND lease_expires_at <= now()
                    ORDER BY lease_expires_at ASC, id ASC
                    FOR UPDATE SKIP LOCKED
                )
                UPDATE http_idempotency_keys AS target
                SET status = 'abandoned',
                    lease_generation = target.lease_generation + 1,
                    lease_token = gen_random_uuid(),
                    updated_at = now()
                FROM expired
                WHERE target.id = expired.id
                  AND target.status = 'in_progress'
                  AND target.lease_expires_at <= now()
                RETURNING target.id, target.reservation_id, target.dispatch_started
                """
            )
            rows = (await session.execute(stmt)).all()
            fenced = [(r.id, r.reservation_id, bool(r.dispatch_started)) for r in rows]

        if fenced and quota_repo is not None:
            has_dispatched = False
            for _hk_id, res_id, disp_started in fenced:
                if res_id is not None and not disp_started:
                    await quota_repo.release_reservation(
                        reservation_id=res_id,
                        reason="abandoned_http_claim_sweep",
                    )
                elif disp_started:
                    has_dispatched = True
            if has_dispatched:
                await quota_repo.reconcile_expired()

        return fenced

    async def cleanup_expired_terminal_rows(self, *, batch_size: int = 100) -> int:
        """Delete bounded batches of retention-expired terminal rows with SKIP LOCKED."""
        if batch_size < 1:
            return 0
        async with self._session_factory() as session, session.begin():
            stmt = text(
                """
                WITH doomed AS (
                    SELECT id
                    FROM http_idempotency_keys
                    WHERE expires_at <= now()
                      AND status IN ('completed', 'failed', 'abandoned')
                    ORDER BY expires_at ASC, id ASC
                    LIMIT :batch_size
                    FOR UPDATE SKIP LOCKED
                )
                DELETE FROM http_idempotency_keys AS target
                USING doomed
                WHERE target.id = doomed.id
                  AND target.expires_at <= now()
                  AND target.status IN ('completed', 'failed', 'abandoned')
                """
            )
            res = await session.execute(stmt, {"batch_size": batch_size})
            return int(getattr(res, "rowcount", 0) or 0)

    async def get_claim_by_id(self, claim_id: UUID) -> HttpIdempotencyClaimDTO | None:
        """Inspect an HTTP idempotency claim record by ID."""
        async with self._session_factory() as session:
            row = (
                await session.execute(
                    select(HttpIdempotencyKeyModel).where(HttpIdempotencyKeyModel.id == claim_id)
                )
            ).scalar_one_or_none()
            return _to_claim_dto(row) if row is not None else None
