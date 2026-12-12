"""Integration tests for Migration 0005 upgrade, downgrade, backfill, and trigger FSM."""

from __future__ import annotations

import asyncio
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.ext.asyncio import create_async_engine

from documind.core.settings import get_settings
from tests.integration.conftest import _get_test_db_url, _recreate_test_database

pytestmark = pytest.mark.integration

_ROOT_DIR = Path(__file__).resolve().parents[2]


def _alembic_upgrade(url: str, rev: str) -> None:
    cfg = Config(str(_ROOT_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(_ROOT_DIR / "migrations"))
    cfg.set_main_option("sqlalchemy.url", url)
    command.upgrade(cfg, rev)


def _alembic_downgrade(url: str, rev: str) -> None:
    cfg = Config(str(_ROOT_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(_ROOT_DIR / "migrations"))
    cfg.set_main_option("sqlalchemy.url", url)
    command.downgrade(cfg, rev)


async def test_migration_0005_backfill_constraints_triggers_and_reversibility(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 0004 -> 0005 -> 0004 -> 0005 on isolated documind_test DB with tied timestamps."""
    test_url = _get_test_db_url()
    db_name = test_url.rsplit("/", 1)[-1]
    assert db_name != "documind", "Migration tests must never target the dev database"

    monkeypatch.setenv("DATABASE_URL", test_url)
    get_settings.cache_clear()

    await _recreate_test_database(test_url, db_name)
    await asyncio.to_thread(_alembic_upgrade, test_url, "0004")

    engine = create_async_engine(test_url)
    user_id = uuid4()
    ws_id = uuid4()
    conv_id = uuid4()
    # Deterministic UUID ordering on tied created_at timestamp
    msg_ids = sorted([uuid4(), uuid4(), uuid4()])
    tied_ts = datetime(2026, 12, 2, 10, 0, 0, tzinfo=UTC)
    try:
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    "INSERT INTO users (id, email, password_hash) "
                    "VALUES (:id, 'mig05@example.com', 'hash')"
                ),
                {"id": user_id},
            )
            await conn.execute(
                text("INSERT INTO workspaces (id, owner_id, name) VALUES (:id, :uid, 'Mig05WS')"),
                {"id": ws_id, "uid": user_id},
            )
            await conn.execute(
                text(
                    "INSERT INTO conversations (id, workspace_id, user_id, title) "
                    "VALUES (:id, :ws, :uid, 'Seed Conv')"
                ),
                {"id": conv_id, "ws": ws_id, "uid": user_id},
            )
            # Insert out of UUID order with identical created_at timestamps
            for mid, role, body in (
                (msg_ids[2], "user", "third by uuid"),
                (msg_ids[0], "user", "first by uuid"),
                (msg_ids[1], "assistant", "second by uuid"),
            ):
                await conn.execute(
                    text(
                        "INSERT INTO messages (id, conversation_id, role, content, created_at) "
                        "VALUES (:id, :cid, :role, :body, :ts)"
                    ),
                    {"id": mid, "cid": conv_id, "role": role, "body": body, "ts": tied_ts},
                )

        # Upgrade 0004 -> 0005
        await asyncio.to_thread(_alembic_upgrade, test_url, "0005")

        async with engine.connect() as conn:
            rows = (
                await conn.execute(
                    text("SELECT id, seq FROM messages WHERE conversation_id = :cid ORDER BY seq"),
                    {"cid": conv_id},
                )
            ).all()
            assert [(UUID(str(r[0])), r[1]) for r in rows] == [
                (msg_ids[0], 1),
                (msg_ids[1], 2),
                (msg_ids[2], 3),
            ]

            idx_names = set(
                (
                    await conn.execute(
                        text(
                            "SELECT indexname FROM pg_indexes WHERE tablename IN "
                            "('messages', 'token_reservations', 'http_idempotency_keys', "
                            "'chat_rate_limits')"
                        )
                    )
                )
                .scalars()
                .all()
            )
            assert {
                "ix_chat_rate_limits_window",
                "ix_token_reservations_active_user_date",
                "ix_token_reservations_active_expiry",
                "ix_http_idempotency_lease_active",
                "ix_http_idempotency_retention",
                "uq_messages_conv_seq",
            }.issubset(idx_names)
            assert "ix_messages_conv_seq" not in idx_names

        # Verify unique seq enforcement on messages
        with pytest.raises(IntegrityError):
            async with engine.begin() as conn:
                await conn.execute(
                    text(
                        "INSERT INTO messages (id, conversation_id, seq, role, content) "
                        "VALUES (:id, :cid, 1, 'user', 'dup seq')"
                    ),
                    {"id": uuid4(), "cid": conv_id},
                )

        # Verify token_reservations constraints & trigger FSM
        usage_day = date(2026, 12, 2)
        res_dispatched = uuid4()
        res_released = uuid4()
        async with engine.begin() as conn:
            await conn.execute(
                text("INSERT INTO daily_token_usage (user_id, usage_date) VALUES (:uid, :udate)"),
                {"uid": user_id, "udate": usage_day},
            )
            await conn.execute(
                text(
                    "INSERT INTO token_reservations "
                    "(reservation_id, user_id, usage_date, idempotency_key, "
                    "reserved_tokens, status, expires_at) "
                    "VALUES (:rid, :uid, :udate, 'req-1', 1000, 'reserved', :exp)"
                ),
                {
                    "rid": res_dispatched,
                    "uid": user_id,
                    "udate": usage_day,
                    "exp": tied_ts + timedelta(minutes=5),
                },
            )
            await conn.execute(
                text(
                    "INSERT INTO token_reservations "
                    "(reservation_id, user_id, usage_date, idempotency_key, "
                    "reserved_tokens, status, expires_at) "
                    "VALUES (:rid, :uid, :udate, 'req-2', 800, 'reserved', :exp)"
                ),
                {
                    "rid": res_released,
                    "uid": user_id,
                    "udate": usage_day,
                    "exp": tied_ts + timedelta(minutes=5),
                },
            )

        # Trigger rejects tightening above original reservation
        with pytest.raises(DBAPIError):
            async with engine.begin() as conn:
                await conn.execute(
                    text(
                        "UPDATE token_reservations "
                        "SET status = 'dispatched', reserved_tokens = 1001, dispatched_at = now() "
                        "WHERE reservation_id = :rid"
                    ),
                    {"rid": res_dispatched},
                )

        # Valid reserved -> dispatched -> settled -> monotonic overage delta
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    "UPDATE token_reservations "
                    "SET status = 'dispatched', reserved_tokens = 700, dispatched_at = now() "
                    "WHERE reservation_id = :rid"
                ),
                {"rid": res_dispatched},
            )
            await conn.execute(
                text(
                    "UPDATE token_reservations "
                    "SET status = 'settled', actual_tokens = 650, resolved_at = now(), "
                    "resolution_reason = 'provider_reported' "
                    "WHERE reservation_id = :rid"
                ),
                {"rid": res_dispatched},
            )
            # Monotonic positive overage reconciliation allowed
            await conn.execute(
                text(
                    "UPDATE token_reservations SET actual_tokens = 800 WHERE reservation_id = :rid"
                ),
                {"rid": res_dispatched},
            )

        # Settled cannot decrease actual_tokens or revert status
        with pytest.raises(DBAPIError):
            async with engine.begin() as conn:
                await conn.execute(
                    text(
                        "UPDATE token_reservations SET actual_tokens = 799 "
                        "WHERE reservation_id = :rid"
                    ),
                    {"rid": res_dispatched},
                )
        with pytest.raises(DBAPIError):
            async with engine.begin() as conn:
                await conn.execute(
                    text(
                        "UPDATE token_reservations SET status = 'dispatched' "
                        "WHERE reservation_id = :rid"
                    ),
                    {"rid": res_dispatched},
                )

        # Released is terminal & immutable
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    "UPDATE token_reservations "
                    "SET status = 'released', actual_tokens = 0, resolved_at = now() "
                    "WHERE reservation_id = :rid"
                ),
                {"rid": res_released},
            )
        with pytest.raises(DBAPIError):
            async with engine.begin() as conn:
                await conn.execute(
                    text(
                        "UPDATE token_reservations SET status = 'dispatched', "
                        "dispatched_at = now() WHERE reservation_id = :rid"
                    ),
                    {"rid": res_released},
                )

        # http_idempotency_keys constraint checks
        with pytest.raises(IntegrityError):
            async with engine.begin() as conn:
                await conn.execute(
                    text(
                        "INSERT INTO http_idempotency_keys "
                        "(user_id, workspace_id, operation, usage_date, idempotency_key, "
                        "request_fingerprint, status, lease_expires_at, expires_at) "
                        "VALUES (:uid, :ws, 'chat', :udate, 'bad-complete', 'fp', "
                        "'completed', now(), now())"
                    ),
                    {"uid": user_id, "ws": ws_id, "udate": usage_day},
                )

        # Downgrade 0005 -> 0004 cleanly drops new schema objects
        await asyncio.to_thread(_alembic_downgrade, test_url, "0004")

        async with engine.connect() as conn:
            remaining_tables = (
                (
                    await conn.execute(
                        text(
                            "SELECT tablename FROM pg_tables "
                            "WHERE schemaname = 'public' "
                            "AND tablename IN ('chat_rate_limits', 'daily_token_usage', "
                            "'token_reservations', 'http_idempotency_keys')"
                        )
                    )
                )
                .scalars()
                .all()
            )
            assert remaining_tables == []

            remaining_msg_cols = (
                (
                    await conn.execute(
                        text(
                            "SELECT column_name FROM information_schema.columns "
                            "WHERE table_name = 'messages' "
                            "AND column_name IN ('seq', 'prompt_tokens', 'completion_tokens')"
                        )
                    )
                )
                .scalars()
                .all()
            )
            assert remaining_msg_cols == []

        # Re-upgrade 0004 -> 0005 succeeds cleanly
        await asyncio.to_thread(_alembic_upgrade, test_url, "0005")
    finally:
        await engine.dispose()
        get_settings.cache_clear()
