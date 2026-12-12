"""Integration tests for migration 0004 upgrade, downgrade, and re-upgrade on documind_test."""

from __future__ import annotations

import asyncio
from pathlib import Path
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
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


async def test_migration_0004_upgrade_downgrade_and_reupgrade(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify migration 0004 upgrades Phase 2 rows, downgrades cleanly, and re-upgrades."""
    test_url = _get_test_db_url()
    db_name = test_url.rsplit("/", 1)[-1]
    assert db_name != "documind", "Migration tests must never target the dev database"

    monkeypatch.setenv("DATABASE_URL", test_url)
    get_settings.cache_clear()

    await _recreate_test_database(test_url, db_name)
    await asyncio.to_thread(_alembic_upgrade, test_url, "0003")

    engine = create_async_engine(test_url)
    user_id = uuid4()
    ws_id = uuid4()
    doc_id = uuid4()
    chunk_id = uuid4()
    try:
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    "INSERT INTO users (id, email, password_hash) "
                    "VALUES (:id, 'mig04@example.com', 'hash')"
                ),
                {"id": user_id},
            )
            await conn.execute(
                text("INSERT INTO workspaces (id, owner_id, name) VALUES (:id, :uid, 'Mig04WS')"),
                {"id": ws_id, "uid": user_id},
            )
            await conn.execute(
                text(
                    "INSERT INTO documents "
                    "(id, workspace_id, uploader_id, kind, sha256, storage_key) "
                    "VALUES (:id, :ws, :uid, 'pdf', 'sha04', 'key04')"
                ),
                {"id": doc_id, "ws": ws_id, "uid": user_id},
            )
            await conn.execute(
                text(
                    "INSERT INTO chunks "
                    "(id, document_id, workspace_id, chunk_index, content, token_count, "
                    "content_hash, chunker_version, embedding_model) "
                    "VALUES (:id, :doc, :ws, 0, 'hello chunk', 2, "
                    "'chash', 'rc-512-64-v1', 'pending')"
                ),
                {"id": chunk_id, "doc": doc_id, "ws": ws_id},
            )

        # Upgrade 0003 -> 0004
        await asyncio.to_thread(_alembic_upgrade, test_url, "0004")

        async with engine.connect() as conn:
            dim_val = (
                await conn.execute(
                    text("SELECT embedding_dim FROM chunks WHERE id = :id"),
                    {"id": chunk_id},
                )
            ).scalar_one()
            assert dim_val == 0

            ws_cols = (
                (
                    await conn.execute(
                        text(
                            "SELECT column_name FROM information_schema.columns "
                            "WHERE table_name = 'workspaces' "
                            "AND column_name LIKE 'active_embedding_%'"
                        )
                    )
                )
                .scalars()
                .all()
            )
            assert set(ws_cols) == {
                "active_embedding_model",
                "active_embedding_version",
                "active_embedding_dim",
            }

            idx_exists = (
                await conn.execute(
                    text(
                        "SELECT 1 FROM pg_indexes "
                        "WHERE tablename = 'chunks' AND indexname = 'ix_chunks_ws_model_dim'"
                    )
                )
            ).scalar_one_or_none()
            assert idx_exists == 1

        # Negative embedding_dim rejected by ck_chunks_embedding_dim_nonneg
        with pytest.raises(IntegrityError):
            async with engine.begin() as conn:
                await conn.execute(
                    text("UPDATE chunks SET embedding_dim = -1 WHERE id = :id"),
                    {"id": chunk_id},
                )

        # Zero workspace active_embedding_dim rejected
        with pytest.raises(IntegrityError):
            async with engine.begin() as conn:
                await conn.execute(
                    text("UPDATE workspaces SET active_embedding_dim = 0 WHERE id = :id"),
                    {"id": ws_id},
                )

        # Downgrade 0004 -> 0003 cleanly removes added columns and index
        await asyncio.to_thread(_alembic_downgrade, test_url, "0003")

        async with engine.connect() as conn:
            cols_after_down = (
                (
                    await conn.execute(
                        text(
                            "SELECT column_name FROM information_schema.columns "
                            "WHERE table_name IN ('chunks', 'workspaces') "
                            "AND column_name IN ('embedding_dim', 'active_embedding_model')"
                        )
                    )
                )
                .scalars()
                .all()
            )
            assert cols_after_down == []

        # Re-upgrade 0003 -> 0004 succeeds cleanly
        await asyncio.to_thread(_alembic_upgrade, test_url, "0004")
    finally:
        await engine.dispose()
        get_settings.cache_clear()
