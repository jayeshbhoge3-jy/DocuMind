"""Integration tests for migration 0003 preflight reconciliation, upgrade, and downgrade."""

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


async def test_migration_0003_reconciles_duplicate_active_jobs_and_is_reversible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Seed duplicate active jobs on 0002, upgrade to 0003, verify guard & downgrade."""
    test_url = _get_test_db_url()
    db_name = test_url.rsplit("/", 1)[-1]
    assert db_name != "documind"

    monkeypatch.setenv("DATABASE_URL", test_url)
    get_settings.cache_clear()

    await _recreate_test_database(test_url, db_name)
    await asyncio.to_thread(_alembic_upgrade, test_url, "0002")

    engine = create_async_engine(test_url)
    doc_id = uuid4()
    running_job_id = uuid4()
    queued_dup_id = uuid4()
    try:
        async with engine.begin() as conn:
            user_id = uuid4()
            ws_id = uuid4()
            await conn.execute(
                text(
                    "INSERT INTO users (id, email, password_hash) "
                    "VALUES (:id, 'mig@example.com', 'hash')"
                ),
                {"id": user_id},
            )
            await conn.execute(
                text("INSERT INTO workspaces (id, owner_id, name) VALUES (:id, :uid, 'MigWS')"),
                {"id": ws_id, "uid": user_id},
            )
            await conn.execute(
                text(
                    "INSERT INTO documents "
                    "(id, workspace_id, uploader_id, kind, sha256, storage_key) "
                    "VALUES (:id, :ws, :uid, 'pdf', 'sha', 'key')"
                ),
                {"id": doc_id, "ws": ws_id, "uid": user_id},
            )
            # Duplicate active jobs on 0002: one running + one older queued
            await conn.execute(
                text(
                    "INSERT INTO ingestion_jobs (id, document_id, kind, state) "
                    "VALUES (:id, :doc, 'ingest', 'running')"
                ),
                {"id": running_job_id, "doc": doc_id},
            )
            await conn.execute(
                text(
                    "INSERT INTO ingestion_jobs (id, document_id, kind, state) "
                    "VALUES (:id, :doc, 'ingest', 'queued')"
                ),
                {"id": queued_dup_id, "doc": doc_id},
            )

        # Upgrade 0002 -> 0003
        await asyncio.to_thread(_alembic_upgrade, test_url, "0003")

        async with engine.begin() as conn:
            running_row = (
                await conn.execute(
                    text(
                        "SELECT state, locked_by, lease_expires_at "
                        "FROM ingestion_jobs WHERE id = :id"
                    ),
                    {"id": running_job_id},
                )
            ).one()
            assert running_row[0] == "running"

            dup_row = (
                await conn.execute(
                    text("SELECT state, error_code FROM ingestion_jobs WHERE id = :id"),
                    {"id": queued_dup_id},
                )
            ).one()
            assert dup_row[0] == "failed"
            assert dup_row[1] == "DUPLICATE_JOB_RECONCILED"

            # Unique index uq_jobs_active_doc_kind blocks a second active job
            with pytest.raises(IntegrityError):
                await conn.execute(
                    text(
                        "INSERT INTO ingestion_jobs (id, document_id, kind, state) "
                        "VALUES (:id, :doc, 'ingest', 'queued')"
                    ),
                    {"id": uuid4(), "doc": doc_id},
                )

        # Verify downgrade 0003 -> 0002 and re-upgrade 0002 -> 0003
        await asyncio.to_thread(_alembic_downgrade, test_url, "0002")
        await asyncio.to_thread(_alembic_upgrade, test_url, "0003")
    finally:
        await engine.dispose()
