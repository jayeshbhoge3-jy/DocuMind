"""Fixtures for isolated PostgreSQL integration tests.

Uses a separate `documind_test` database on port 5433 and never touches
the development `documind` database.
"""

from __future__ import annotations

import os
from collections.abc import AsyncGenerator
from pathlib import Path
from urllib.parse import urlparse, urlunparse

import asyncpg
import httpx
import pytest
from alembic import command
from alembic.config import Config
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from documind.api.app import create_app
from documind.api.documents import get_object_store
from documind.core.settings import get_settings
from documind.domain.fakes import FakeObjectStore, FakeVectorStore
from documind.domain.ports import ObjectStore, VectorStore
from documind.retrieval.vector_store import ChromaVectorStore
from documind.storage.database import close_db, get_session_factory, init_db
from documind.storage.object_store import S3ObjectStore

_DEFAULT_TEST_DB_URL = "postgresql+asyncpg://documind:documind@localhost:5433/documind_test"
_ROOT_DIR = Path(__file__).resolve().parents[2]


def _get_test_db_url() -> str:
    return os.environ.get("TEST_DATABASE_URL", _DEFAULT_TEST_DB_URL)


def _derive_admin_db_url(test_db_url: str) -> str:
    """Build a synchronous asyncpg URL targeting the `postgres` maintenance DB."""
    parsed = urlparse(test_db_url.replace("postgresql+asyncpg://", "postgresql://", 1))
    return urlunparse(parsed._replace(path="/postgres"))


async def _recreate_test_database(test_db_url: str, test_db_name: str) -> None:
    """Drop and recreate the isolated test database."""
    conn = await asyncpg.connect(_derive_admin_db_url(test_db_url))
    try:
        await conn.execute(
            """
            SELECT pg_terminate_backend(pid)
            FROM pg_stat_activity
            WHERE datname = $1 AND pid <> pg_backend_pid()
            """,
            test_db_name,
        )
        await conn.execute(f'DROP DATABASE IF EXISTS "{test_db_name}"')
        await conn.execute(f'CREATE DATABASE "{test_db_name}" OWNER documind')
    finally:
        await conn.close()


def _run_migrations_sync(database_url: str) -> None:
    alembic_cfg = Config(str(_ROOT_DIR / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(_ROOT_DIR / "migrations"))
    alembic_cfg.set_main_option("sqlalchemy.url", database_url)
    command.upgrade(alembic_cfg, "head")


@pytest.fixture
async def db_env(monkeypatch: pytest.MonkeyPatch) -> AsyncGenerator[str, None]:
    """Provision a clean isolated `documind_test` DB with migration 0002 applied."""
    test_db_url = _get_test_db_url()
    db_name = test_db_url.rsplit("/", 1)[-1]
    assert db_name != "documind", "Integration tests must never run against the dev database"

    monkeypatch.setenv("DATABASE_URL", test_db_url)
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("DEBUG", "true")
    monkeypatch.setenv("JWT_SECRET", "integration-test-jwt-secret-32-bytes-minimum")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "fake")
    monkeypatch.setenv("EMBEDDING_MODEL", "text-embedding-3-small")
    monkeypatch.setenv("EMBEDDING_MODEL_VERSION", "v1")
    monkeypatch.setenv("EMBEDDING_DIM", "16")
    monkeypatch.setenv("RERANKER_PROVIDER", "fake")
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    get_settings.cache_clear()

    await _recreate_test_database(test_db_url, db_name)

    # Run Alembic upgrade in a worker thread since env.py uses asyncio.run()
    import asyncio

    await asyncio.to_thread(_run_migrations_sync, test_db_url)

    await init_db(test_db_url)
    try:
        yield test_db_url
    finally:
        await close_db()
        get_settings.cache_clear()


@pytest.fixture
async def db_session(db_env: str) -> AsyncGenerator[AsyncSession, None]:
    """Yield an async session bound to the isolated test database."""
    factory = get_session_factory()
    async with factory() as session:
        yield session


@pytest.fixture
async def object_store(monkeypatch: pytest.MonkeyPatch) -> AsyncGenerator[ObjectStore, None]:
    """Isolated MinIO test bucket (documind-test) if MinIO is running, else FakeObjectStore."""
    endpoint = os.environ.get("TEST_OBJECT_STORE_ENDPOINT", "http://localhost:9000")
    access_key = os.environ.get("OBJECT_STORE_ACCESS_KEY", "minioadmin")
    secret_key = os.environ.get("OBJECT_STORE_SECRET_KEY", "minioadmin")
    bucket = "documind-test"

    monkeypatch.setenv("OBJECT_STORE_ENDPOINT", endpoint)
    monkeypatch.setenv("OBJECT_STORE_BUCKET", bucket)
    monkeypatch.setenv("OBJECT_STORE_ACCESS_KEY", access_key)
    monkeypatch.setenv("OBJECT_STORE_SECRET_KEY", secret_key)
    get_settings.cache_clear()

    store: ObjectStore
    s3 = S3ObjectStore(
        endpoint_url=endpoint,
        bucket=bucket,
        access_key=access_key,
        secret_key=secret_key,
    )
    try:
        await s3.ensure_bucket()
        store = s3
    except Exception:
        store = FakeObjectStore()

    yield store


class _TrackedChromaVectorStore(ChromaVectorStore):
    """Test wrapper that cleans up only collections touched by the current test."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self.touched_collections: set[str] = set()

    async def upsert(
        self,
        workspace_id: str,
        items: object,
        *,
        collection_name: str | None = None,
        expected_dim: int | None = None,
        embedding_model: str | None = None,
    ) -> None:
        self.touched_collections.add(self._default_collection(workspace_id, collection_name))
        await super().upsert(
            workspace_id,
            items,  # type: ignore[arg-type]
            collection_name=collection_name,
            expected_dim=expected_dim,
            embedding_model=embedding_model,
        )


@pytest.fixture
async def vector_store(monkeypatch: pytest.MonkeyPatch) -> AsyncGenerator[VectorStore, None]:
    """Isolated ChromaDB client if live Chroma is reachable, else FakeVectorStore."""
    chroma_host = os.environ.get("TEST_CHROMA_HOST", "localhost")
    chroma_port = os.environ.get("TEST_CHROMA_PORT", "8000")
    monkeypatch.setenv("CHROMA_HOST", chroma_host)
    monkeypatch.setenv("CHROMA_PORT", chroma_port)
    get_settings.cache_clear()

    base_url = f"http://{chroma_host}:{chroma_port}"
    tracked = _TrackedChromaVectorStore(base_url=base_url, timeout_seconds=5.0)
    try:
        async with httpx.AsyncClient(timeout=1.5) as probe:
            r = await probe.get(f"{base_url}/api/v1/heartbeat")
            r.raise_for_status()
        yield tracked
        for col in list(tracked.touched_collections):
            await tracked.delete_collection(col)
    except Exception:
        yield FakeVectorStore()
    finally:
        await tracked.aclose()


@pytest.fixture
async def api_client(db_env: str, object_store: ObjectStore) -> AsyncGenerator[AsyncClient, None]:
    """Async HTTP client wired to the FastAPI app, isolated test DB, and test ObjectStore."""
    app = create_app()
    app.dependency_overrides[get_object_store] = lambda: object_store
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://localhost:8080") as ac:
        yield ac
