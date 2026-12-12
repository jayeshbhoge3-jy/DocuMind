"""Unit tests for Slice 9.3: S3 health checks, DB pool config, pagination, BM25 locks, cleanup."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

import pytest
from botocore.exceptions import ClientError
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError as PydanticValidationError
from sqlalchemy.dialects import postgresql
from workers.ingest import run_periodic_cleanup

from documind.api.app import create_app
from documind.api.chat import get_chat_service
from documind.api.health import _check_object_storage
from documind.api.schemas import ConversationListResponse
from documind.core.security import create_access_token
from documind.core.settings import Settings, get_settings
from documind.domain.models import ConversationSummaryDTO, UserAuthDTO, WorkspaceDTO
from documind.retrieval.lexical import BM25LexicalIndex
from documind.storage import database
from documind.storage.conversation_repository import ConversationRepository
from documind.storage.database import get_session
from documind.storage.object_store import S3ObjectStore
from documind.storage.quota_repository import UsageQuotaRepository
from documind.storage.repositories import UserRepository, WorkspaceRepository

_PG_DIALECT = postgresql.dialect()  # type: ignore[no-untyped-call]


def _make_settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "_env_file": None,
        "database_url": "postgresql+asyncpg://user:pass@localhost:5433/db",
        "jwt_secret": "unit-test-jwt-secret-at-least-32-bytes-long",
    }
    defaults.update(overrides)
    return Settings(**defaults)


async def test_s3_health_check_and_addressing_style() -> None:
    store = S3ObjectStore(
        endpoint_url="https://s3.us-east-1.amazonaws.com",
        bucket="documind-prod",
        access_key="ak",
        secret_key="sk",
        addressing_style="virtual",
    )
    assert store._client.meta.config.s3 == {"addressing_style": "virtual"}
    assert store._health_client.meta.config.retries == {
        "total_max_attempts": 1,
        "mode": "standard",
    }

    settings = _make_settings(
        object_store_endpoint="https://s3.us-east-1.amazonaws.com",
        object_store_bucket="documind-prod",
        object_store_access_key="ak",
        object_store_secret_key="sk",
        object_store_addressing_style="virtual",
    )

    with patch.object(S3ObjectStore, "check_health", new=AsyncMock(return_value=None)):
        up = await _check_object_storage(settings)
    assert up["status"] == "up"
    assert isinstance(up["latency_ms"], float)

    err = ClientError(
        {
            "Error": {"Code": "NoSuchBucket", "Message": "Missing"},
            "ResponseMetadata": {"HTTPStatusCode": 404},
        },
        "HeadBucket",
    )
    with patch.object(S3ObjectStore, "check_health", new=AsyncMock(side_effect=err)):
        down = await _check_object_storage(settings)
    assert down == {"status": "down", "error": "connection_failed"}


async def test_db_pool_settings_validation_and_wiring() -> None:
    with pytest.raises(PydanticValidationError, match="DB_POOL_SIZE"):
        _make_settings(db_pool_size=0)
    with pytest.raises(PydanticValidationError, match="DB_MAX_OVERFLOW"):
        _make_settings(db_max_overflow=-1)

    fake_engine = MagicMock()
    fake_engine.dispose = AsyncMock()
    with patch(
        "documind.storage.database.create_async_engine", return_value=fake_engine
    ) as mock_cae:
        await database.init_db(
            "postgresql+asyncpg://user:pass@localhost:5433/db",
            pool_size=12,
            max_overflow=24,
        )
        try:
            mock_cae.assert_called_once_with(
                "postgresql+asyncpg://user:pass@localhost:5433/db",
                pool_size=12,
                max_overflow=24,
                pool_pre_ping=True,
                echo=False,
            )
        finally:
            await database.close_db()


async def test_conversation_list_pagination_and_backward_compatibility() -> None:
    # Backward compatibility: ConversationListResponse(items=[]) still works
    compat = ConversationListResponse(items=[])
    assert compat.items == []
    assert compat.total is None

    ws_id = uuid4()
    user_id = uuid4()
    now = datetime.now(UTC)
    summary = ConversationSummaryDTO(
        id=uuid4(),
        workspace_id=ws_id,
        user_id=user_id,
        title="Paged thread",
        message_count=2,
        snapshot_max_seq=2,
        created_at=now,
        updated_at=now,
    )

    fake_chat_service = MagicMock()
    fake_chat_service.list_conversations_page = AsyncMock(return_value=([summary], 7))

    app = create_app()
    settings = get_settings()
    token = create_access_token(user_id, settings)

    async def _fake_session() -> Any:
        yield object()

    app.dependency_overrides[get_session] = _fake_session
    app.dependency_overrides[get_chat_service] = lambda: fake_chat_service

    auth_user = UserAuthDTO(
        id=user_id,
        email="user@example.com",
        password_hash="hash",
        status="active",
        created_at=now,
    )
    ws_dto = WorkspaceDTO(
        id=ws_id,
        owner_id=user_id,
        name="WS",
        index_version=1,
        created_at=now,
        role="owner",
    )

    with (
        patch.object(UserRepository, "get_by_id", new=AsyncMock(return_value=auth_user)),
        patch.object(WorkspaceRepository, "get_for_member", new=AsyncMock(return_value=ws_dto)),
    ):
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
            cookies={settings.cookie_name: token},
        ) as ac:
            resp = await ac.get(f"/api/v1/workspaces/{ws_id}/conversations?limit=10&offset=20")
            assert resp.status_code == 200
            body = resp.json()
            assert len(body["items"]) == 1
            assert body["total"] == 7
            assert body["limit"] == 10
            assert body["offset"] == 20
            fake_chat_service.list_conversations_page.assert_awaited_once_with(
                workspace_id=ws_id,
                user_id=user_id,
                limit=10,
                offset=20,
            )

            bad = await ac.get(f"/api/v1/workspaces/{ws_id}/conversations?limit=500")
            assert bad.status_code == 422


async def test_conversation_repository_list_page_executes_limit_offset() -> None:
    ws_id = uuid4()
    user_id = uuid4()
    now = datetime.now(UTC)
    conv_row = SimpleNamespace(
        id=uuid4(),
        workspace_id=ws_id,
        user_id=user_id,
        title="Thread",
        created_at=now,
        updated_at=now,
    )

    executed_sql: list[str] = []
    responses = [
        SimpleNamespace(scalar_one_or_none=lambda: user_id),  # membership check
        SimpleNamespace(scalar_one=lambda: 3),  # count(*)
        SimpleNamespace(all=lambda: [(conv_row, 4, 4)]),  # paged query
    ]

    class _Session:
        async def execute(self, stmt: Any) -> Any:
            executed_sql.append(str(stmt.compile(dialect=_PG_DIALECT)))
            return responses.pop(0)

    @asynccontextmanager
    async def _factory() -> Any:
        yield _Session()

    repo = ConversationRepository(_factory)  # type: ignore[arg-type]
    items, total = await repo.list_conversations_page(
        workspace_id=ws_id,
        user_id=user_id,
        limit=15,
        offset=30,
    )
    assert total == 3
    assert len(items) == 1
    assert "LIMIT" in executed_sql[2].upper()
    assert "OFFSET" in executed_sql[2].upper()


async def test_bm25_cleans_up_locks_on_eviction_and_missing_workspaces() -> None:
    class _Repo:
        def __init__(self) -> None:
            self.versions: dict[UUID, int] = {}
            self.snapshots: dict[UUID, tuple[int, list[tuple[UUID, str]]]] = {}

        async def get_index_version(self, workspace_id: UUID) -> int | None:
            return self.versions.get(workspace_id)

        async def load_snapshot(
            self, workspace_id: UUID
        ) -> tuple[int, list[tuple[UUID, str]]] | None:
            ver = self.versions.get(workspace_id)
            if ver is None:
                return None
            return self.snapshots[workspace_id]

    repo = _Repo()
    ws_ids = [uuid4() for _ in range(5)]
    chunk_id = uuid4()
    for ws in ws_ids[:4]:
        repo.versions[ws] = 1
        repo.snapshots[ws] = (1, [(chunk_id, "alpha beta policy")])

    index = BM25LexicalIndex(repository=repo, max_workspaces=2)

    # Searching a missing workspace must not leak a lock
    assert await index.search(str(ws_ids[4]), "alpha", top_k=3) == []
    assert index.lock_count == 0

    # Concurrent searches across 4 workspaces with max_workspaces=2 must bound both cache and locks
    await asyncio.gather(*(index.search(str(ws), "alpha", top_k=3) for ws in ws_ids[:4]))
    assert index.cached_workspace_count == 2
    assert index.lock_count == 2

    # Invalidating a cached workspace drops both cache entry and lock
    cached_ws = next(iter(index._cache.keys()))
    await index.invalidate(cached_ws)
    assert index.cached_workspace_count == 1
    assert index.lock_count == 1


async def test_cleanup_expired_rate_limits_and_worker_periodic_cleanup() -> None:
    executed: list[tuple[str, dict[str, Any]]] = []

    class _Begin:
        async def __aenter__(self) -> None:
            return None

        async def __aexit__(self, *_args: object) -> None:
            return None

    class _Session:
        def begin(self) -> _Begin:
            return _Begin()

        async def execute(self, stmt: Any, params: dict[str, Any]) -> Any:
            executed.append((str(stmt), params))
            return SimpleNamespace(rowcount=12)

    @asynccontextmanager
    async def _factory() -> Any:
        yield _Session()

    quota_repo = UsageQuotaRepository(_factory)  # type: ignore[arg-type]
    assert await quota_repo.cleanup_expired_rate_limits(retention_hours=0) == 0
    deleted = await quota_repo.cleanup_expired_rate_limits(retention_hours=24, batch_size=250)
    assert deleted == 12
    assert "DELETE FROM chat_rate_limits" in executed[0][0]
    assert "FOR UPDATE SKIP LOCKED" in executed[0][0]
    assert executed[0][1] == {"retention_hours": 24, "batch_size": 250}

    with (
        patch(
            "workers.ingest.HttpIdempotencyRepository.cleanup_expired_terminal_rows",
            new=AsyncMock(return_value=5),
        ) as mock_idem,
        patch(
            "workers.ingest.UsageQuotaRepository.cleanup_expired_rate_limits",
            new=AsyncMock(return_value=12),
        ) as mock_rate,
    ):
        res = await run_periodic_cleanup(_factory, rate_limit_retention_hours=48)  # type: ignore[arg-type]
    assert res == (5, 12)
    mock_idem.assert_awaited_once_with(batch_size=100)
    mock_rate.assert_awaited_once_with(retention_hours=48, batch_size=500)
