"""Unit tests for health endpoints (PRD §13.3, FR-18)."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from documind.api.app import create_app
from documind.retrieval.reranker import FastEmbedReranker


async def test_health_live_returns_200(client: AsyncClient) -> None:
    resp = await client.get("/api/v1/health/live")
    assert resp.status_code == 200
    assert resp.json() == {"status": "alive"}
    assert "X-Request-ID" in resp.headers


async def test_health_ready_all_up(client: AsyncClient) -> None:
    up = {"status": "up", "latency_ms": 1.2}
    with (
        patch("documind.api.health._check_postgresql", new=AsyncMock(return_value=up)),
        patch("documind.api.health._check_chromadb", new=AsyncMock(return_value=up)),
        patch("documind.api.health._check_object_storage", new=AsyncMock(return_value=up)),
    ):
        resp = await client.get("/api/v1/health/ready")

    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert set(data["checks"].keys()) == {"postgresql", "chromadb", "object_storage", "reranker"}


async def test_health_ready_returns_503_when_dependency_down(client: AsyncClient) -> None:
    up = {"status": "up", "latency_ms": 1.0}
    down = {"status": "down", "error": "connection_failed"}
    with (
        patch("documind.api.health._check_postgresql", new=AsyncMock(return_value=up)),
        patch("documind.api.health._check_chromadb", new=AsyncMock(return_value=down)),
        patch("documind.api.health._check_object_storage", new=AsyncMock(return_value=up)),
    ):
        resp = await client.get("/api/v1/health/ready")

    assert resp.status_code == 503
    data = resp.json()
    assert data["status"] == "unhealthy"
    assert data["checks"]["chromadb"]["status"] == "down"


async def test_health_ready_reports_reranker_states_and_strict_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    up = {"status": "up", "latency_ms": 1.0}
    app = create_app()
    reranker = FastEmbedReranker(encoder_factory=lambda: 1 / 0)  # type: ignore[arg-type, return-value]
    app.state.reranker = reranker

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        # /health/live always 200 while loading or failed
        assert (await ac.get("/api/v1/health/live")).status_code == 200

        with (
            patch("documind.api.health._check_postgresql", new=AsyncMock(return_value=up)),
            patch("documind.api.health._check_chromadb", new=AsyncMock(return_value=up)),
            patch("documind.api.health._check_object_storage", new=AsyncMock(return_value=up)),
        ):
            # Non-strict default: loading still returns 200 while reporting loading
            resp_loading = await ac.get("/api/v1/health/ready")
            assert resp_loading.status_code == 200
            assert resp_loading.json()["checks"]["reranker"]["status"] == "loading"

            # Strict mode gates readiness on reranker == ready
            monkeypatch.setenv("RERANKER_REQUIRED_FOR_READY", "true")
            from documind.core.settings import get_settings

            get_settings.cache_clear()
            resp_strict = await ac.get("/api/v1/health/ready")
            assert resp_strict.status_code == 503
            assert resp_strict.json()["status"] == "unhealthy"

    await reranker.aclose()


async def test_health_ready_redacts_raw_exception_strings_in_logs(
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import logging

    from documind.core.logging import setup_logging

    setup_logging(log_level="WARNING", json_output=False)
    root_logger = logging.getLogger()
    if caplog.handler not in root_logger.handlers:
        root_logger.addHandler(caplog.handler)

    secret_dsn = "postgresql://admin:SecretPass888@pg-host:5432/documind"
    app = create_app()

    class _BadEngine:
        def connect(self) -> object:
            raise RuntimeError(f"could not connect to {secret_dsn}")

    with (
        caplog.at_level(logging.WARNING),
        patch("documind.api.health.get_engine", return_value=_BadEngine()),
        patch(
            "documind.api.health._check_chromadb",
            new=AsyncMock(return_value={"status": "up", "latency_ms": 1.0}),
        ),
        patch(
            "documind.api.health._check_object_storage",
            new=AsyncMock(return_value={"status": "up", "latency_ms": 1.0}),
        ),
    ):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
            resp = await ac.get("/api/v1/health/ready")

    assert resp.status_code == 503
    assert resp.json()["checks"]["postgresql"] == {"status": "down", "error": "connection_failed"}
    combined = f"{caplog.text}\n{capsys.readouterr().out}"
    assert "health_check_failed" in combined
    assert "RuntimeError" in combined
    assert secret_dsn not in combined
    assert "SecretPass888" not in combined
