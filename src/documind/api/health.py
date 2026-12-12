"""Health check endpoints.

/health/live  — returns 200 if the process is up.
/health/ready — checks PostgreSQL, ChromaDB, and object storage with 1–2s timeouts.
               Reports dependency status without exposing secrets (PRD §13.3, FR-18).
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx
import structlog
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from sqlalchemy import text

from documind.core.settings import Settings, get_settings
from documind.retrieval.reranker import FastEmbedReranker
from documind.storage.database import get_engine
from documind.storage.object_store import S3ObjectStore

logger = structlog.get_logger(__name__)

router = APIRouter(tags=["health"])

_HEALTH_TIMEOUT = 2.0  # seconds per dependency check


@router.get("/health/live")
async def health_live() -> dict[str, str]:
    """Liveness probe — returns 200 if the process is running."""
    return {"status": "alive"}


@router.get("/health/ready")
async def health_ready(request: Request) -> JSONResponse:
    """Readiness probe — checks core dependencies and reports reranker lifecycle state.

    Returns 200 if core dependencies are reachable (plus reranker ready when required),
    503 otherwise.
    """
    settings = get_settings()
    checks: dict[str, dict[str, Any]] = {}

    checks["postgresql"] = await _check_postgresql()
    checks["chromadb"] = await _check_chromadb(settings.chroma_base_url, settings.chroma_token)
    checks["object_storage"] = await _check_object_storage(settings)
    checks["reranker"] = _check_reranker(request, settings)

    core_up = all(
        checks[name]["status"] == "up" for name in ("postgresql", "chromadb", "object_storage")
    )
    reranker_ok = (
        checks["reranker"]["status"] == "ready" if settings.reranker_required_for_ready else True
    )
    overall = "healthy" if (core_up and reranker_ok) else "unhealthy"
    status_code = 200 if overall == "healthy" else 503

    return JSONResponse(
        status_code=status_code,
        content={"status": overall, "checks": checks},
    )


def _check_reranker(request: Request, settings: Settings) -> dict[str, Any]:
    """Inspect non-blocking reranker lifecycle state without initiating downloads."""
    reranker = getattr(request.app.state, "reranker", None)
    if isinstance(reranker, FastEmbedReranker):
        return reranker.status_snapshot()
    if reranker is not None:
        return {
            "status": "ready",
            "provider": settings.reranker_provider,
            "model": settings.reranker_model,
        }
    if settings.reranker_provider == "fake":
        return {"status": "ready", "provider": "fake", "model": "fake"}
    return {
        "status": "loading",
        "provider": settings.reranker_provider,
        "model": settings.reranker_model,
    }


async def _check_postgresql() -> dict[str, Any]:
    """Check PostgreSQL connectivity with SELECT 1."""
    start = time.monotonic()
    try:
        engine = get_engine()
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        latency_ms = round((time.monotonic() - start) * 1000, 1)
        return {"status": "up", "latency_ms": latency_ms}
    except Exception as exc:
        logger.warning(
            "health_check_failed",
            dependency="postgresql",
            error_type=type(exc).__name__,
            latency_ms=round((time.monotonic() - start) * 1000, 1),
        )
        return {"status": "down", "error": "connection_failed"}


async def _check_chromadb(base_url: str, token: str | None = None) -> dict[str, Any]:
    """Check ChromaDB heartbeat endpoint."""
    start = time.monotonic()
    headers = {"X-Chroma-Token": token.strip()} if token and token.strip() else {}
    try:
        async with httpx.AsyncClient(timeout=_HEALTH_TIMEOUT) as client:
            resp = await client.get(f"{base_url}/api/v1/heartbeat", headers=headers)
            resp.raise_for_status()
        latency_ms = round((time.monotonic() - start) * 1000, 1)
        return {"status": "up", "latency_ms": latency_ms}
    except Exception as exc:
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        logger.warning(
            "health_check_failed",
            dependency="chromadb",
            error_type=type(exc).__name__,
            status_code=status_code,
            latency_ms=round((time.monotonic() - start) * 1000, 1),
        )
        return {"status": "down", "error": "connection_failed"}


async def _check_object_storage(settings: Settings) -> dict[str, Any]:
    """Check S3-compatible object storage (MinIO/AWS S3/R2) via head_bucket."""
    start = time.monotonic()
    store = S3ObjectStore(
        endpoint_url=settings.object_store_endpoint,
        public_endpoint_url=settings.effective_object_store_public_endpoint,
        bucket=settings.object_store_bucket,
        access_key=settings.object_store_access_key,
        secret_key=settings.object_store_secret_key,
        region=settings.object_store_region,
        addressing_style=settings.object_store_addressing_style,
        use_iam_role=settings.object_store_use_iam_role,
    )
    try:
        await asyncio.wait_for(store.check_health(), timeout=_HEALTH_TIMEOUT)
        latency_ms = round((time.monotonic() - start) * 1000, 1)
        return {"status": "up", "latency_ms": latency_ms}
    except Exception as exc:
        status_code = getattr(exc, "response", {}).get("ResponseMetadata", {}).get("HTTPStatusCode")
        logger.warning(
            "health_check_failed",
            dependency="object_storage",
            error_type=type(exc).__name__,
            status_code=status_code,
            latency_ms=round((time.monotonic() - start) * 1000, 1),
        )
        return {"status": "down", "error": "connection_failed"}
