"""DocuMind background worker entrypoint.

Polls PostgreSQL (FOR UPDATE SKIP LOCKED) for queued ingestion jobs,
runs extraction -> chunking -> PostgreSQL chunk persistence with lease renewal,
and reaps expired worker leases safely.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import socket
import time
from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from documind.core.logging import get_logger, setup_logging
from documind.core.settings import get_settings
from documind.ingestion.embedder import build_embedder
from documind.ingestion.pipeline import process_ingestion_job
from documind.observability import build_ingestion_tracer
from documind.retrieval.vector_store import build_vector_store
from documind.storage.database import close_db, get_session_factory, init_db
from documind.storage.idempotency_repository import HttpIdempotencyRepository
from documind.storage.object_store import S3ObjectStore
from documind.storage.quota_repository import UsageQuotaRepository
from documind.storage.repositories import JobRepository

logger = get_logger(__name__)


def _build_worker_id() -> str:
    return f"{socket.gethostname()}-{os.getpid()}-{uuid4().hex[:8]}"


async def run_periodic_cleanup(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    rate_limit_retention_hours: int = 24,
) -> tuple[int, int]:
    """Delete bounded batches of expired idempotency keys and old chat rate-limit windows."""
    deleted_idempotency = await HttpIdempotencyRepository(
        session_factory
    ).cleanup_expired_terminal_rows(batch_size=100)
    deleted_rate_limits = await UsageQuotaRepository(session_factory).cleanup_expired_rate_limits(
        retention_hours=rate_limit_retention_hours,
        batch_size=500,
    )
    if deleted_idempotency or deleted_rate_limits:
        logger.info(
            "worker_cleanup_completed",
            deleted_idempotency_keys=deleted_idempotency,
            deleted_rate_limit_windows=deleted_rate_limits,
        )
    return deleted_idempotency, deleted_rate_limits


async def run_worker(*, stop_event: asyncio.Event | None = None) -> None:
    """Run the ingestion worker polling and lease-reaper loop until interrupted."""
    settings = get_settings()
    setup_logging(log_level=settings.log_level, json_output=settings.log_json)
    worker_id = _build_worker_id()
    logger.info("worker_starting", app=settings.app_name, worker_id=worker_id)

    await init_db(
        settings.database_url,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
    )
    object_store = S3ObjectStore(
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
        await object_store.ensure_bucket()
    except Exception as exc:
        logger.warning("worker_bucket_ensure_deferred", error=type(exc).__name__)

    embedder = build_embedder(settings)
    vector_store = build_vector_store(settings)
    tracer = build_ingestion_tracer(settings)

    active_stop = stop_event if stop_event is not None else asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, active_stop.set)

    session_factory = get_session_factory()
    last_reap = 0.0
    last_cleanup = 0.0
    logger.info("worker_ready", worker_id=worker_id, mode="ingestion_active")

    try:
        while not active_stop.is_set():
            now = time.monotonic()
            if (now - last_reap) >= settings.worker_reaper_interval_seconds:
                try:
                    async with session_factory() as session:
                        requeued, dead = await JobRepository(session).reap_expired_leases()
                        if requeued or dead:
                            logger.info(
                                "worker_reaped_leases",
                                requeued=requeued,
                                dead=dead,
                            )
                except Exception as exc:
                    logger.warning("worker_reap_error", error=type(exc).__name__)
                last_reap = now

            if (now - last_cleanup) >= settings.worker_cleanup_interval_seconds:
                try:
                    await run_periodic_cleanup(
                        session_factory,
                        rate_limit_retention_hours=settings.worker_rate_limit_retention_hours,
                    )
                except Exception as exc:
                    logger.warning("worker_cleanup_error", error=type(exc).__name__)
                last_cleanup = now

            job = None
            try:
                async with session_factory() as session:
                    job = await JobRepository(session).claim_next_job(
                        worker_id=worker_id,
                        lease_seconds=settings.worker_lease_seconds,
                    )
            except Exception as exc:
                logger.warning("worker_claim_error", error=type(exc).__name__)

            if job is not None:
                await process_ingestion_job(
                    job,
                    worker_id=worker_id,
                    session_factory=session_factory,
                    object_store=object_store,
                    settings=settings,
                    embedder=embedder,
                    vector_store=vector_store,
                    tracer=tracer,
                )
                continue

            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(
                    active_stop.wait(),
                    timeout=settings.worker_poll_interval_seconds,
                )
    finally:
        with contextlib.suppress(Exception):
            await tracer.aclose()
        close_embedder = getattr(embedder, "aclose", None)
        if callable(close_embedder):
            await close_embedder()
        await vector_store.aclose()
        await close_db()
        logger.info("worker_stopped", worker_id=worker_id)


def main() -> None:
    """CLI entrypoint for `python -m workers.ingest`."""
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(run_worker())


if __name__ == "__main__":
    main()
