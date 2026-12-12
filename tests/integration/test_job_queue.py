"""Integration tests for PostgreSQL SKIP LOCKED queue, leases, ownership, and reaper."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from documind.core.errors import LeaseLostError
from documind.domain.models import ChunkDraft
from documind.storage.database import get_session_factory
from documind.storage.models import DocumentModel, IngestionJobModel, UserModel, WorkspaceModel
from documind.storage.repositories import JobRepository

pytestmark = pytest.mark.integration


async def _seed_doc_and_jobs(
    session: AsyncSession, count: int = 1
) -> tuple[DocumentModel, list[IngestionJobModel]]:
    user = UserModel(email=f"w_{uuid4().hex[:6]}@example.com", password_hash="h", status="active")
    session.add(user)
    await session.flush()
    ws = WorkspaceModel(owner_id=user.id, name="QueueWS")
    session.add(ws)
    await session.flush()

    docs: list[DocumentModel] = []
    jobs: list[IngestionJobModel] = []
    for i in range(count):
        doc = DocumentModel(
            workspace_id=ws.id,
            uploader_id=user.id,
            kind="pdf",
            filename=f"doc_{i}.pdf",
            sha256=uuid4().hex,
            storage_key=f"ws/{ws.id}/{i}",
            status="queued",
        )
        session.add(doc)
        await session.flush()
        job = IngestionJobModel(document_id=doc.id, kind="ingest", state="queued")
        session.add(job)
        docs.append(doc)
        jobs.append(job)

    await session.commit()
    return docs[0], jobs


async def test_concurrent_workers_claim_distinct_jobs_with_skip_locked(
    db_session: AsyncSession,
) -> None:
    """Two concurrent claim_next_job() calls claim distinct rows (FOR UPDATE SKIP LOCKED)."""
    _, jobs = await _seed_doc_and_jobs(db_session, count=2)
    factory = get_session_factory()

    async def _claim(worker_id: str) -> str | None:
        async with factory() as s:
            claimed = await JobRepository(s).claim_next_job(worker_id, lease_seconds=120)
            return str(claimed.id) if claimed else None

    c1, c2 = await asyncio.gather(_claim("worker-1"), _claim("worker-2"))
    assert c1 is not None and c2 is not None
    assert c1 != c2
    assert {c1, c2} == {str(j.id) for j in jobs}

    # Third claim sees no ready jobs
    c3 = await _claim("worker-3")
    assert c3 is None


async def test_lease_renewal_stale_worker_guard_and_expired_reaper(
    db_session: AsyncSession,
) -> None:
    """Verify unexpired renewal, stale-worker rollback, and expired-lease recovery."""
    doc, jobs = await _seed_doc_and_jobs(db_session, count=1)
    job_id = jobs[0].id
    doc_id = doc.id
    ws_id = doc.workspace_id
    factory = get_session_factory()

    async with factory() as s1:
        claimed = await JobRepository(s1).claim_next_job("worker-old", lease_seconds=180)
        assert claimed is not None
        assert claimed.locked_by == "worker-old"
        assert claimed.attempts == 1

        # Matching worker with unexpired lease can renew
        assert await JobRepository(s1).renew_lease(job_id, "worker-old", 180) is True
        # Mismatched worker cannot renew
        assert await JobRepository(s1).renew_lease(job_id, "worker-other", 180) is False

        # Healthy unexpired job is NOT reclaimed by reaper
        requeued, dead = await JobRepository(s1).reap_expired_leases()
        assert (requeued, dead) == (0, 0)

    # Simulate lease expiration and reaper recovery
    async with factory() as s2:
        await s2.execute(
            text("UPDATE ingestion_jobs SET lease_expires_at = :past WHERE id = :id"),
            {"past": datetime.now(UTC) - timedelta(minutes=5), "id": job_id},
        )
        await s2.commit()

        # Expired lease cannot be renewed by old worker
        assert await JobRepository(s2).renew_lease(job_id, "worker-old", 180) is False

        requeued, dead = await JobRepository(s2).reap_expired_leases()
        assert (requeued, dead) == (1, 0)

        # New worker claims the recovered job
        claimed_new = await JobRepository(s2).claim_next_job("worker-new", lease_seconds=180)
        assert claimed_new is not None
        assert claimed_new.attempts == 2

    # Stale worker-old tries to persist chunks -> blocked by SELECT FOR UPDATE ownership guard
    stale_chunk = ChunkDraft(
        id=uuid4(),
        document_id=doc_id,
        workspace_id=ws_id,
        chunk_index=0,
        content="stale content",
        page=1,
        heading=None,
        token_count=2,
        content_hash="h",
        chunker_version="rc-512-64-v1",
    )
    async with factory() as s_stale:
        with pytest.raises(LeaseLostError):
            await JobRepository(s_stale).save_chunks_and_mark_indexed(
                job_id, "worker-old", doc_id, [stale_chunk]
            )

    # Newer worker-new succeeds cleanly
    fresh_chunk = ChunkDraft(
        id=uuid4(),
        document_id=doc_id,
        workspace_id=ws_id,
        chunk_index=0,
        content="fresh content",
        page=1,
        heading=None,
        token_count=2,
        content_hash="h2",
        chunker_version="rc-512-64-v1",
    )
    async with factory() as s_new:
        await JobRepository(s_new).save_chunks_and_mark_indexed(
            job_id, "worker-new", doc_id, [fresh_chunk]
        )

    async with factory() as s_check:
        row = (
            await s_check.execute(
                text("SELECT content FROM chunks WHERE document_id = :doc_id"),
                {"doc_id": doc_id},
            )
        ).scalar_one()
        assert row == "fresh content"


async def test_transient_retry_backoff_and_dead_letter(db_session: AsyncSession) -> None:
    """Transient errors schedule parameterized backoff and transition to dead when exhausted."""
    doc, jobs = await _seed_doc_and_jobs(db_session, count=1)
    job_id = jobs[0].id
    doc_id = doc.id
    factory = get_session_factory()

    # Set max_attempts = 2 for concise test
    async with factory() as s:
        await s.execute(
            text("UPDATE ingestion_jobs SET max_attempts = 2 WHERE id = :id"),
            {"id": job_id},
        )
        await s.commit()

        claimed1 = await JobRepository(s).claim_next_job("w1", 120)
        assert claimed1 is not None and claimed1.attempts == 1

        state1 = await JobRepository(s).schedule_retry_or_dead(
            job_id,
            "w1",
            doc_id,
            stage="extract",
            error_code="STORAGE_FETCH_FAILED",
            error_detail="timeout",
            delay_seconds=60.0,
        )
        assert state1 == "queued"

        # Immediately claiming fails because run_after is in the future
        assert await JobRepository(s).claim_next_job("w1", 120) is None

        # Fast-forward run_after to simulate retry window elapsed
        await s.execute(
            text(
                "UPDATE ingestion_jobs SET run_after = now() - interval '1 second' WHERE id = :id"
            ),
            {"id": job_id},
        )
        await s.commit()

        claimed2 = await JobRepository(s).claim_next_job("w1", 120)
        assert claimed2 is not None and claimed2.attempts == 2

        state2 = await JobRepository(s).schedule_retry_or_dead(
            job_id,
            "w1",
            doc_id,
            stage="extract",
            error_code="STORAGE_FETCH_FAILED",
            error_detail="timeout again",
            delay_seconds=120.0,
        )
        assert state2 == "dead"

        doc_status = (
            await s.execute(
                text("SELECT status, error_code FROM documents WHERE id = :id"),
                {"id": doc_id},
            )
        ).one()
        assert doc_status[0] == "failed"
        assert doc_status[1] == "STORAGE_FETCH_FAILED"


async def test_pipeline_emits_dead_letter_error_log_when_retries_exhausted(
    db_session: AsyncSession,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """process_ingestion_job emits explicit ingestion_job_dead error log on final attempt."""
    import logging

    from documind.core.logging import setup_logging
    from documind.core.settings import get_settings
    from documind.domain.fakes import FakeObjectStore, FakeVectorStore
    from documind.ingestion.pipeline import process_ingestion_job

    setup_logging(log_level="INFO", json_output=False)
    root_logger = logging.getLogger()
    if caplog.handler not in root_logger.handlers:
        root_logger.addHandler(caplog.handler)

    doc, jobs = await _seed_doc_and_jobs(db_session, count=1)
    factory = get_session_factory()
    async with factory() as s:
        await s.execute(
            text("UPDATE ingestion_jobs SET max_attempts = 1 WHERE id = :id"),
            {"id": jobs[0].id},
        )
        await s.commit()
        claimed = await JobRepository(s).claim_next_job("dead-log-worker", 120)
    assert claimed is not None

    with caplog.at_level(logging.INFO):
        await process_ingestion_job(
            claimed,
            worker_id="dead-log-worker",
            session_factory=factory,
            object_store=FakeObjectStore(),
            settings=get_settings(),
            vector_store=FakeVectorStore(),
        )

    combined = f"{caplog.text}\n{capsys.readouterr().out}"
    assert "ingestion_job_dead" in combined
    assert str(doc.id) in combined
    assert "STORAGE_FETCH_FAILED" in combined
