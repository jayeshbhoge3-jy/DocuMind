"""Unit tests for Slice 8.2.2 worker and ingestion pipeline Langfuse observability."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

import pytest
import workers.ingest as ingest_worker
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from documind.core.errors import (
    LeaseLostError,
    PermanentIngestionError,
)
from documind.core.logging import setup_logging
from documind.core.settings import Settings
from documind.domain.fakes import FakeEmbedder, FakeObjectStore, FakeVectorStore
from documind.domain.models import ChunkDraft, DocumentDTO, ExtractedSection, IngestionJobDTO
from documind.ingestion import pipeline as pipeline_module
from documind.ingestion.chunker import make_chunker_version
from documind.observability import (
    NOOP_TRACER,
    LangfuseTracer,
    ObservabilityTracer,
    build_ingestion_tracer,
)
from documind.storage import repositories as repo_module

WS_ID = UUID("11111111-1111-1111-1111-111111111111")
USER_ID = UUID("22222222-2222-2222-2222-222222222222")
DOC_ID = UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
JOB_ID = UUID("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")


def _dummy_session_factory() -> Any:
    @asynccontextmanager
    async def _factory() -> AsyncIterator[object]:
        yield object()

    return _factory


def _make_settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "_env_file": None,
        "database_url": "postgresql+asyncpg://u:p@localhost:5433/db",
        "jwt_secret": "a9B2#xK8!mP4$qL7@zW1^nR5&vT3*cY6",
        "embedding_provider": "fake",
        "llm_provider": "fake",
        "reranker_provider": "fake",
        "langfuse_enabled": True,
        "langfuse_trace_ingestion": True,
        "langfuse_public_key": f"pk-lf-ingest-{uuid4().hex[:8]}",
        "langfuse_secret_key": "sk-lf-ingest-canary-secret",
        "worker_poll_interval_seconds": 0.01,
        "worker_reaper_interval_seconds": 60.0,
    }
    base.update(overrides)
    return Settings(**base)


def _make_inmem_tracer(
    exporter: InMemorySpanExporter,
    *,
    settings: Settings | None = None,
) -> LangfuseTracer:
    cfg = settings or _make_settings()
    return LangfuseTracer.from_settings(
        cfg,
        span_exporter=exporter,
        tracer_provider=TracerProvider(),
    )


def _span_meta(span: ReadableSpan) -> dict[str, Any]:
    out: dict[str, Any] = {}
    prefix = "langfuse.observation.metadata."
    for key, val in (span.attributes or {}).items():
        if key.startswith(prefix):
            short_key = key[len(prefix) :]
            if isinstance(val, str):
                try:
                    out[short_key] = json.loads(val)
                except json.JSONDecodeError:
                    out[short_key] = val
            else:
                out[short_key] = val
    return out


def _assert_no_canaries(spans: list[ReadableSpan], canaries: list[str]) -> None:
    for span in spans:
        blob = json.dumps(
            {
                "name": span.name,
                "status": span.status.description,
                "attributes": dict(span.attributes or {}),
                "events": [
                    {"name": e.name, "attrs": dict(e.attributes or {})} for e in span.events
                ],
            },
            default=str,
        )
        for canary in canaries:
            assert canary not in blob, f"Canary {canary!r} leaked in span {span.name}: {blob}"


def _make_doc(
    *,
    filename: str = "CANARY_SECRET_SPEC.pdf",
    storage_key: str = "workspaces/canary/CANARY_STORAGE_PATH/file.pdf",
    kind: str = "pdf",
    status: str = "queued",
) -> DocumentDTO:
    return DocumentDTO(
        id=DOC_ID,
        workspace_id=WS_ID,
        uploader_id=USER_ID,
        kind=kind,
        filename=filename,
        source_url=None,
        size_bytes=128,
        sha256="deadbeef" * 8,
        storage_key=storage_key,
        status=status,
        error_code=None,
        deleted_at=None,
        created_at=datetime.now(UTC),
    )


def _make_job(
    *,
    kind: str = "ingest",
    attempts: int = 1,
    max_attempts: int = 3,
    job_id: UUID = JOB_ID,
) -> IngestionJobDTO:
    now = datetime.now(UTC)
    return IngestionJobDTO(
        id=job_id,
        document_id=DOC_ID,
        kind=kind,
        state="running",
        stage="queued",
        attempts=attempts,
        max_attempts=max_attempts,
        run_after=now,
        locked_at=now,
        locked_by="worker-unit-1",
        lease_expires_at=now,
        error_code=None,
        error_detail=None,
        created_at=now,
        finished_at=None,
    )


class _FakeJobRepo:
    def __init__(
        self,
        *,
        doc: DocumentDTO | None,
        existing_chunks: list[ChunkDraft] | None = None,
        variants: list[tuple[str, int]] | None = None,
        retry_outcome: str = "queued",
        activate_result: tuple[bool, str | None, int | None] = (True, "old-emb", 8),
        raise_on_persist: Exception | None = None,
        raise_on_finalize: Exception | None = None,
    ) -> None:
        self.doc = doc
        self.existing_chunks = list(existing_chunks or [])
        self.variants = list(variants or [])
        self.retry_outcome = retry_outcome
        self.activate_result = activate_result
        self.raise_on_persist = raise_on_persist
        self.raise_on_finalize = raise_on_finalize
        self.stages: list[str] = []
        self.persisted_chunks: list[ChunkDraft] = []
        self.finalized_indexed = False
        self.finalized_reindex = False
        self.deleted_completed = False
        self.failed_permanent: list[tuple[str, str | None]] = []
        self.retry_or_dead_calls: list[tuple[str, str | None]] = []
        self.aborted_deleted = False

    async def renew_lease(self, job_id: UUID, worker_id: str, lease_seconds: int) -> bool:
        _ = (job_id, worker_id, lease_seconds)
        return True

    async def get_document_for_job(self, document_id: UUID) -> DocumentDTO | None:
        _ = document_id
        return self.doc

    async def update_stage(
        self, job_id: UUID, worker_id: str, document_id: UUID, stage: str
    ) -> None:
        _ = (job_id, worker_id, document_id)
        self.stages.append(stage)

    async def persist_chunks_processing(
        self,
        job_id: UUID,
        worker_id: str,
        document_id: UUID,
        chunks: list[ChunkDraft],
        *,
        next_stage: str,
    ) -> None:
        _ = (job_id, worker_id, document_id, next_stage)
        if self.raise_on_persist is not None:
            raise self.raise_on_persist
        self.persisted_chunks = list(chunks)

    async def assert_job_and_doc_active(
        self,
        job_id: UUID,
        worker_id: str,
        document_id: UUID,
        *,
        stage: str | None = None,
    ) -> None:
        _ = (job_id, worker_id, document_id, stage)

    async def finalize_document_indexed(
        self,
        job_id: UUID,
        worker_id: str,
        document_id: UUID,
        *,
        embedding_model: str,
        embedding_version: str,
        embedding_dim: int,
    ) -> int:
        _ = (job_id, worker_id, document_id, embedding_model, embedding_version, embedding_dim)
        if self.raise_on_finalize is not None:
            raise self.raise_on_finalize
        self.finalized_indexed = True
        return 4

    async def get_chunks_for_document(self, document_id: UUID) -> list[ChunkDraft]:
        _ = document_id
        return list(self.existing_chunks)

    async def finalize_reindex_document(
        self,
        job_id: UUID,
        worker_id: str,
        document_id: UUID,
        *,
        embedding_model: str,
        embedding_dim: int,
        rechunked_chunks: list[ChunkDraft] | None,
    ) -> None:
        _ = (job_id, worker_id, document_id, embedding_model, embedding_dim, rechunked_chunks)
        if self.raise_on_finalize is not None:
            raise self.raise_on_finalize
        self.finalized_reindex = True

    async def try_activate_workspace_embedding(
        self,
        workspace_id: UUID,
        *,
        target_model: str,
        target_version: str,
        target_dim: int,
        verified_chroma_count: int,
    ) -> tuple[bool, str | None, int | None]:
        _ = (workspace_id, target_model, target_version, target_dim, verified_chroma_count)
        return self.activate_result

    async def get_document_chunk_variants(self, document_id: UUID) -> list[tuple[str, int]]:
        _ = document_id
        return list(self.variants)

    async def complete_document_deleted(
        self, job_id: UUID, worker_id: str, document_id: UUID
    ) -> None:
        _ = (job_id, worker_id, document_id)
        self.deleted_completed = True

    async def mark_aborted_deleted(self, job_id: UUID, worker_id: str, *, stage: str) -> None:
        _ = (job_id, worker_id, stage)
        self.aborted_deleted = True

    async def mark_failed_permanent(
        self,
        job_id: UUID,
        worker_id: str,
        document_id: UUID,
        *,
        stage: str,
        error_code: str,
        error_detail: str | None,
    ) -> None:
        _ = (job_id, worker_id, document_id, stage)
        self.failed_permanent.append((error_code, error_detail))

    async def schedule_retry_or_dead(
        self,
        job_id: UUID,
        worker_id: str,
        document_id: UUID,
        *,
        stage: str,
        error_code: str,
        error_detail: str | None,
        delay_seconds: float,
    ) -> str:
        _ = (job_id, worker_id, document_id, stage, delay_seconds)
        self.retry_or_dead_calls.append((error_code, error_detail))
        return self.retry_outcome


def _patch_repo(monkeypatch: pytest.MonkeyPatch, fake_repo: _FakeJobRepo) -> None:
    @asynccontextmanager
    async def _noop_advisory_lock(_sf: Any, _doc_id: UUID) -> AsyncIterator[None]:
        yield

    monkeypatch.setattr(pipeline_module, "JobRepository", lambda _session: fake_repo)
    monkeypatch.setattr(pipeline_module, "document_advisory_lock", _noop_advisory_lock)


async def test_disabled_ingestion_tracing_emits_zero_spans_and_skips_sdk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Default LANGFUSE_TRACE_INGESTION=false and langfuse_enabled=false
    default_cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql+asyncpg://u:p@localhost:5433/db",
        jwt_secret="a9B2#xK8!mP4$qL7@zW1^nR5&vT3*cY6",
    )
    assert default_cfg.langfuse_trace_ingestion is False
    assert default_cfg.langfuse_ingestion_is_active is False

    # Default LANGFUSE_TRACE_INGESTION=false even with LANGFUSE_ENABLED=true
    disabled_cfg = _make_settings(langfuse_enabled=True, langfuse_trace_ingestion=False)
    assert disabled_cfg.langfuse_is_active is True
    assert disabled_cfg.langfuse_ingestion_is_active is False

    def _forbid_sdk(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("SDK must not be built when ingestion tracing is disabled")

    monkeypatch.setattr(LangfuseTracer, "from_settings", classmethod(_forbid_sdk))
    assert build_ingestion_tracer(disabled_cfg) is NOOP_TRACER

    # Even if a live tracer object is passed directly, disabled settings emit zero spans
    exporter = InMemorySpanExporter()
    live_cfg = _make_settings(langfuse_enabled=True, langfuse_trace_ingestion=True)
    # Restore real from_settings by constructing on another settings object before monkeypatch
    monkeypatch.undo()
    tracer = _make_inmem_tracer(exporter, settings=live_cfg)

    doc = _make_doc()
    repo = _FakeJobRepo(doc=doc)
    _patch_repo(monkeypatch, repo)
    obj_store = FakeObjectStore()
    await obj_store.put(doc.storage_key, b"pdf-bytes", "application/pdf")
    monkeypatch.setattr(
        pipeline_module,
        "extract_pdf",
        lambda _b, **_kw: [ExtractedSection(text="Indexed content line.", page=1)],
    )

    await pipeline_module.process_ingestion_job(
        _make_job(),
        worker_id="w-1",
        session_factory=_dummy_session_factory(),
        object_store=obj_store,
        settings=disabled_cfg,
        embedder=FakeEmbedder(dim=8),
        vector_store=FakeVectorStore(),
        tracer=tracer,
    )
    await tracer.aclose()

    assert repo.finalized_indexed is True
    assert len(exporter.get_finished_spans()) == 0


async def test_ingest_job_emits_correlated_stage_spans_and_blocks_privacy_canaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exporter = InMemorySpanExporter()
    cfg = _make_settings()
    tracer = _make_inmem_tracer(exporter, settings=cfg)

    canary_filename = "CANARY_SECRET_FILE_822.pdf"
    canary_storage_key = "workspaces/ws-a/docs/CANARY_PATH_822.pdf"
    canary_content = "CANARY_RAW_CONTENT_822 Confidential SLA terms apply worldwide."
    doc = _make_doc(filename=canary_filename, storage_key=canary_storage_key)
    repo = _FakeJobRepo(doc=doc)
    _patch_repo(monkeypatch, repo)
    obj_store = FakeObjectStore()
    await obj_store.put(canary_storage_key, b"raw-pdf", "application/pdf")
    monkeypatch.setattr(
        pipeline_module,
        "extract_pdf",
        lambda _b, **_kw: [ExtractedSection(text=canary_content, page=1)],
    )

    await pipeline_module.process_ingestion_job(
        _make_job(attempts=1, max_attempts=3),
        worker_id="w-ingest-1",
        session_factory=_dummy_session_factory(),
        object_store=obj_store,
        settings=cfg,
        embedder=FakeEmbedder(dim=8),
        vector_store=FakeVectorStore(),
        tracer=tracer,
    )
    await tracer.aclose()

    assert repo.finalized_indexed is True
    spans = list(exporter.get_finished_spans())
    by_name = {s.name: s for s in spans}
    expected = {
        "ingestion.ingest",
        "ingestion.extract",
        "ingestion.chunk",
        "ingestion.embed",
        "ingestion.index",
    }
    assert expected.issubset(by_name.keys())

    # Single correlated W3C trace ID and exact root/child span hierarchy
    root = by_name["ingestion.ingest"]
    trace_ids = {format(s.context.trace_id, "032x") for s in spans}
    assert len(trace_ids) == 1
    for child_name in (
        "ingestion.extract",
        "ingestion.chunk",
        "ingestion.embed",
        "ingestion.index",
    ):
        parent = by_name[child_name].parent
        assert parent is not None and parent.span_id == root.context.span_id

    root_meta = _span_meta(root)
    assert root_meta["status"] == "completed"
    assert root_meta["job_kind"] == "ingest"
    assert root_meta["job_id"] == str(JOB_ID)
    assert root_meta["document_id"] == str(DOC_ID)
    assert root_meta["workspace_id"] == str(WS_ID)
    assert root_meta["chunk_count"] >= 1
    assert root_meta["embedding_provider"] == "fake"
    assert root_meta["embedding_model"] == "fake-embedder-v1"
    assert root_meta["embedding_dim"] == 8
    assert root_meta["index_version"] == 4
    assert root_meta["attempts"] == 1
    for timing_key in ("extract_ms", "chunk_ms", "embed_ms", "index_ms", "total_ms"):
        assert isinstance(root_meta.get(timing_key), (int, float))

    _assert_no_canaries(
        spans,
        [canary_filename, canary_storage_key, canary_content, "sk-lf-ingest-canary-secret"],
    )


async def test_reindex_and_delete_jobs_emit_expected_spans_and_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Reindex with rechunking required
    exporter_rx = InMemorySpanExporter()
    cfg = _make_settings(chunk_size=256, chunk_overlap=32)
    tracer_rx = _make_inmem_tracer(exporter_rx, settings=cfg)

    doc = _make_doc(filename="CANARY_REINDEX.pdf", storage_key="ws/CANARY_KEY_RX.pdf")
    repo_rx = _FakeJobRepo(
        doc=doc,
        existing_chunks=[],
        activate_result=(True, "old-model", 8),
    )
    _patch_repo(monkeypatch, repo_rx)
    obj_store = FakeObjectStore()
    await obj_store.put(doc.storage_key, b"raw-pdf", "application/pdf")
    monkeypatch.setattr(
        pipeline_module,
        "extract_pdf",
        lambda _b, **_kw: [ExtractedSection(text="CANARY_RX_CONTENT paragraph", page=1)],
    )

    await pipeline_module.process_ingestion_job(
        _make_job(kind="reindex"),
        worker_id="w-rx-1",
        session_factory=_dummy_session_factory(),
        object_store=obj_store,
        settings=cfg,
        embedder=FakeEmbedder(dim=8),
        vector_store=FakeVectorStore(),
        tracer=tracer_rx,
    )
    await tracer_rx.aclose()

    assert repo_rx.finalized_reindex is True
    rx_spans = list(exporter_rx.get_finished_spans())
    rx_names = {s.name for s in rx_spans}
    assert {
        "ingestion.reindex",
        "ingestion.extract",
        "ingestion.chunk",
        "ingestion.embed",
        "ingestion.index",
    }.issubset(rx_names)
    rx_root = next(s for s in rx_spans if s.name == "ingestion.reindex")
    rx_meta = _span_meta(rx_root)
    assert rx_meta["status"] == "completed"
    assert rx_meta["rechunked"] is True
    assert rx_meta["workspace_activated"] is True
    assert rx_meta["deleted_old_vectors"] is True
    _assert_no_canaries(rx_spans, ["CANARY_REINDEX.pdf", "CANARY_KEY_RX.pdf", "CANARY_RX_CONTENT"])

    # 2. Reindex reusing existing matching chunks (no extract/chunk spans)
    exporter_rx2 = InMemorySpanExporter()
    tracer_rx2 = _make_inmem_tracer(exporter_rx2, settings=cfg)
    matching_chunk = ChunkDraft(
        id=uuid4(),
        document_id=DOC_ID,
        workspace_id=WS_ID,
        chunk_index=0,
        content="CANARY_EXISTING_CHUNK",
        page=1,
        heading=None,
        token_count=4,
        content_hash="abc",
        chunker_version=make_chunker_version(cfg.chunk_size, cfg.chunk_overlap),
    )
    repo_rx2 = _FakeJobRepo(
        doc=doc,
        existing_chunks=[matching_chunk],
        activate_result=(False, None, None),
    )
    _patch_repo(monkeypatch, repo_rx2)
    await pipeline_module.process_ingestion_job(
        _make_job(kind="reindex"),
        worker_id="w-rx-2",
        session_factory=_dummy_session_factory(),
        object_store=obj_store,
        settings=cfg,
        embedder=FakeEmbedder(dim=8),
        vector_store=FakeVectorStore(),
        tracer=tracer_rx2,
    )
    await tracer_rx2.aclose()
    rx2_spans = list(exporter_rx2.get_finished_spans())
    rx2_names = {s.name for s in rx2_spans}
    assert {"ingestion.reindex", "ingestion.embed", "ingestion.index"}.issubset(rx2_names)
    assert "ingestion.extract" not in rx2_names
    assert (
        _span_meta(next(s for s in rx2_spans if s.name == "ingestion.reindex"))["rechunked"]
        is False
    )

    # 3. Delete job
    exporter_del = InMemorySpanExporter()
    tracer_del = _make_inmem_tracer(exporter_del, settings=cfg)
    del_doc = _make_doc(
        filename="CANARY_DELETE.pdf",
        storage_key="ws/CANARY_DEL_PATH.pdf",
        status="deleting",
    )
    repo_del = _FakeJobRepo(doc=del_doc, variants=[("fake-sha256", 8)])
    _patch_repo(monkeypatch, repo_del)
    await obj_store.put(del_doc.storage_key, b"raw-del", "application/pdf")

    await pipeline_module.process_ingestion_job(
        _make_job(kind="delete"),
        worker_id="w-del-1",
        session_factory=_dummy_session_factory(),
        object_store=obj_store,
        settings=cfg,
        embedder=FakeEmbedder(dim=8),
        vector_store=FakeVectorStore(),
        tracer=tracer_del,
    )
    await tracer_del.aclose()
    assert repo_del.deleted_completed is True
    del_spans = list(exporter_del.get_finished_spans())
    del_root = next(
        s
        for s in del_spans
        if s.name == "ingestion.delete" and _span_meta(s).get("job_kind") == "delete"
    )
    del_meta = _span_meta(del_root)
    assert del_meta["status"] == "completed"
    assert del_meta["workspace_id"] == str(WS_ID)
    assert del_meta["deleted_old_vectors"] is True
    assert isinstance(del_meta.get("delete_ms"), (int, float))
    _assert_no_canaries(del_spans, ["CANARY_DELETE.pdf", "CANARY_DEL_PATH.pdf"])


async def test_retry_dead_letter_permanent_failure_and_lease_loss_tracing(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    setup_logging(log_level="INFO", json_output=False)
    root_logger = logging.getLogger()
    if caplog.handler not in root_logger.handlers:
        root_logger.addHandler(caplog.handler)

    cfg = _make_settings()
    obj_store = FakeObjectStore()

    # 1. Transient retry (queued)
    exp_retry = InMemorySpanExporter()
    tr_retry = _make_inmem_tracer(exp_retry, settings=cfg)
    doc = _make_doc()
    repo_retry = _FakeJobRepo(doc=doc, retry_outcome="queued")
    _patch_repo(monkeypatch, repo_retry)

    class _FailStorage(FakeObjectStore):
        async def get(self, key: str) -> bytes:
            _ = key
            raise RuntimeError("CANARY_RAW_EXCEPTION_SECRET_BUCKET_URL")

    await pipeline_module.process_ingestion_job(
        _make_job(attempts=1, max_attempts=3),
        worker_id="w-retry",
        session_factory=_dummy_session_factory(),
        object_store=_FailStorage(),
        settings=cfg,
        embedder=FakeEmbedder(dim=8),
        vector_store=FakeVectorStore(),
        tracer=tr_retry,
    )
    await tr_retry.aclose()
    assert len(repo_retry.retry_or_dead_calls) == 1
    retry_spans = list(exp_retry.get_finished_spans())
    retry_root = next(s for s in retry_spans if s.name == "ingestion.ingest")
    assert _span_meta(retry_root)["status"] == "retried"
    assert _span_meta(retry_root)["error_code"] == "STORAGE_FETCH_FAILED"
    _assert_no_canaries(retry_spans, ["CANARY_RAW_EXCEPTION_SECRET_BUCKET_URL"])

    # 2. Dead-letter exhausted retries
    exp_dead = InMemorySpanExporter()
    tr_dead = _make_inmem_tracer(exp_dead, settings=cfg)
    repo_dead = _FakeJobRepo(doc=doc, retry_outcome="dead")
    _patch_repo(monkeypatch, repo_dead)
    with caplog.at_level(logging.ERROR):
        await pipeline_module.process_ingestion_job(
            _make_job(attempts=3, max_attempts=3),
            worker_id="w-dead",
            session_factory=_dummy_session_factory(),
            object_store=_FailStorage(),
            settings=cfg,
            embedder=FakeEmbedder(dim=8),
            vector_store=FakeVectorStore(),
            tracer=tr_dead,
        )
    await tr_dead.aclose()
    assert "ingestion_job_dead" in caplog.text
    dead_root = next(s for s in exp_dead.get_finished_spans() if s.name == "ingestion.ingest")
    dead_meta = _span_meta(dead_root)
    assert dead_meta["status"] == "dead"
    assert dead_meta["attempts"] == 3
    assert dead_meta["max_attempts"] == 3
    assert dead_meta["error_code"] == "STORAGE_FETCH_FAILED"

    # 3. Permanent failure + sanitized exception classification
    exp_perm = InMemorySpanExporter()
    tr_perm = _make_inmem_tracer(exp_perm, settings=cfg)
    await obj_store.put(doc.storage_key, b"corrupt-bytes", "application/pdf")
    repo_perm = _FakeJobRepo(doc=doc)
    _patch_repo(monkeypatch, repo_perm)

    def _boom_pdf(_b: bytes, **_kw: Any) -> list[ExtractedSection]:
        raise PermanentIngestionError("PDF_CORRUPT", "CANARY_PERM_RAW_ERROR")

    monkeypatch.setattr(pipeline_module, "extract_pdf", _boom_pdf)
    await pipeline_module.process_ingestion_job(
        _make_job(),
        worker_id="w-perm",
        session_factory=_dummy_session_factory(),
        object_store=obj_store,
        settings=cfg,
        embedder=FakeEmbedder(dim=8),
        vector_store=FakeVectorStore(),
        tracer=tr_perm,
    )
    await tr_perm.aclose()
    assert repo_perm.failed_permanent[0][0] == "PDF_CORRUPT"
    perm_spans = list(exp_perm.get_finished_spans())
    perm_root = next(s for s in perm_spans if s.name == "ingestion.ingest")
    assert _span_meta(perm_root)["status"] == "error"
    assert _span_meta(perm_root)["error_code"] == "PDF_CORRUPT"
    _assert_no_canaries(perm_spans, ["CANARY_PERM_RAW_ERROR"])

    # 4. Lease loss aborts cleanly
    exp_lease = InMemorySpanExporter()
    tr_lease = _make_inmem_tracer(exp_lease, settings=cfg)
    repo_lease = _FakeJobRepo(doc=doc, raise_on_persist=LeaseLostError("lost"))
    _patch_repo(monkeypatch, repo_lease)
    monkeypatch.setattr(
        pipeline_module,
        "extract_pdf",
        lambda _b, **_kw: [ExtractedSection(text="Valid text", page=1)],
    )
    await pipeline_module.process_ingestion_job(
        _make_job(),
        worker_id="w-lease",
        session_factory=_dummy_session_factory(),
        object_store=obj_store,
        settings=cfg,
        embedder=FakeEmbedder(dim=8),
        vector_store=FakeVectorStore(),
        tracer=tr_lease,
    )
    await tr_lease.aclose()
    lease_root = next(s for s in exp_lease.get_finished_spans() if s.name == "ingestion.ingest")
    assert _span_meta(lease_root)["status"] == "aborted"
    assert _span_meta(lease_root)["abort_reason"] == "lease_lost"


async def test_broken_langfuse_client_never_interrupts_ingestion_or_dead_letter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _BrokenSpan:
        def update(self, **_kwargs: Any) -> None:
            raise RuntimeError("langfuse span update down")

        def end(self) -> None:
            raise RuntimeError("langfuse span end down")

    class _BrokenExitClient:
        def __init__(self, fail_enter: bool) -> None:
            self._fail_enter = fail_enter

        @contextmanager
        def start_as_current_observation(self, **_kwargs: Any) -> Iterator[Any]:
            if self._fail_enter:
                raise RuntimeError("langfuse start down")
            try:
                yield _BrokenSpan()
            finally:
                raise RuntimeError("langfuse exit down")

        def flush(self) -> None:
            raise RuntimeError("langfuse flush down")

        def shutdown(self) -> None:
            raise RuntimeError("langfuse shutdown down")

    cfg = _make_settings()
    doc = _make_doc()
    obj_store = FakeObjectStore()
    await obj_store.put(doc.storage_key, b"pdf-bytes", "application/pdf")
    monkeypatch.setattr(
        pipeline_module,
        "extract_pdf",
        lambda _b, **_kw: [ExtractedSection(text="Resilient body.", page=1)],
    )

    for fail_enter in (True, False):
        tracer: ObservabilityTracer = LangfuseTracer(
            client=_BrokenExitClient(fail_enter=fail_enter),
            flush_timeout_seconds=0.1,
        )
        repo = _FakeJobRepo(doc=doc)
        _patch_repo(monkeypatch, repo)
        await pipeline_module.process_ingestion_job(
            _make_job(),
            worker_id="w-broken",
            session_factory=_dummy_session_factory(),
            object_store=obj_store,
            settings=cfg,
            embedder=FakeEmbedder(dim=8),
            vector_store=FakeVectorStore(),
            tracer=tracer,
        )
        await tracer.aclose()
        assert repo.finalized_indexed is True


async def test_run_worker_initializes_single_tracer_processes_jobs_and_flushes_on_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exporter = InMemorySpanExporter()
    cfg = _make_settings()
    tracer = _make_inmem_tracer(exporter, settings=cfg)
    build_calls: list[Settings] = []

    def _single_tracer_factory(settings: Settings) -> ObservabilityTracer:
        build_calls.append(settings)
        return tracer

    class _ClosableFakeVectorStore(FakeVectorStore):
        def __init__(self) -> None:
            super().__init__()
            self.closed = False

        async def aclose(self) -> None:
            self.closed = True

    vec_store = _ClosableFakeVectorStore()
    obj_store = FakeObjectStore()
    doc = _make_doc()
    await obj_store.put(doc.storage_key, b"pdf", "application/pdf")
    monkeypatch.setattr(
        pipeline_module,
        "extract_pdf",
        lambda _b, **_kw: [ExtractedSection(text="Worker trace test text.", page=1)],
    )

    jobs = [
        _make_job(job_id=UUID("11111111-2222-3333-4444-000000000001")),
        _make_job(job_id=UUID("11111111-2222-3333-4444-000000000002")),
    ]
    fake_repo = _FakeJobRepo(doc=doc)
    _patch_repo(monkeypatch, fake_repo)

    stop_ev = asyncio.Event()

    class _WorkerLoopRepo:
        def __init__(self, _session: Any) -> None:
            pass

        async def reap_expired_leases(self) -> tuple[int, int]:
            return 0, 0

        async def claim_next_job(self, **_kwargs: Any) -> IngestionJobDTO | None:
            if jobs:
                return jobs.pop(0)
            stop_ev.set()
            return None

    async def _noop_init(_url: str, **_kwargs: Any) -> None:
        return None

    async def _noop_close() -> None:
        return None

    class _FakeS3Store:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def ensure_bucket(self) -> None:
            return None

        async def get(self, key: str) -> bytes:
            return await obj_store.get(key)

        async def delete(self, key: str) -> None:
            await obj_store.delete(key)

    observed_tracers: list[Any] = []
    real_process = pipeline_module.process_ingestion_job

    async def _wrapped_process(job: IngestionJobDTO, **kwargs: Any) -> None:
        observed_tracers.append(kwargs.get("tracer"))
        await real_process(job, **kwargs)

    monkeypatch.setattr(ingest_worker, "get_settings", lambda: cfg)
    monkeypatch.setattr(ingest_worker, "init_db", _noop_init)
    monkeypatch.setattr(ingest_worker, "close_db", _noop_close)
    monkeypatch.setattr(ingest_worker, "get_session_factory", _dummy_session_factory)
    monkeypatch.setattr(ingest_worker, "S3ObjectStore", _FakeS3Store)
    monkeypatch.setattr(ingest_worker, "build_embedder", lambda _s: FakeEmbedder(dim=8))
    monkeypatch.setattr(ingest_worker, "build_vector_store", lambda _s: vec_store)
    monkeypatch.setattr(ingest_worker, "build_ingestion_tracer", _single_tracer_factory)
    monkeypatch.setattr(ingest_worker, "JobRepository", _WorkerLoopRepo)
    monkeypatch.setattr(ingest_worker, "process_ingestion_job", _wrapped_process)

    await ingest_worker.run_worker(stop_event=stop_ev)

    assert len(build_calls) == 1
    assert observed_tracers == [tracer, tracer]
    assert tracer.enabled is False  # flushed and closed on worker shutdown
    assert vec_store.closed is True

    spans = list(exporter.get_finished_spans())
    root_spans = [s for s in spans if s.name == "ingestion.ingest"]
    assert len(root_spans) == 2
    assert {format(s.context.trace_id, "032x") for s in root_spans} == {
        format(root_spans[0].context.trace_id, "032x"),
        format(root_spans[1].context.trace_id, "032x"),
    }
    assert root_spans[0].context.trace_id != root_spans[1].context.trace_id

    # Worker shutdown still completes cleanly even if tracer.aclose() raises
    class _BrokenCloseTracer:
        async def aclose(self) -> None:
            raise RuntimeError("close failure")

    vec_store2 = _ClosableFakeVectorStore()
    jobs.clear()
    stop_ev2 = asyncio.Event()

    class _ImmediateStopRepo(_WorkerLoopRepo):
        async def claim_next_job(self, **_kwargs: Any) -> IngestionJobDTO | None:
            stop_ev2.set()
            return None

    monkeypatch.setattr(ingest_worker, "build_vector_store", lambda _s: vec_store2)
    monkeypatch.setattr(ingest_worker, "build_ingestion_tracer", lambda _s: _BrokenCloseTracer())
    monkeypatch.setattr(ingest_worker, "JobRepository", _ImmediateStopRepo)
    await ingest_worker.run_worker(stop_event=stop_ev2)
    assert vec_store2.closed is True


def test_real_job_repository_compat_sanity() -> None:
    """Guard test ensuring our stubbed method names match real JobRepository."""
    for method in (
        "claim_next_job",
        "renew_lease",
        "get_document_for_job",
        "update_stage",
        "persist_chunks_processing",
        "assert_job_and_doc_active",
        "finalize_document_indexed",
        "get_chunks_for_document",
        "finalize_reindex_document",
        "try_activate_workspace_embedding",
        "get_document_chunk_variants",
        "complete_document_deleted",
        "mark_aborted_deleted",
        "mark_failed_permanent",
        "schedule_retry_or_dead",
        "reap_expired_leases",
    ):
        assert hasattr(repo_module.JobRepository, method)
