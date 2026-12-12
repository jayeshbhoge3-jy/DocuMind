"""Unit tests for FastEmbedReranker, bounded timeout capacity, lifecycle, and context prep."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Iterable
from typing import Any
from uuid import UUID

import pytest

from documind.core.settings import Settings
from documind.domain.fakes import FakeReranker
from documind.domain.models import RerankedHitDTO, VerifiedChunkDTO
from documind.domain.ports import Passage, Reranker
from documind.retrieval.context import prepare_evidence_context
from documind.retrieval.reranker import (
    FastEmbedReranker,
    RerankerOverloadedError,
    RerankerTimeoutError,
    RerankerUnavailableError,
    build_reranker,
    logistic_display_score,
)


class _StubBackend:
    def __init__(self, score_fn: Any) -> None:
        self.calls: list[tuple[str, list[str], int]] = []
        self._score_fn = score_fn

    def rerank(
        self, query: str, documents: Iterable[str], batch_size: int = 64, **kwargs: Any
    ) -> Iterable[float]:
        doc_list = list(documents)
        self.calls.append((query, doc_list, batch_size))
        return self._score_fn(query, doc_list, batch_size)


async def test_reranker_raw_logit_ordering_dedup_truncation_and_batching() -> None:
    backend = _StubBackend(lambda q, docs, bs: [-2.4 if "irrelevant" in d else 4.2 for d in docs])
    reranker = FastEmbedReranker(
        model_name="Xenova/ms-marco-MiniLM-L-6-v2",
        batch_size=16,
        max_chars=25,
        max_query_chars=12,
        encoder_factory=lambda: backend,
    )
    assert isinstance(reranker, Reranker)

    long_relevant = "relevant answer text beyond twenty five chars"
    passages = [
        Passage(chunk_id="c1", text="irrelevant noise passage"),
        Passage(chunk_id="c1", text="duplicate should be dropped"),
        Passage(chunk_id="c2", text=long_relevant, metadata={"page": 2}),
    ]
    # Include 28 more chunks to exercise 30-item batching cleanly
    for i in range(3, 31):
        passages.append(Passage(chunk_id=f"c{i}", text="irrelevant filler"))

    ranked = await reranker.rerank("  long query text here  ", passages, top_n=8)
    assert len(ranked) == 8
    assert ranked[0].chunk_id == "c2"
    assert ranked[0].score == 4.2  # Raw logit preserved as primary score
    assert ranked[0].text == long_relevant  # Caller text preserved intact
    assert ranked[0].metadata == {"page": 2}
    assert ranked[1].score == -2.4

    # Single batched backend invocation with batch_size=16 and truncated inputs
    assert len(backend.calls) == 1
    q_sent, docs_sent, bs_sent = backend.calls[0]
    assert bs_sent == 16
    assert len(q_sent) == 12
    assert len(docs_sent) == 30
    assert all(len(d) <= 25 for d in docs_sent)

    await reranker.aclose()


async def test_reranker_empty_inputs_and_sigmoid_display_helper() -> None:
    calls = 0

    def _never_called() -> _StubBackend:
        nonlocal calls
        calls += 1
        return _StubBackend(lambda q, docs, bs: [])

    reranker = FastEmbedReranker(encoder_factory=_never_called)
    assert await reranker.rerank("query", [], top_n=5) == []
    assert await reranker.rerank("   ", [Passage(chunk_id="c1", text="abc")], top_n=5) == []
    assert await reranker.rerank("query", [Passage(chunk_id="c1", text="abc")], top_n=0) == []
    assert calls == 0
    assert reranker.state == "loading"

    # Logistic normalization is strictly monotonic in (0, 1) and handles extreme logits
    assert (
        logistic_display_score(-100.0) < logistic_display_score(0.0) < logistic_display_score(5.0)
    )
    assert logistic_display_score(0.0) == pytest.approx(0.5)

    await reranker.aclose()


async def test_reranker_single_flight_lifecycle_states_and_failure() -> None:
    factory_calls = 0
    release_init = threading.Event()

    def _slow_factory() -> _StubBackend:
        nonlocal factory_calls
        factory_calls += 1
        release_init.wait(timeout=2.0)
        return _StubBackend(lambda q, docs, bs: [1.0 for _ in docs])

    reranker = FastEmbedReranker(timeout_seconds=2.0, encoder_factory=_slow_factory)
    assert reranker.state == "loading"

    # Concurrent calls during loading trigger factory strictly once
    t1 = asyncio.create_task(reranker.rerank("q", [Passage(chunk_id="c1", text="hello")], top_n=1))
    t2 = asyncio.create_task(reranker.rerank("q", [Passage(chunk_id="c1", text="hello")], top_n=1))
    await asyncio.sleep(0.02)
    release_init.set()
    res1, res2 = await asyncio.gather(t1, t2)
    assert factory_calls == 1
    assert reranker.state == "ready"
    assert res1[0].score == 1.0 and res2[0].score == 1.0
    await reranker.aclose()

    # Load failure transitions cleanly to 'failed' without duplicate retries
    fail_calls = 0

    def _broken_factory() -> _StubBackend:
        nonlocal fail_calls
        fail_calls += 1
        raise OSError("HF download unreachable")

    broken = FastEmbedReranker(timeout_seconds=1.0, encoder_factory=_broken_factory)
    with pytest.raises(RerankerUnavailableError):
        await broken.rerank("q", [Passage(chunk_id="c1", text="hi")], top_n=1)
    assert broken.state == "failed"
    with pytest.raises(RerankerUnavailableError):
        await broken.rerank("q", [Passage(chunk_id="c1", text="hi")], top_n=1)
    assert fail_calls == 1
    await broken.aclose()


async def test_reranker_timeout_flood_never_leaks_concurrency_capacity() -> None:
    started_event = threading.Event()
    release_worker = threading.Event()
    active_lock = threading.Lock()
    active_now = 0
    max_observed_active = 0

    def _blocking_score(q: str, docs: list[str], bs: int) -> list[float]:
        nonlocal active_now, max_observed_active
        with active_lock:
            active_now += 1
            max_observed_active = max(max_observed_active, active_now)
        started_event.set()
        release_worker.wait(timeout=3.0)
        with active_lock:
            active_now -= 1
        return [0.5 for _ in docs]

    reranker = FastEmbedReranker(
        max_concurrency=1,
        max_queued=1,
        timeout_seconds=0.04,
        encoder_factory=lambda: _StubBackend(_blocking_score),
    )
    # Warm up first so test isolates inference admission bounds
    await reranker.start_preload()
    await asyncio.sleep(0.01)

    passages = [Passage(chunk_id="c1", text="blocked inference passage")]

    # First 2 calls consume max_pending (1 active + 1 queued) and both time out
    with pytest.raises(RerankerTimeoutError):
        await reranker.rerank("q", passages, top_n=1)
    assert started_event.wait(timeout=1.0)
    assert reranker.pending_jobs == 1

    with pytest.raises(RerankerTimeoutError):
        await reranker.rerank("q", passages, top_n=1)
    assert reranker.pending_jobs == 2

    # Subsequent flood must be rejected immediately without queueing behind stalled ONNX thread
    for _ in range(4):
        with pytest.raises(RerankerOverloadedError):
            await reranker.rerank("q", passages, top_n=1)

    assert max_observed_active == 1

    # Unblock worker -> callbacks release capacity cleanly back to 0
    release_worker.set()
    for _ in range(40):
        if reranker.pending_jobs == 0:
            break
        await asyncio.sleep(0.02)
    assert reranker.pending_jobs == 0

    recovered = await reranker.rerank("q", passages, top_n=1)
    assert len(recovered) == 1
    assert max_observed_active == 1
    await reranker.aclose()


async def test_reranker_graceful_shutdown_drains_active_inference() -> None:
    worker_started = threading.Event()
    release_worker = threading.Event()
    finished = threading.Event()

    def _slow_inference(q: str, docs: list[str], bs: int) -> list[float]:
        worker_started.set()
        release_worker.wait(timeout=2.0)
        finished.set()
        return [2.0 for _ in docs]

    reranker = FastEmbedReranker(
        max_concurrency=1,
        max_queued=1,
        timeout_seconds=2.0,
        shutdown_timeout_seconds=2.0,
        encoder_factory=lambda: _StubBackend(_slow_inference),
    )
    await reranker.start_preload()
    await asyncio.sleep(0.01)

    inflight = asyncio.create_task(
        reranker.rerank("q", [Passage(chunk_id="c1", text="running")], top_n=1)
    )
    await asyncio.to_thread(worker_started.wait, 1.0)

    closing_task = asyncio.create_task(reranker.aclose())
    await asyncio.sleep(0.02)
    with pytest.raises(RerankerUnavailableError):
        await reranker.rerank("q", [Passage(chunk_id="c2", text="rejected")], top_n=1)

    release_worker.set()
    await closing_task
    res = await inflight
    assert finished.is_set()
    assert res[0].score == 2.0


def test_build_reranker_and_prepare_evidence_context() -> None:
    fake_settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql+asyncpg://u:p@localhost:5433/db",
        jwt_secret="test-secret-key-at-least-16",
        reranker_provider="fake",
    )
    assert isinstance(build_reranker(fake_settings), FakeReranker)

    real_settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql+asyncpg://u:p@localhost:5433/db",
        jwt_secret="test-secret-key-at-least-16",
        reranker_provider="fastembed",
        reranker_model="Xenova/ms-marco-MiniLM-L-6-v2",
    )
    real_reranker = build_reranker(real_settings)
    assert isinstance(real_reranker, FastEmbedReranker)
    assert real_reranker.model_name == "Xenova/ms-marco-MiniLM-L-6-v2"

    # prepare_evidence_context preserves provenance, citation numbering, and char budget
    hits = [
        RerankedHitDTO(
            chunk=VerifiedChunkDTO(
                id=UUID(int=i + 1),
                document_id=UUID(int=100),
                workspace_id=UUID(int=200),
                chunk_index=i,
                content=f"chunk {i} body",
                page=i + 1,
                heading="Policy",
                filename="guide.pdf",
                source_url=None,
                token_count=4,
                chunker_version="rc-512-64-v1",
            ),
            rrf_score=0.03,
            rerank_score=5.0 - i,
        )
        for i in range(4)
    ]
    ctx = prepare_evidence_context(hits, context_k=3, max_chars=28)
    assert [c.citation_index for c in ctx] == [1, 2]
    assert ctx[0].filename == "guide.pdf"
    assert ctx[0].page == 1
    assert ctx[0].score == 5.0
