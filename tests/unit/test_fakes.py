"""Unit tests for deterministic offline fakes (PRD §14.4)."""

from __future__ import annotations

import pytest

from documind.core.errors import ServiceUnavailableError
from documind.domain.fakes import (
    FakeEmbedder,
    FakeLexicalIndex,
    FakeLLM,
    FakeReranker,
    FakeVectorStore,
)
from documind.domain.ports import (
    LLM,
    Embedder,
    LexicalIndex,
    Passage,
    Reranker,
    VectorItem,
    VectorStore,
)


async def test_fake_embedder_is_deterministic() -> None:
    embedder = FakeEmbedder()
    assert isinstance(embedder, Embedder)
    v1 = await embedder.embed(["hello world"])
    v2 = await embedder.embed(["hello world"])
    assert v1 == v2
    assert len(v1[0]) == embedder.dim


async def test_fake_llm_streams_and_completes() -> None:
    llm = FakeLLM("Test answer [1].")
    assert isinstance(llm, LLM)
    full = await llm.complete([{"role": "user", "content": "hi"}], model="fake", timeout=5.0)
    assert full == "Test answer [1]."
    tokens = [tok async for tok in llm.stream([{"role": "user", "content": "hi"}], model="fake")]
    assert "".join(tokens).strip() == "Test answer [1]."


async def test_fake_llm_usage_tracking_and_missing_usage_mode() -> None:
    llm = FakeLLM(responses=["First [1].", "Second [2]."])
    r1 = await llm.complete_with_usage(
        [{"role": "user", "content": "one"}],
        model="gpt-4o-mini",
        timeout=12.5,
        max_tokens=1024,
    )
    r2 = await llm.complete_with_usage(
        [{"role": "user", "content": "two"}],
        model="gpt-4o-mini",
        timeout=8.0,
        max_tokens=512,
    )
    assert r1.content == "First [1]."
    assert r2.content == "Second [2]."
    assert r1.usage.prompt_tokens is not None and r1.usage.prompt_tokens > 0
    assert r1.usage.total_tokens is not None
    assert llm.call_count == 2
    assert llm.calls[0]["timeout"] == 12.5
    assert llm.calls[0]["max_tokens"] == 1024

    missing_usage_llm = FakeLLM("Fallback answer [1].", usage=(None, None, None))
    missing = await missing_usage_llm.complete_with_usage(
        [{"role": "user", "content": "hello"}],
        model="fake",
        timeout=5.0,
    )
    assert missing.usage.prompt_tokens is None
    assert missing.usage.completion_tokens is None
    assert missing.usage.total_tokens is None


async def test_fake_llm_stream_with_usage_modes_and_failures() -> None:
    separate_llm = FakeLLM("Refunds take 14 days [1].", usage=(50, 8, 58))
    chunks_sep = [
        c
        async for c in separate_llm.stream_with_usage(
            [{"role": "user", "content": "refunds?"}],
            model="gpt-4o-mini",
            timeout=10.0,
        )
    ]
    assert "".join(c.delta for c in chunks_sep) == "Refunds take 14 days [1]."
    assert chunks_sep[-1].delta == ""
    assert chunks_sep[-1].usage is not None
    assert chunks_sep[-1].usage.total_tokens == 58
    assert chunks_sep[-1].finish_reason == "stop"

    attached_llm = FakeLLM(
        "Hello world",
        usage=(10, 2, 12),
        emit_separate_usage_chunk=False,
    )
    chunks_att = [
        c async for c in attached_llm.stream_with_usage([{"role": "user", "content": "hi"}])
    ]
    assert "".join(c.delta for c in chunks_att) == "Hello world"
    assert chunks_att[-1].delta == "world"
    assert chunks_att[-1].usage is not None and chunks_att[-1].usage.total_tokens == 12

    failing_llm = FakeLLM("One two three four", fail_after_chunks=2)
    seen: list[str] = []
    with pytest.raises(ServiceUnavailableError):
        async for c in failing_llm.stream_with_usage([{"role": "user", "content": "q"}]):
            seen.append(c.delta)
    assert len(seen) == 2

    slow_llm = FakeLLM("One two", chunk_delay_seconds=0.05)
    with pytest.raises(ServiceUnavailableError):
        async for _c in slow_llm.stream_with_usage(
            [{"role": "user", "content": "q"}],
            timeout=1.0,
            idle_timeout=0.01,
        ):
            pass


async def test_fake_vector_store_isolation() -> None:
    store = FakeVectorStore()
    assert isinstance(store, VectorStore)
    await store.upsert("ws-1", [VectorItem(id="c1", embedding=[0.1], metadata={})])
    hits_ws1 = await store.query("ws-1", [0.1], top_k=5)
    hits_ws2 = await store.query("ws-2", [0.1], top_k=5)
    assert len(hits_ws1) == 1
    assert len(hits_ws2) == 0


async def test_fake_reranker_preserves_order() -> None:
    reranker = FakeReranker()
    assert isinstance(reranker, Reranker)
    passages = [Passage(chunk_id="c1", text="a"), Passage(chunk_id="c2", text="b")]
    ranked = await reranker.rerank("q", passages, top_n=1)
    assert len(ranked) == 1
    assert ranked[0].chunk_id == "c1"


async def test_fake_reranker_scored_lexical_and_dedup_modes() -> None:
    passages = [
        Passage(chunk_id="c1", text="general onboarding checklist"),
        Passage(chunk_id="c1", text="duplicate should be skipped"),
        Passage(chunk_id="c2", text="quota error ERR_402 runbook"),
    ]
    seeded = FakeReranker(scores={"c1": -1.5, "c2": 3.25})
    ranked_seeded = await seeded.rerank("quota", passages, top_n=5)
    assert [p.chunk_id for p in ranked_seeded] == ["c2", "c1"]
    assert ranked_seeded[0].score == 3.25

    overlap = FakeReranker(lexical_overlap=True)
    ranked_overlap = await overlap.rerank("quota error", passages, top_n=5)
    assert [p.chunk_id for p in ranked_overlap] == ["c2", "c1"]
    assert await overlap.rerank("quota", [], top_n=5) == []
    assert await overlap.rerank("quota", passages, top_n=0) == []


async def test_fake_lexical_index_workspace_isolation_and_invalidation() -> None:
    idx = FakeLexicalIndex()
    assert isinstance(idx, LexicalIndex)
    idx.seed("ws-1", {"c1": "Error ERR_TIMEOUT_402 during upload", "c2": "normal summary"})
    idx.seed("ws-2", {"c3": "ERR_TIMEOUT_402 in another workspace"})

    hits_ws1 = await idx.search("ws-1", "ERR_TIMEOUT_402", top_k=5)
    assert [h.chunk_id for h in hits_ws1] == ["c1"]

    await idx.invalidate("ws-1")
    assert await idx.search("ws-1", "ERR_TIMEOUT_402", top_k=5) == []
    assert [h.chunk_id for h in await idx.search("ws-2", "ERR_TIMEOUT_402", top_k=5)] == ["c3"]
