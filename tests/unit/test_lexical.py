"""Unit tests for Okapi BM25 lexical tokenization, scoring, LRU eviction, and snapshot safety."""

from __future__ import annotations

import asyncio
from uuid import UUID

import pytest

from documind.domain.ports import LexicalIndex
from documind.retrieval.lexical import BM25LexicalIndex, tokenize_lexical

WS1 = UUID("11111111-1111-1111-1111-111111111111")
WS2 = UUID("22222222-2222-2222-2222-222222222222")
WS3 = UUID("33333333-3333-3333-3333-333333333333")

CHUNK_A = UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
CHUNK_B = UUID("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")
CHUNK_C = UUID("cccccccc-cccc-cccc-cccc-cccccccccccc")


class _StubSnapshotRepo:
    def __init__(self) -> None:
        self.versions: dict[UUID, int] = {}
        self.snapshots: dict[UUID, list[tuple[UUID, str]]] = {}
        self.load_calls: list[UUID] = []
        self.bump_after_first_load_for: UUID | None = None
        self._did_bump = False

    async def get_index_version(self, workspace_id: UUID) -> int | None:
        return self.versions.get(workspace_id)

    async def load_snapshot(self, workspace_id: UUID) -> tuple[int, list[tuple[UUID, str]]] | None:
        self.load_calls.append(workspace_id)
        ver = self.versions.get(workspace_id)
        if ver is None:
            return None
        rows = list(self.snapshots.get(workspace_id, []))
        if self.bump_after_first_load_for == workspace_id and not self._did_bump:
            self._did_bump = True
            self.versions[workspace_id] = ver + 1
            self.snapshots[workspace_id] = [(CHUNK_B, "ERR_FRESH_9099 updated snapshot body")]
        return ver, rows


def test_tokenize_lexical_preserves_identifiers_unicode_and_handles_empty() -> None:
    tokens = tokenize_lexical("Failure NO_TEXT_LAYER near FR-17 (v2.0) and café ＥＲＲ-４０２")
    assert "no_text_layer" in tokens
    assert "no" in tokens
    assert "text" in tokens
    assert "layer" in tokens
    assert "fr-17" in tokens
    assert "v2.0" in tokens
    assert "café" in tokens
    assert "err-402" in tokens

    assert tokenize_lexical("") == []
    assert tokenize_lexical("   --- ... ___   ") == []


async def test_bm25_exact_identifier_scoring_and_length_normalization() -> None:
    repo = _StubSnapshotRepo()
    repo.versions[WS1] = 1
    repo.snapshots[WS1] = [
        (CHUNK_A, "Service returned ERR-9042-QUOTA during upload retry."),
        (CHUNK_B, "General quota policy overview " + ("word " * 25) + "quota."),
        (CHUNK_C, "Unrelated onboarding checklist item."),
    ]

    index = BM25LexicalIndex(repository=repo, k1=1.5, b=0.75, max_workspaces=4)
    assert isinstance(index, LexicalIndex)

    hits = await index.search(str(WS1), "ERR-9042-QUOTA", top_k=5)
    assert [h.chunk_id for h in hits] == [str(CHUNK_A), str(CHUNK_B)]
    assert hits[0].score > hits[1].score

    # Warm hit must not reload snapshot
    assert repo.load_calls == [WS1]
    warm_hits, warm_stats = await index.search_with_stats(str(WS1), "ERR-9042-QUOTA", top_k=5)
    assert len(warm_hits) == 2
    assert warm_stats.cache_hit is True
    assert warm_stats.rebuild_ms is None
    assert warm_stats.index_version == 1
    assert repo.load_calls == [WS1]


async def test_bm25_cache_does_not_retain_raw_chunk_text() -> None:
    sentinel_sentence = "Secret exact full sentence stored only in PostgreSQL chunk rows."
    repo = _StubSnapshotRepo()
    repo.versions[WS1] = 1
    repo.snapshots[WS1] = [(CHUNK_A, sentinel_sentence)]

    index = BM25LexicalIndex(repository=repo)
    await index.search(str(WS1), "PostgreSQL", top_k=5)

    entry = index._cache[str(WS1)]
    assert sentinel_sentence not in str(entry)
    assert not hasattr(entry, "texts")
    assert not hasattr(entry, "documents")


async def test_bm25_lru_eviction_and_invalidation() -> None:
    repo = _StubSnapshotRepo()
    for ws in (WS1, WS2, WS3):
        repo.versions[ws] = 1
        repo.snapshots[ws] = [(CHUNK_A, "alpha beta policy")]

    index = BM25LexicalIndex(repository=repo, max_workspaces=2)

    await index.search(str(WS1), "alpha", top_k=3)
    await index.search(str(WS2), "alpha", top_k=3)
    # Touch WS1 again so WS2 becomes LRU
    await index.search(str(WS1), "beta", top_k=3)
    # Load WS3 -> evicts WS2, keeps WS1
    await index.search(str(WS3), "alpha", top_k=3)

    assert index.cached_workspace_count == 2
    assert str(WS1) in index._cache
    assert str(WS3) in index._cache
    assert str(WS2) not in index._cache

    # WS1 is still warm (1 load), WS2 needs rebuild
    loads_before = list(repo.load_calls)
    await index.search(str(WS1), "alpha", top_k=3)
    assert len(repo.load_calls) == len(loads_before)

    await index.invalidate(str(WS1))
    assert str(WS1) not in index._cache
    await index.search(str(WS1), "alpha", top_k=3)
    assert repo.load_calls.count(WS1) == 2


async def test_bm25_single_flight_and_stale_snapshot_retry() -> None:
    repo = _StubSnapshotRepo()
    repo.versions[WS1] = 1
    repo.snapshots[WS1] = [(CHUNK_A, "old stale keyword")]
    repo.bump_after_first_load_for = WS1

    index = BM25LexicalIndex(repository=repo)
    hits = await index.search(str(WS1), "ERR_FRESH_9099", top_k=5)
    assert [h.chunk_id for h in hits] == [str(CHUNK_B)]
    assert repo.load_calls.count(WS1) == 2
    assert index._cache[str(WS1)].index_version == 2

    # Concurrent cold queries collapse into a single load_snapshot call
    repo2 = _StubSnapshotRepo()
    repo2.versions[WS2] = 5
    repo2.snapshots[WS2] = [(CHUNK_A, "concurrent query term")]
    index2 = BM25LexicalIndex(repository=repo2)

    results = await asyncio.gather(
        *(index2.search(str(WS2), "concurrent", top_k=3) for _ in range(8))
    )
    assert all(len(res) == 1 and res[0].chunk_id == str(CHUNK_A) for res in results)
    assert repo2.load_calls.count(WS2) == 1


def test_bm25_validates_constructor_bounds() -> None:
    repo = _StubSnapshotRepo()
    with pytest.raises(ValueError, match="k1"):
        BM25LexicalIndex(repository=repo, k1=0.0)
    with pytest.raises(ValueError, match="b"):
        BM25LexicalIndex(repository=repo, b=1.2)
    with pytest.raises(ValueError, match="max_workspaces"):
        BM25LexicalIndex(repository=repo, max_workspaces=0)
    with pytest.raises(ValueError, match="requires"):
        BM25LexicalIndex()
