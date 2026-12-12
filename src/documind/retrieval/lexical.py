"""Workspace-isolated Okapi BM25 lexical index backed by PostgreSQL snapshots (PRD §6.4)."""

from __future__ import annotations

import asyncio
import math
import re
import time
import unicodedata
from collections import Counter, OrderedDict, defaultdict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from documind.core.logging import get_logger
from documind.domain.ports import Hit
from documind.storage.repositories import LexicalRepository

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[^\W_]+(?:[_./-]+[^\W_]+)*")
_SEPARATOR_RE = re.compile(r"[_./-]+")
_MAX_REBUILD_ATTEMPTS = 3
_bm25_stats_collector: ContextVar[list[BM25SearchStats] | None] = ContextVar(
    "_bm25_stats_collector", default=None
)


class LexicalSnapshotReader(Protocol):
    """Snapshot reader interface used by BM25LexicalIndex."""

    async def get_index_version(self, workspace_id: UUID) -> int | None:
        """Read current workspace index_version."""
        ...

    async def load_snapshot(self, workspace_id: UUID) -> tuple[int, list[tuple[UUID, str]]] | None:
        """Load (index_version, [(chunk_id, content), ...]) from one consistent snapshot."""
        ...


@dataclass(frozen=True, slots=True)
class BM25SearchStats:
    """Per-query BM25 diagnostic telemetry without exposing query or chunk text."""

    cache_hit: bool
    rebuild_ms: float | None
    index_version: int | None
    latency_ms: float


@dataclass(frozen=True, slots=True)
class _WorkspaceBM25Entry:
    """Memory-bounded inverted index for a single workspace (no raw chunk text retained)."""

    index_version: int
    invalidation_epoch: int
    chunk_ids: tuple[str, ...]
    doc_lengths: tuple[int, ...]
    avgdl: float
    idf: dict[str, float]
    postings: dict[str, tuple[tuple[int, int], ...]]


def tokenize_lexical(text: str) -> list[str]:
    """Normalize and tokenize text while preserving exact technical identifiers and codes.

    - Applies Unicode NFKC normalization and lowercasing.
    - Keeps composite codes (e.g. ``NO_TEXT_LAYER``, ``ERR-9042-QUOTA``, ``FR-17``, ``v2.0``)
      intact AND emits their split sub-parts so both exact-code and partial queries match.
    """
    if not text:
        return []
    normalized = unicodedata.normalize("NFKC", text).lower()
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(normalized):
        tok = match.group(0)
        tokens.append(tok)
        if _SEPARATOR_RE.search(tok):
            for part in _SEPARATOR_RE.split(tok):
                if part:
                    tokens.append(part)
    return tokens


def _build_entry(
    rows: list[tuple[UUID, str]],
    *,
    index_version: int,
    invalidation_epoch: int,
) -> _WorkspaceBM25Entry:
    """Build an immutable inverted index entry without retaining source chunk strings."""
    num_docs = len(rows)
    if num_docs == 0:
        return _WorkspaceBM25Entry(
            index_version=index_version,
            invalidation_epoch=invalidation_epoch,
            chunk_ids=(),
            doc_lengths=(),
            avgdl=0.0,
            idf={},
            postings={},
        )

    chunk_ids: list[str] = []
    doc_lengths: list[int] = []
    temp_postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
    total_len = 0

    for doc_idx, (chunk_id, content) in enumerate(rows):
        chunk_ids.append(str(chunk_id))
        tokens = tokenize_lexical(content)
        doc_len = len(tokens)
        doc_lengths.append(doc_len)
        total_len += doc_len
        if doc_len == 0:
            continue
        tf_counts = Counter(tokens)
        for term, tf in tf_counts.items():
            temp_postings[term].append((doc_idx, tf))

    avgdl = total_len / num_docs if num_docs > 0 else 0.0
    idf: dict[str, float] = {}
    postings: dict[str, tuple[tuple[int, int], ...]] = {}
    for term, plist in temp_postings.items():
        df = len(plist)
        idf[term] = math.log(((num_docs - df + 0.5) / (df + 0.5)) + 1.0)
        postings[term] = tuple(plist)

    return _WorkspaceBM25Entry(
        index_version=index_version,
        invalidation_epoch=invalidation_epoch,
        chunk_ids=tuple(chunk_ids),
        doc_lengths=tuple(doc_lengths),
        avgdl=avgdl,
        idf=idf,
        postings=postings,
    )


class BM25LexicalIndex:
    """Thread/async-safe per-workspace LRU Okapi BM25 lexical index implementing LexicalIndex."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
        *,
        repository: LexicalSnapshotReader | None = None,
        k1: float = 1.5,
        b: float = 0.75,
        max_workspaces: int = 128,
    ) -> None:
        if repository is None:
            if session_factory is None:
                msg = "BM25LexicalIndex requires either session_factory or repository"
                raise ValueError(msg)
            repository = LexicalRepository(session_factory)
        if k1 <= 0.0:
            msg = "BM25 k1 must be > 0"
            raise ValueError(msg)
        if b < 0.0 or b > 1.0:
            msg = "BM25 b must be between 0.0 and 1.0"
            raise ValueError(msg)
        if max_workspaces < 1:
            msg = "BM25 max_workspaces must be >= 1"
            raise ValueError(msg)

        self._repo = repository
        self._k1 = k1
        self._b = b
        self._max_workspaces = max_workspaces
        self._cache: OrderedDict[str, _WorkspaceBM25Entry] = OrderedDict()
        self._invalidation_epochs: dict[str, int] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._lock_refs: dict[str, int] = {}

    @asynccontextmanager
    async def _acquire_workspace_lock(self, ws_key: str) -> AsyncIterator[None]:
        """Acquire per-workspace lock and prune unreferenced locks when uncached."""
        lock = self._locks.get(ws_key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[ws_key] = lock
        self._lock_refs[ws_key] = self._lock_refs.get(ws_key, 0) + 1
        try:
            async with lock:
                yield
        finally:
            remaining = self._lock_refs.get(ws_key, 1) - 1
            if remaining <= 0:
                self._lock_refs.pop(ws_key, None)
                if ws_key not in self._cache:
                    self._locks.pop(ws_key, None)
                    self._invalidation_epochs.pop(ws_key, None)
            else:
                self._lock_refs[ws_key] = remaining

    @property
    def cached_workspace_count(self) -> int:
        """Return number of workspace entries currently held in LRU cache (for tests/metrics)."""
        return len(self._cache)

    @property
    def lock_count(self) -> int:
        """Return number of workspace locks currently retained (for tests/diagnostics)."""
        return len(self._locks)

    def _publish_entry_locked(self, ws_key: str, entry: _WorkspaceBM25Entry) -> None:
        """Insert or update cache entry while holding the workspace lock and enforcing LRU cap."""
        existing = self._cache.get(ws_key)
        if existing is not None and entry.index_version < existing.index_version:
            return
        self._cache[ws_key] = entry
        self._cache.move_to_end(ws_key)
        while len(self._cache) > self._max_workspaces:
            evicted_key, _ = self._cache.popitem(last=False)
            if self._lock_refs.get(evicted_key, 0) == 0:
                self._locks.pop(evicted_key, None)
                self._invalidation_epochs.pop(evicted_key, None)

    async def invalidate(self, workspace_id: str) -> None:
        """Invalidate the cached BM25 index for a workspace safely under its workspace lock."""
        ws_uuid = UUID(str(workspace_id))
        ws_key = str(ws_uuid)
        async with self._acquire_workspace_lock(ws_key):
            self._invalidation_epochs[ws_key] = self._invalidation_epochs.get(ws_key, 0) + 1
            self._cache.pop(ws_key, None)

    async def _get_or_rebuild_entry(
        self, ws_uuid: UUID, ws_key: str
    ) -> tuple[_WorkspaceBM25Entry | None, bool, float | None]:
        """Return (entry, cache_hit, rebuild_ms), rebuilding via REPEATABLE READ when stale."""
        db_version = await self._repo.get_index_version(ws_uuid)
        if db_version is None:
            async with self._acquire_workspace_lock(ws_key):
                self._cache.pop(ws_key, None)
            return None, False, None

        async with self._acquire_workspace_lock(ws_key):
            cached = self._cache.get(ws_key)
            if cached is not None and cached.index_version == db_version:
                self._cache.move_to_end(ws_key)
                return cached, True, None

            # Re-read version inside lock in case a concurrent waiter already rebuilt & bumped
            db_version_locked = await self._repo.get_index_version(ws_uuid)
            if db_version_locked is None:
                self._cache.pop(ws_key, None)
                return None, False, None
            if cached is not None and cached.index_version == db_version_locked:
                self._cache.move_to_end(ws_key)
                return cached, True, None

            ephemeral_entry: _WorkspaceBM25Entry | None = None
            rebuild_started = time.perf_counter()
            for _attempt in range(_MAX_REBUILD_ATTEMPTS):
                epoch_before = self._invalidation_epochs.get(ws_key, 0)
                snapshot = await self._repo.load_snapshot(ws_uuid)
                if snapshot is None:
                    self._cache.pop(ws_key, None)
                    return None, False, None
                snap_version, rows = snapshot
                built = _build_entry(
                    rows,
                    index_version=snap_version,
                    invalidation_epoch=epoch_before,
                )
                ephemeral_entry = built

                latest_version = await self._repo.get_index_version(ws_uuid)
                epoch_after = self._invalidation_epochs.get(ws_key, 0)
                if (
                    latest_version is not None
                    and latest_version == snap_version
                    and epoch_after == epoch_before
                ):
                    rebuild_ms = round((time.perf_counter() - rebuild_started) * 1000.0, 2)
                    self._publish_entry_locked(ws_key, built)
                    logger.info(
                        "bm25_index_rebuilt",
                        workspace_id=ws_key,
                        index_version=snap_version,
                        chunk_count=len(built.chunk_ids),
                        rebuild_ms=rebuild_ms,
                    )
                    return self._cache.get(ws_key, built), False, rebuild_ms

                logger.warning(
                    "bm25_snapshot_stale_retrying",
                    workspace_id=ws_key,
                    snapshot_version=snap_version,
                    latest_version=latest_version,
                )

            rebuild_ms = round((time.perf_counter() - rebuild_started) * 1000.0, 2)
            return ephemeral_entry, False, rebuild_ms

    async def search_with_stats(
        self, workspace_id: str, query: str, top_k: int
    ) -> tuple[list[Hit], BM25SearchStats]:
        """Score matching chunks inside workspace and return diagnostics safely."""
        started = time.perf_counter()
        collector: list[BM25SearchStats] = []
        token = _bm25_stats_collector.set(collector)
        try:
            hits = await self.search(workspace_id, query, top_k)
        finally:
            _bm25_stats_collector.reset(token)
        if collector:
            return hits, collector[0]
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return hits, BM25SearchStats(
            cache_hit=False,
            rebuild_ms=None,
            index_version=None,
            latency_ms=latency_ms,
        )

    async def search(self, workspace_id: str, query: str, top_k: int) -> list[Hit]:
        """Score matching chunks for a query strictly inside one workspace."""
        started = time.perf_counter()
        collector = _bm25_stats_collector.get()

        def _record_stats(stats: BM25SearchStats) -> None:
            if collector is not None:
                collector.append(stats)

        if top_k <= 0:
            _record_stats(
                BM25SearchStats(
                    cache_hit=False, rebuild_ms=None, index_version=None, latency_ms=0.0
                )
            )
            return []
        query_tokens = tokenize_lexical(query)
        if not query_tokens:
            _record_stats(
                BM25SearchStats(
                    cache_hit=False, rebuild_ms=None, index_version=None, latency_ms=0.0
                )
            )
            return []

        ws_uuid = UUID(str(workspace_id))
        ws_key = str(ws_uuid)
        entry, cache_hit, rebuild_ms = await self._get_or_rebuild_entry(ws_uuid, ws_key)
        if entry is None or not entry.chunk_ids or entry.avgdl <= 0.0:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            idx_ver = entry.index_version if entry is not None else None
            logger.info(
                "bm25_search_completed",
                workspace_id=ws_key,
                index_version=idx_ver,
                cache_hit=cache_hit,
                rebuild_ms=rebuild_ms,
                hit_count=0,
                latency_ms=latency_ms,
            )
            _record_stats(
                BM25SearchStats(
                    cache_hit=cache_hit,
                    rebuild_ms=rebuild_ms,
                    index_version=idx_ver,
                    latency_ms=latency_ms,
                )
            )
            return []

        qtf_map = Counter(query_tokens)
        scores: dict[int, float] = defaultdict(float)
        k1 = self._k1
        b = self._b
        avgdl = entry.avgdl
        doc_lengths = entry.doc_lengths

        for term, q_weight in qtf_map.items():
            plist = entry.postings.get(term)
            if not plist:
                continue
            idf = entry.idf[term]
            for doc_idx, tf in plist:
                dl = doc_lengths[doc_idx]
                denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
                scores[doc_idx] += q_weight * idf * ((tf * (k1 + 1.0)) / denom)

        ranked = (
            sorted(
                ((score, entry.chunk_ids[doc_idx]) for doc_idx, score in scores.items()),
                key=lambda item: (-item[0], item[1]),
            )[:top_k]
            if scores
            else []
        )
        hits = [Hit(chunk_id=chunk_id, score=score) for score, chunk_id in ranked]
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        logger.info(
            "bm25_search_completed",
            workspace_id=ws_key,
            index_version=entry.index_version,
            cache_hit=cache_hit,
            rebuild_ms=rebuild_ms,
            hit_count=len(hits),
            latency_ms=latency_ms,
        )
        _record_stats(
            BM25SearchStats(
                cache_hit=cache_hit,
                rebuild_ms=rebuild_ms,
                index_version=entry.index_version,
                latency_ms=latency_ms,
            )
        )
        return hits
