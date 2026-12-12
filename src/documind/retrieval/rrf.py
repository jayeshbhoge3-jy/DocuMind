"""Deterministic Reciprocal Rank Fusion (RRF) for hybrid retrieval (PRD §6.1)."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from documind.domain.models import FusedHitDTO
from documind.domain.ports import Hit


@dataclass(slots=True)
class _RrfAccumulator:
    rrf_score: float = 0.0
    dense_rank: int | None = None
    dense_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None


def _dedupe_ranked_hits(hits: list[Hit]) -> list[tuple[UUID, float]]:
    """Collapse duplicate chunk IDs within a single retrieval branch, keeping first occurrence."""
    seen: set[UUID] = set()
    unique: list[tuple[UUID, float]] = []
    for hit in hits:
        cid = UUID(str(hit.chunk_id))
        if cid in seen:
            continue
        seen.add(cid)
        unique.append((cid, float(hit.score)))
    return unique


def reciprocal_rank_fusion(
    dense_hits: list[Hit],
    bm25_hits: list[Hit],
    *,
    k: int = 60,
    top_k: int = 40,
) -> list[FusedHitDTO]:
    """Fuse dense vector and BM25 lexical candidate lists with Reciprocal Rank Fusion.

    Formula per candidate ``d`` across lists where it appears at 1-based rank ``r``:
    ``score(d) = sum(1.0 / (k + r))``.

    Each list is deduplicated before ranking so repeated chunk IDs inside one branch
    cannot inflate the fused score. Tie-breaking is deterministic by best branch
    rank then canonical UUID string.
    """
    if k < 1:
        msg = "RRF k parameter must be >= 1"
        raise ValueError(msg)
    if top_k <= 0:
        return []

    accumulators: dict[UUID, _RrfAccumulator] = {}

    for rank, (cid, raw_score) in enumerate(_dedupe_ranked_hits(dense_hits), start=1):
        acc = accumulators.setdefault(cid, _RrfAccumulator())
        acc.rrf_score += 1.0 / (k + rank)
        acc.dense_rank = rank
        acc.dense_score = raw_score

    for rank, (cid, raw_score) in enumerate(_dedupe_ranked_hits(bm25_hits), start=1):
        acc = accumulators.setdefault(cid, _RrfAccumulator())
        acc.rrf_score += 1.0 / (k + rank)
        acc.bm25_rank = rank
        acc.bm25_score = raw_score

    def _sort_key(item: tuple[UUID, _RrfAccumulator]) -> tuple[float, int, str]:
        cid, acc = item
        ranks = [r for r in (acc.dense_rank, acc.bm25_rank) if r is not None]
        best_rank = min(ranks) if ranks else 1_000_000_000
        return (-acc.rrf_score, best_rank, str(cid))

    ranked = sorted(accumulators.items(), key=_sort_key)[:top_k]
    return [
        FusedHitDTO(
            chunk_id=cid,
            rrf_score=acc.rrf_score,
            dense_rank=acc.dense_rank,
            dense_score=acc.dense_score,
            bm25_rank=acc.bm25_rank,
            bm25_score=acc.bm25_score,
        )
        for cid, acc in ranked
    ]
