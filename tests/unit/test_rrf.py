"""Unit tests for deterministic Reciprocal Rank Fusion (PRD §6.1)."""

from __future__ import annotations

from uuid import UUID

import pytest

from documind.domain.ports import Hit
from documind.retrieval.rrf import reciprocal_rank_fusion

C1 = UUID("00000000-0000-0000-0000-000000000001")
C2 = UUID("00000000-0000-0000-0000-000000000002")
C3 = UUID("00000000-0000-0000-0000-000000000003")
C4 = UUID("00000000-0000-0000-0000-000000000004")


def test_rrf_hand_computed_scores_and_dual_branch_boost() -> None:
    dense_hits = [
        Hit(chunk_id=str(C1), score=0.95),
        Hit(chunk_id=str(C2), score=0.80),
    ]
    bm25_hits = [
        Hit(chunk_id=str(C3), score=14.0),
        Hit(chunk_id=str(C2), score=9.5),
    ]

    fused = reciprocal_rank_fusion(dense_hits, bm25_hits, k=60, top_k=40)

    # C2 appears at rank 2 in both lists -> 2 / 62; C1 and C3 appear at rank 1 once -> 1 / 61
    assert [hit.chunk_id for hit in fused] == [C2, C1, C3]

    by_id = {hit.chunk_id: hit for hit in fused}
    assert by_id[C2].rrf_score == pytest.approx((1.0 / 62.0) + (1.0 / 62.0))
    assert by_id[C2].dense_rank == 2
    assert by_id[C2].dense_score == 0.80
    assert by_id[C2].bm25_rank == 2
    assert by_id[C2].bm25_score == 9.5

    assert by_id[C1].rrf_score == pytest.approx(1.0 / 61.0)
    assert by_id[C1].dense_rank == 1
    assert by_id[C1].bm25_rank is None

    assert by_id[C3].rrf_score == pytest.approx(1.0 / 61.0)
    assert by_id[C3].bm25_rank == 1
    assert by_id[C3].dense_rank is None


def test_rrf_deduplicates_repeated_candidates_within_a_branch() -> None:
    dense_hits = [
        Hit(chunk_id=str(C1), score=0.99),
        Hit(chunk_id=str(C1), score=0.88),
        Hit(chunk_id=str(C1), score=0.77),
        Hit(chunk_id=str(C2), score=0.66),
    ]
    bm25_hits = [
        Hit(chunk_id=str(C2), score=5.0),
        Hit(chunk_id=str(C2), score=4.0),
    ]

    fused = reciprocal_rank_fusion(dense_hits, bm25_hits, k=60, top_k=40)
    assert len(fused) == 2

    by_id = {hit.chunk_id: hit for hit in fused}
    # C1 cannot triple-dip dense score; C2 has rank 2 in dense (after dedup) + rank 1 in bm25
    assert by_id[C1].rrf_score == pytest.approx(1.0 / 61.0)
    assert by_id[C1].dense_rank == 1
    assert by_id[C1].dense_score == 0.99

    assert by_id[C2].rrf_score == pytest.approx((1.0 / 62.0) + (1.0 / 61.0))
    assert by_id[C2].dense_rank == 2
    assert by_id[C2].bm25_rank == 1


def test_rrf_tie_break_is_deterministic() -> None:
    dense_hits = [
        Hit(chunk_id=str(C4), score=0.9),
        Hit(chunk_id=str(C1), score=0.8),
    ]
    bm25_hits = [
        Hit(chunk_id=str(C1), score=10.0),
        Hit(chunk_id=str(C4), score=9.0),
    ]
    # Exact tie on RRF score (1/61 + 1/62) and best_rank (1) -> broken by UUID string
    fused = reciprocal_rank_fusion(dense_hits, bm25_hits, k=60, top_k=40)
    assert [hit.chunk_id for hit in fused] == [C1, C4]


def test_rrf_top_k_slicing_and_validation() -> None:
    dense = [Hit(chunk_id=str(UUID(int=i + 1)), score=100.0 - i) for i in range(60)]
    fused = reciprocal_rank_fusion(dense, [], k=60, top_k=40)
    assert len(fused) == 40
    assert fused[0].chunk_id == UUID(int=1)
    assert fused[-1].chunk_id == UUID(int=40)

    assert reciprocal_rank_fusion([], [], k=60, top_k=40) == []
    assert reciprocal_rank_fusion(dense, [], k=60, top_k=0) == []

    with pytest.raises(ValueError, match="k"):
        reciprocal_rank_fusion(dense, [], k=0, top_k=40)
