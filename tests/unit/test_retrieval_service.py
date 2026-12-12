"""Unit tests for RetrievalService orchestration, threshold gating, security, and degradation."""

from __future__ import annotations

from uuid import UUID

import pytest

from documind.domain.fakes import FakeLLM, FakeReranker
from documind.domain.models import HybridSearchHitDTO, HybridSearchResultDTO, VerifiedChunkDTO
from documind.domain.ports import Passage
from documind.rag.graph import build_rag_graph
from documind.rag.prompts import NO_EVIDENCE_TEXT
from documind.rag.state import RagState
from documind.retrieval.reranker import RerankerTimeoutError
from documind.services.retrieval_service import RetrievalService, format_rerank_passage_text

WS_A = UUID("11111111-1111-1111-1111-111111111111")
DOC_1 = UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")


def _hit(idx: int, content: str, *, rrf_score: float = 0.03) -> HybridSearchHitDTO:
    return HybridSearchHitDTO(
        chunk=VerifiedChunkDTO(
            id=UUID(int=idx),
            document_id=DOC_1,
            workspace_id=WS_A,
            chunk_index=idx,
            content=content,
            page=idx + 1,
            heading=f"Heading {idx}",
            filename="handbook.pdf",
            source_url=None,
            token_count=10,
            chunker_version="rc-512-64-v1",
        ),
        rrf_score=rrf_score,
        dense_rank=idx + 1,
        dense_score=0.9 - (idx * 0.05),
        bm25_rank=idx + 1,
        bm25_score=10.0 - idx,
    )


class _StubHybridRetriever:
    def __init__(self, result: HybridSearchResultDTO) -> None:
        self.result = result
        self.calls: list[tuple[UUID, str, int | None]] = []

    async def retrieve(
        self, *, workspace_id: UUID, query: str, top_k: int | None = None
    ) -> HybridSearchResultDTO:
        self.calls.append((workspace_id, query, top_k))
        return self.result


async def test_retrieval_service_reranks_drops_forged_ids_and_prepares_context() -> None:
    hits = [_hit(1, "irrelevant"), _hit(2, "exact policy match"), _hit(3, "supporting context")]
    stub = _StubHybridRetriever(
        HybridSearchResultDTO(
            hits=hits,
            degraded_branches=[],
            dense_candidates=3,
            bm25_candidates=2,
            fused_candidates=3,
            latency_ms=12.0,
        )
    )

    class _AdversarialReranker:
        async def rerank(self, query: str, passages: list[Passage], top_n: int) -> list[Passage]:
            by_id = {p.chunk_id: p for p in passages}
            forged = Passage(chunk_id=str(UUID(int=999)), text="forged tenant chunk", score=99.0)
            dup = Passage(chunk_id=str(UUID(int=2)), text="dup", score=4.0)
            return [
                forged,
                Passage(chunk_id=str(UUID(int=2)), text=by_id[str(UUID(int=2))].text, score=5.2),
                dup,
                Passage(chunk_id=str(UUID(int=3)), text=by_id[str(UUID(int=3))].text, score=1.4),
                Passage(chunk_id=str(UUID(int=1)), text=by_id[str(UUID(int=1))].text, score=-2.0),
            ]

    svc = RetrievalService(
        hybrid_retriever=stub,  # type: ignore[arg-type]
        reranker=_AdversarialReranker(),
        reranker_model_name="Xenova/ms-marco-MiniLM-L-6-v2",
        rerank_in=30,
        context_k=2,
        rerank_min_score=None,
    )

    res = await svc.retrieve_and_rerank(workspace_id=WS_A, query="exact policy", rerank=True)
    assert res.reranked is True
    assert res.degraded_branches == []
    # Forged ID 999 & duplicate ID 2 rejected; limited cleanly to context_k=2
    assert [h.chunk.id for h in res.hits] == [UUID(int=2), UUID(int=3)]
    assert res.hits[0].rerank_score == 5.2
    assert res.hits[0].rerank_rank == 1
    assert res.hits[0].chunk.filename == "handbook.pdf"
    assert [cp.citation_index for cp in res.context_passages] == [1, 2]
    assert res.context_passages[0].chunk_id == UUID(int=2)
    assert res.has_relevant_evidence is True


async def test_retrieval_service_separates_ranking_from_server_threshold_gate() -> None:
    hits = [_hit(1, "below threshold candidate")]
    stub = _StubHybridRetriever(
        HybridSearchResultDTO(
            hits=hits,
            degraded_branches=[],
            dense_candidates=1,
            bm25_candidates=1,
            fused_candidates=1,
            latency_ms=5.0,
        )
    )
    reranker = FakeReranker(scores={str(UUID(int=1)): -3.5})

    svc = RetrievalService(
        hybrid_retriever=stub,  # type: ignore[arg-type]
        reranker=reranker,
        reranker_model_name="Xenova/ms-marco-MiniLM-L-6-v2",
        rerank_min_score=0.0,
    )

    # Ranking still returns scored items when apply_min_score=False, while signaling low evidence
    res = await svc.retrieve_and_rerank(
        workspace_id=WS_A, query="unknown query", rerank=True, apply_min_score=False
    )
    assert len(res.hits) == 1
    assert res.hits[0].rerank_score == -3.5
    assert res.hits[0].passed_min_score is False
    assert res.has_relevant_evidence is False

    # Strict gate filters insufficient hits when apply_min_score=True
    filtered = await svc.retrieve_and_rerank(
        workspace_id=WS_A, query="unknown query", rerank=True, apply_min_score=True
    )
    assert filtered.hits == []
    assert filtered.context_passages == []
    assert filtered.has_relevant_evidence is False


async def test_retrieval_service_degrades_to_rrf_on_timeout_and_preserves_unreranked() -> None:
    hits = [_hit(1, "first rrf", rrf_score=0.04), _hit(2, "second rrf", rrf_score=0.02)]
    stub = _StubHybridRetriever(
        HybridSearchResultDTO(
            hits=hits,
            degraded_branches=[],
            dense_candidates=2,
            bm25_candidates=2,
            fused_candidates=2,
            latency_ms=9.0,
        )
    )

    class _TimingOutReranker:
        state = "loading"

        async def rerank(self, query: str, passages: list[Passage], top_n: int) -> list[Passage]:
            raise RerankerTimeoutError("timed out")

    svc = RetrievalService(
        hybrid_retriever=stub,  # type: ignore[arg-type]
        reranker=_TimingOutReranker(),
        reranker_model_name="Xenova/ms-marco-MiniLM-L-6-v2",
        context_k=8,
    )

    degraded = await svc.retrieve_and_rerank(workspace_id=WS_A, query="rrf query", rerank=True)
    assert degraded.reranked is False
    assert degraded.degraded_branches == ["reranker"]
    assert degraded.reranker_state == "loading"
    assert [h.chunk.id for h in degraded.hits] == [UUID(int=1), UUID(int=2)]
    assert degraded.hits[0].rerank_score is None
    assert len(degraded.context_passages) == 2

    # Unreranked (rerank=False) bypasses reranker cleanly
    unreranked = await svc.retrieve_and_rerank(workspace_id=WS_A, query="rrf query", rerank=False)
    assert unreranked.reranked is False
    assert unreranked.degraded_branches == []
    assert unreranked.reranker_model == ""


@pytest.mark.parametrize("empty_hits", [[]])
async def test_retrieval_service_skips_reranker_when_no_candidates(
    empty_hits: list[HybridSearchHitDTO],
) -> None:
    called = False

    class _SpyReranker:
        async def rerank(self, query: str, passages: list[Passage], top_n: int) -> list[Passage]:
            nonlocal called
            called = True
            return []

    stub = _StubHybridRetriever(
        HybridSearchResultDTO(
            hits=empty_hits,
            degraded_branches=[],
            dense_candidates=0,
            bm25_candidates=0,
            fused_candidates=0,
            latency_ms=2.0,
        )
    )
    svc = RetrievalService(
        hybrid_retriever=stub,  # type: ignore[arg-type]
        reranker=_SpyReranker(),
        reranker_model_name="Xenova/ms-marco-MiniLM-L-6-v2",
    )
    res = await svc.retrieve_and_rerank(workspace_id=WS_A, query="no match", rerank=True)
    assert called is False
    assert res.hits == []
    assert res.has_relevant_evidence is False


async def test_rerank_metadata_enrichment_and_unset_threshold_evidence_safeguards() -> None:
    hit_summary = _hit(
        1,
        "The Client Dashboard System tracks client tasks, billing, and communication.",
    )
    hit_other = HybridSearchHitDTO(
        chunk=VerifiedChunkDTO(
            id=UUID(int=2),
            document_id=UUID("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"),
            workspace_id=WS_A,
            chunk_index=0,
            content="Office kitchen maintenance schedule on Fridays.",
            page=1,
            heading=None,
            filename="office-notes.pdf",
            source_url=None,
            token_count=9,
            chunker_version="rc-512-64-v1",
        ),
        rrf_score=0.02,
        dense_rank=2,
        dense_score=0.4,
        bm25_rank=2,
        bm25_score=1.0,
    )
    # Also verify filename/heading formatting omits absent metadata cleanly
    assert "Document: handbook.pdf" in format_rerank_passage_text(hit_summary.chunk)
    assert "Section: Heading 1" in format_rerank_passage_text(hit_summary.chunk)
    assert format_rerank_passage_text(hit_other.chunk).startswith("Document: office-notes.pdf\n\n")
    assert "Section:" not in format_rerank_passage_text(hit_other.chunk)

    seen_rerank_inputs: list[tuple[str, str]] = []

    class _RecordingReranker:
        async def rerank(self, query: str, passages: list[Passage], top_n: int) -> list[Passage]:
            seen_rerank_inputs.extend((p.chunk_id, p.text) for p in passages)
            # Return negative raw logit (-5.98) for broad summary / filename query
            return [
                Passage(chunk_id=str(hit_summary.chunk.id), text=passages[0].text, score=-5.98),
                Passage(chunk_id=str(hit_other.chunk.id), text=passages[1].text, score=-8.40),
            ][:top_n]

    stub = _StubHybridRetriever(
        HybridSearchResultDTO(
            hits=[hit_summary, hit_other],
            degraded_branches=[],
            dense_candidates=2,
            bm25_candidates=2,
            fused_candidates=2,
            latency_ms=6.0,
        )
    )

    # 1. With RERANK_MIN_SCORE=0.1, negative raw logits are rejected
    strict_svc = RetrievalService(
        hybrid_retriever=stub,  # type: ignore[arg-type]
        reranker=_RecordingReranker(),
        reranker_model_name="Xenova/ms-marco-MiniLM-L-6-v2",
        rerank_min_score=0.1,
    )
    rejected = await strict_svc.retrieve_and_rerank(
        workspace_id=WS_A,
        query="what this report is about",
        rerank=True,
        apply_min_score=True,
    )
    assert rejected.hits == []
    assert rejected.has_relevant_evidence is False
    assert rejected.top_rerank_score == -5.98
    assert rejected.rerank_min_score == 0.1

    # 2. With RERANK_MIN_SCORE=None (unset), negative raw logits are kept in sorted order
    #    while preserving exact original chunk.content and citations
    seen_rerank_inputs.clear()
    unset_svc = RetrievalService(
        hybrid_retriever=stub,  # type: ignore[arg-type]
        reranker=_RecordingReranker(),
        reranker_model_name="Xenova/ms-marco-MiniLM-L-6-v2",
        rerank_min_score=None,
    )
    kept = await unset_svc.retrieve_and_rerank(
        workspace_id=WS_A,
        query="what is handbook.pdf about?",
        rerank=True,
        apply_min_score=True,
    )
    assert len(seen_rerank_inputs) == 2
    assert seen_rerank_inputs[0][1].startswith("Document: handbook.pdf\nSection: Heading 1\n\n")
    assert len(kept.hits) == 2
    assert kept.hits[0].rerank_score == -5.98
    assert kept.hits[0].chunk.content == hit_summary.chunk.content
    assert kept.context_passages[0].content == hit_summary.chunk.content
    assert kept.context_passages[0].filename == "handbook.pdf"
    assert kept.has_relevant_evidence is True

    # 3. Irrelevant authorized chunk with RERANK_MIN_SCORE=None STILL fails safely when LLM
    #    refuses or omits valid citations -> NO_EVIDENCE_TEXT + insufficient_evidence=True
    irrelevant_stub = _StubHybridRetriever(
        HybridSearchResultDTO(
            hits=[hit_other],
            degraded_branches=[],
            dense_candidates=1,
            bm25_candidates=1,
            fused_candidates=1,
            latency_ms=4.0,
        )
    )
    irrel_svc = RetrievalService(
        hybrid_retriever=irrelevant_stub,  # type: ignore[arg-type]
        reranker=FakeReranker(scores={str(hit_other.chunk.id): -7.5}),
        reranker_model_name="Xenova/ms-marco-MiniLM-L-6-v2",
        rerank_min_score=None,
    )
    graph_uncited = build_rag_graph(
        retrieval_service=irrel_svc,
        llm=FakeLLM("The submarine cafeteria opens at noon."),
    )
    uncited_state: RagState = {
        "workspace_id": WS_A,
        "user_id": UUID(int=1),
        "question": "When does the submarine cafeteria open?",
        "history": [],
        "strict_citations": True,
        "model": "fake",
        "timeout_seconds": 10.0,
    }
    out = await graph_uncited.ainvoke(uncited_state)
    assert out["answer"] == NO_EVIDENCE_TEXT
    assert out["insufficient_evidence"] is True
    assert out["citations"] == []
    assert "answer_lacks_valid_citations" in out["warnings"]
