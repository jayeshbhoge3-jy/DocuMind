"""Pure context assembly helper preparing verified hits for Phase 6 generation."""

from __future__ import annotations

from documind.domain.models import ContextPassageDTO, RerankedHitDTO


def prepare_evidence_context(
    hits: list[RerankedHitDTO],
    *,
    context_k: int = 8,
    max_chars: int = 16_000,
) -> list[ContextPassageDTO]:
    """Select top-k verified passages within a bounded character budget for citation formatting.

    Preserves chunk/document IDs and full source provenance verbatim.
    """
    if context_k <= 0 or max_chars <= 0 or not hits:
        return []

    selected: list[ContextPassageDTO] = []
    used_chars = 0

    for hit in hits[:context_k]:
        content = hit.chunk.content
        remaining = max_chars - used_chars
        if remaining <= 0:
            break

        if len(content) > remaining:
            if selected:
                break
            content = content[:remaining]

        score = float(hit.rerank_score if hit.rerank_score is not None else hit.rrf_score)
        selected.append(
            ContextPassageDTO(
                citation_index=len(selected) + 1,
                chunk_id=hit.chunk.id,
                document_id=hit.chunk.document_id,
                workspace_id=hit.chunk.workspace_id,
                filename=hit.chunk.filename,
                source_url=hit.chunk.source_url,
                page=hit.chunk.page,
                heading=hit.chunk.heading,
                content=content,
                token_count=hit.chunk.token_count,
                score=score,
            )
        )
        used_chars += len(content)

    return selected
