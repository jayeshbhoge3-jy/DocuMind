"""Unit tests for deterministic, boundary-respecting versioned chunking."""

from __future__ import annotations

from uuid import uuid4

from documind.domain.models import ExtractedSection
from documind.ingestion.chunker import chunk_sections


def test_chunk_sections_is_deterministic_and_respects_boundaries() -> None:
    doc_id = uuid4()
    ws_id = uuid4()
    long_p1 = " ".join(f"alpha{i}" for i in range(650))
    long_p2 = " ".join(f"beta{i}" for i in range(200))

    sections = [
        ExtractedSection(text=long_p1, page=1),
        ExtractedSection(text=long_p2, page=2),
    ]

    c1 = chunk_sections(doc_id, ws_id, sections, chunk_size=512, chunk_overlap=64)
    c2 = chunk_sections(doc_id, ws_id, sections, chunk_size=512, chunk_overlap=64)

    assert c1 == c2
    assert len(c1) >= 3
    assert all(chunk.chunker_version == "rc-512-64-v1" for chunk in c1)
    assert all(chunk.embedding_model == "pending" for chunk in c1)
    assert all(chunk.token_count <= 512 for chunk in c1)
    assert [c.chunk_index for c in c1] == list(range(len(c1)))

    # Page 1 chunks never contain page 2 text and vice versa
    page1_chunks = [c for c in c1 if c.page == 1]
    page2_chunks = [c for c in c1 if c.page == 2]
    assert len(page1_chunks) >= 2
    assert len(page2_chunks) >= 1
    assert all("beta0" not in c.content for c in page1_chunks)
    assert all("alpha0" not in c.content for c in page2_chunks)
