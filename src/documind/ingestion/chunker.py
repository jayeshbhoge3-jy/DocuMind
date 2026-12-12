"""Deterministic, versioned text chunking per page or heading section."""

from __future__ import annotations

import hashlib
from uuid import NAMESPACE_URL, UUID, uuid5

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

from documind.domain.models import ChunkDraft, ExtractedSection


def make_chunker_version(chunk_size: int, chunk_overlap: int) -> str:
    """Return canonical chunker version string (e.g. rc-512-64-v1)."""
    return f"rc-{chunk_size}-{chunk_overlap}-v1"


def chunk_sections(
    document_id: UUID,
    workspace_id: UUID,
    sections: list[ExtractedSection],
    *,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> list[ChunkDraft]:
    """Split extracted sections into deterministic, bounded-token chunks.

    Never crosses PDF page or DOCX heading section boundaries (PRD §5.3).
    """
    encoding = tiktoken.get_encoding("cl100k_base")
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    version = make_chunker_version(chunk_size, chunk_overlap)

    chunks: list[ChunkDraft] = []
    chunk_index = 0
    for section in sections:
        if not section.text.strip():
            continue
        pieces = splitter.split_text(section.text)
        for piece in pieces:
            cleaned = piece.strip()
            if not cleaned:
                continue
            token_count = len(encoding.encode(cleaned))
            content_hash = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
            chunk_id = uuid5(NAMESPACE_URL, f"{document_id}:{version}:{chunk_index}")
            chunks.append(
                ChunkDraft(
                    id=chunk_id,
                    document_id=document_id,
                    workspace_id=workspace_id,
                    chunk_index=chunk_index,
                    content=cleaned,
                    page=section.page,
                    heading=section.heading,
                    token_count=token_count,
                    content_hash=content_hash,
                    chunker_version=version,
                    embedding_model="pending",
                )
            )
            chunk_index += 1

    return chunks
