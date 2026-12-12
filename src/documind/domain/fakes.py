"""Fake/deterministic implementations of domain ports for offline testing.

These produce predictable outputs without network calls, making tests
free and stable (PRD §14.4). Used in unit and integration tests.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import re
import time
from collections.abc import AsyncIterator
from typing import Any

from documind.core.errors import ServiceUnavailableError
from documind.domain.models import LLMCompletionDTO, LLMStreamChunkDTO, LLMUsageDTO
from documind.domain.ports import Hit, Passage, VectorItem


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"Vector dimension mismatch: {len(a)} != {len(b)}")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class FakeEmbedder:
    """Deterministic L2-normalized embedder that produces hash-based vectors."""

    def __init__(self, *, model: str = "fake-embedder-v1", dim: int = 8) -> None:
        self.model = model
        self.dim = dim

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate deterministic non-zero unit vectors from SHA-256 expansion."""
        result: list[list[float]] = []
        for text in texts:
            raw: list[float] = []
            counter = 0
            while len(raw) < self.dim:
                digest = hashlib.sha256(f"{counter}:{text}".encode()).digest()
                raw.extend((b / 127.5) - 1.0 for b in digest)
                counter += 1
            vec = raw[: self.dim]
            norm = math.sqrt(sum(x * x for x in vec))
            if norm == 0.0:
                vec[0] = 1.0
                norm = 1.0
            result.append([x / norm for x in vec])
        return result


class FakeLLM:
    """Deterministic offline LLM with configurable responses, usage, and call tracking."""

    _default_response: str = "Based on the provided context, the answer is as follows [1]."

    def __init__(
        self,
        response: str | None = None,
        *,
        responses: list[str] | None = None,
        usage: tuple[int | None, int | None, int | None] | None = None,
        chunk_delay_seconds: float = 0.0,
        fail_after_chunks: int | None = None,
        emit_separate_usage_chunk: bool = True,
    ) -> None:
        if responses is not None and not responses:
            raise ValueError("responses must not be empty when provided")
        if chunk_delay_seconds < 0.0:
            raise ValueError("chunk_delay_seconds must be >= 0.0")
        self._response = response or self._default_response
        self._responses = list(responses) if responses is not None else None
        self.has_custom_responses: bool = (response is not None) or (responses is not None)
        self._usage = usage
        self._chunk_delay_seconds = chunk_delay_seconds
        self._fail_after_chunks = fail_after_chunks
        self._emit_separate_usage_chunk = emit_separate_usage_chunk
        self.call_count: int = 0
        self.calls: list[dict[str, Any]] = []

    def _next_response(self) -> str:
        if self._responses is None:
            return self._response
        idx = min(self.call_count - 1, len(self._responses) - 1)
        return self._responses[max(0, idx)]

    def _resolve_usage(self, messages: list[dict[str, str]], content: str) -> LLMUsageDTO:
        if self._usage is not None:
            p, c, t = self._usage
            return LLMUsageDTO(prompt_tokens=p, completion_tokens=c, total_tokens=t)
        prompt_tokens = (
            sum(max(1, len(m.get("content", "").encode("utf-8")) // 4) + 4 for m in messages) + 8
        )
        completion_tokens = max(1, len(content.encode("utf-8")) // 4 + 1)
        return LLMUsageDTO(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )

    async def stream(
        self, messages: list[dict[str, str]], *, model: str = "fake"
    ) -> AsyncIterator[str]:
        """Yield response tokens one word at a time."""
        self.call_count += 1
        self.calls.append(
            {
                "messages": [dict(m) for m in messages],
                "model": model,
                "timeout": None,
                "max_tokens": None,
            }
        )
        text = self._next_response()
        for word in text.split():
            yield word + " "

    async def stream_with_usage(
        self,
        messages: list[dict[str, str]],
        *,
        model: str = "fake",
        timeout: float = 20.0,
        max_tokens: int | None = None,
        idle_timeout: float | None = None,
    ) -> AsyncIterator[LLMStreamChunkDTO]:
        """Stream response deltas with optional simulated timing, failures, and usage."""
        if timeout <= 0.0:
            raise ServiceUnavailableError(
                "LLM execution window exhausted prior to provider call.",
                code="LLM_UNAVAILABLE",
            )
        if max_tokens is not None and max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        if idle_timeout is not None and idle_timeout <= 0.0:
            raise ValueError("idle_timeout must be > 0.0")

        self.call_count += 1
        self.calls.append(
            {
                "messages": [dict(m) for m in messages],
                "model": model,
                "timeout": timeout,
                "max_tokens": max_tokens,
                "idle_timeout": idle_timeout,
            }
        )
        content = self._next_response()
        chunks = re.findall(r"\S+\s*|\s+", content) or [""]
        usage = self._resolve_usage(messages, content)
        start = time.monotonic()

        for idx, chunk_text in enumerate(chunks):
            if self._chunk_delay_seconds > 0.0:
                if idle_timeout is not None and self._chunk_delay_seconds > idle_timeout:
                    await asyncio.sleep(idle_timeout)
                    raise ServiceUnavailableError(
                        "LLM stream idle timeout exceeded.",
                        code="LLM_UNAVAILABLE",
                    )
                remaining = timeout - (time.monotonic() - start)
                if self._chunk_delay_seconds > remaining:
                    if remaining > 0.0:
                        await asyncio.sleep(remaining)
                    raise ServiceUnavailableError(
                        "LLM stream total timeout exceeded.",
                        code="LLM_UNAVAILABLE",
                    )
                await asyncio.sleep(self._chunk_delay_seconds)
            if self._fail_after_chunks is not None and idx >= self._fail_after_chunks:
                raise ServiceUnavailableError(
                    "Simulated fake LLM stream failure.",
                    code="LLM_UNAVAILABLE",
                )
            is_last = idx == len(chunks) - 1
            if is_last and not self._emit_separate_usage_chunk:
                yield LLMStreamChunkDTO(
                    delta=chunk_text,
                    usage=usage,
                    finish_reason="stop",
                    model=model,
                )
            else:
                yield LLMStreamChunkDTO(
                    delta=chunk_text,
                    usage=None,
                    finish_reason=None,
                    model=model,
                )

        if self._emit_separate_usage_chunk:
            yield LLMStreamChunkDTO(
                delta="",
                usage=usage,
                finish_reason="stop",
                model=model,
            )

    async def complete_with_usage(
        self,
        messages: list[dict[str, str]],
        *,
        model: str = "fake",
        timeout: float = 10.0,
        max_tokens: int | None = None,
    ) -> LLMCompletionDTO:
        """Return deterministic completion text and optional token usage metrics."""
        self.call_count += 1
        self.calls.append(
            {
                "messages": [dict(m) for m in messages],
                "model": model,
                "timeout": timeout,
                "max_tokens": max_tokens,
            }
        )
        content = self._next_response()
        return LLMCompletionDTO(
            content=content,
            usage=self._resolve_usage(messages, content),
            model=model,
            finish_reason="stop",
        )

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str = "fake",
        timeout: float = 10.0,
        max_tokens: int | None = None,
    ) -> str:
        """Return the full canned response text."""
        completion = await self.complete_with_usage(
            messages,
            model=model,
            timeout=timeout,
            max_tokens=max_tokens,
        )
        return completion.content


class FakeVectorStore:
    """In-memory vector store with idempotent upsert, collection scoping, and cosine search."""

    def __init__(self) -> None:
        # collection_name -> {chunk_id: item_dict}
        self._collections: dict[str, dict[str, dict[str, Any]]] = {}

    @staticmethod
    def _col_key(workspace_id: str, collection_name: str | None) -> str:
        return collection_name or f"ws_{workspace_id.replace('-', '')}_default"

    async def upsert(
        self,
        workspace_id: str,
        items: list[VectorItem],
        *,
        collection_name: str | None = None,
        expected_dim: int | None = None,
        embedding_model: str | None = None,
    ) -> None:
        col = self._collections.setdefault(self._col_key(workspace_id, collection_name), {})
        for item in items:
            if expected_dim is not None and len(item.embedding) != expected_dim:
                raise ValueError(
                    f"Vector dimension {len(item.embedding)} != expected {expected_dim}"
                )
            metadata = dict(item.metadata)
            metadata.setdefault("workspace_id", workspace_id)
            col[item.id] = {
                "id": item.id,
                "embedding": list(item.embedding),
                "metadata": metadata,
            }

    async def query(
        self,
        workspace_id: str,
        vector: list[float],
        top_k: int,
        *,
        collection_name: str | None = None,
    ) -> list[Hit]:
        col = self._collections.get(self._col_key(workspace_id, collection_name), {})
        scored: list[Hit] = []
        for item in col.values():
            if str(item["metadata"].get("workspace_id", workspace_id)) != str(workspace_id):
                continue
            score = _cosine_similarity(vector, item["embedding"])
            scored.append(Hit(chunk_id=item["id"], score=score))
        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:top_k]

    async def delete(
        self,
        workspace_id: str,
        chunk_ids: list[str],
        *,
        collection_name: str | None = None,
    ) -> None:
        col = self._collections.get(self._col_key(workspace_id, collection_name))
        if not col:
            return
        for cid in chunk_ids:
            col.pop(cid, None)

    async def delete_document_vectors(
        self,
        workspace_id: str,
        document_id: str,
        *,
        collection_name: str | None = None,
    ) -> None:
        targets = (
            [self._col_key(workspace_id, collection_name)]
            if collection_name is not None
            else await self.list_workspace_collections(workspace_id)
        )
        for col_name in targets:
            col = self._collections.get(col_name)
            if not col:
                continue
            to_delete = [
                cid
                for cid, item in col.items()
                if str(item["metadata"].get("document_id")) == str(document_id)
            ]
            for cid in to_delete:
                col.pop(cid, None)

    async def count(self, workspace_id: str, *, collection_name: str | None = None) -> int:
        return len(self._collections.get(self._col_key(workspace_id, collection_name), {}))

    async def list_ids(self, workspace_id: str, *, collection_name: str | None = None) -> set[str]:
        return set(self._collections.get(self._col_key(workspace_id, collection_name), {}).keys())

    async def delete_collection(self, collection_name: str) -> None:
        self._collections.pop(collection_name, None)

    async def list_workspace_collections(self, workspace_id: str) -> list[str]:
        ws_hex = workspace_id.replace("-", "")
        return [
            name
            for name in sorted(self._collections)
            if name.startswith(f"ws_{ws_hex}_") or name.startswith(f"ws_{workspace_id}_")
        ]


class FakeReranker:
    """Deterministic reranker supporting fixed order, seeded scores, or lexical overlap."""

    def __init__(
        self,
        *,
        scores: dict[str, float] | None = None,
        lexical_overlap: bool = False,
    ) -> None:
        self._scores = dict(scores) if scores is not None else None
        self._lexical_overlap = lexical_overlap

    async def rerank(self, query: str, passages: list[Passage], top_n: int) -> list[Passage]:
        """Deduplicate passages and score deterministically, returning top_n."""
        if top_n <= 0 or not passages:
            return []

        deduped: list[Passage] = []
        seen: set[str] = set()
        for passage in passages:
            if passage.chunk_id in seen:
                continue
            seen.add(passage.chunk_id)
            deduped.append(passage)

        if self._scores is not None:
            ranked_items = [
                (
                    i,
                    Passage(
                        chunk_id=p.chunk_id,
                        text=p.text,
                        score=self._scores.get(p.chunk_id, 0.0),
                        metadata=p.metadata,
                    ),
                )
                for i, p in enumerate(deduped)
            ]
            ranked_items.sort(key=lambda item: (-item[1].score, item[0]))
            return [item[1] for item in ranked_items[:top_n]]

        if self._lexical_overlap:
            terms = [t.lower() for t in query.split() if t.strip()]
            scored_overlap: list[tuple[int, Passage]] = []
            for i, p in enumerate(deduped):
                lowered = p.text.lower()
                raw = float(sum(lowered.count(term) for term in terms)) if terms else 0.0
                scored_overlap.append(
                    (
                        i,
                        Passage(
                            chunk_id=p.chunk_id,
                            text=p.text,
                            score=raw,
                            metadata=p.metadata,
                        ),
                    )
                )
            scored_overlap.sort(key=lambda item: (-item[1].score, item[0]))
            return [item[1] for item in scored_overlap[:top_n]]

        return [
            Passage(
                chunk_id=p.chunk_id,
                text=p.text,
                score=1.0 - (i * 0.1),
                metadata=p.metadata,
            )
            for i, p in enumerate(deduped[:top_n])
        ]


class FakeObjectStore:
    """In-memory ObjectStore for offline unit and service tests."""

    def __init__(self) -> None:
        self._objects: dict[str, tuple[bytes, str]] = {}

    async def ensure_bucket(self) -> None:
        return None

    async def put(self, key: str, data: bytes, content_type: str) -> None:
        self._objects[key] = (data, content_type)

    async def get(self, key: str) -> bytes:
        if key not in self._objects:
            raise FileNotFoundError(f"Object not found: {key}")
        return self._objects[key][0]

    async def signed_url(self, key: str, ttl_seconds: int, *, filename: str | None = None) -> str:
        disp = filename or "download"
        return f"https://fake-s3.local/{key}?ttl={ttl_seconds}&attachment={disp}"

    async def delete(self, key: str) -> None:
        self._objects.pop(key, None)


class FakeLexicalIndex:
    """In-memory workspace-isolated lexical index for offline unit/service tests."""

    def __init__(self) -> None:
        # workspace_id -> {chunk_id: content}
        self._docs: dict[str, dict[str, str]] = {}

    def seed(self, workspace_id: str, chunks: dict[str, str]) -> None:
        """Populate offline chunks for a workspace."""
        self._docs[str(workspace_id)] = dict(chunks)

    async def search(self, workspace_id: str, query: str, top_k: int) -> list[Hit]:
        terms = [t.lower() for t in query.split() if t.strip()]
        if not terms or top_k <= 0:
            return []
        entries = self._docs.get(str(workspace_id), {})
        scored: list[Hit] = []
        for cid, content in entries.items():
            lowered = content.lower()
            matches = sum(lowered.count(term) for term in terms)
            if matches > 0:
                scored.append(Hit(chunk_id=cid, score=float(matches)))
        scored.sort(key=lambda h: (-h.score, h.chunk_id))
        return scored[:top_k]

    async def invalidate(self, workspace_id: str) -> None:
        self._docs.pop(str(workspace_id), None)
