"""Domain interface protocols (ports).

These define the contracts that adapters must implement.
Nothing in this module imports a framework or vendor library.
See PRD §14.3 for the full interface specification.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from documind.domain.models import LLMCompletionDTO, LLMStreamChunkDTO

# ---------------------------------------------------------------------------
# Value objects shared across ports
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VectorItem:
    """A chunk ready for vector storage."""

    id: str
    embedding: list[float]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class Hit:
    """A retrieval result from vector or lexical search."""

    chunk_id: str
    score: float


@dataclass(frozen=True)
class Passage:
    """A text passage with metadata for reranking."""

    chunk_id: str
    text: str
    score: float = 0.0
    metadata: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Port protocols — implemented by adapters in ingestion/, retrieval/, storage/
# ---------------------------------------------------------------------------


@runtime_checkable
class Embedder(Protocol):
    """Embedding model interface."""

    model: str
    dim: int

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts into vectors."""
        ...


@runtime_checkable
class VectorStore(Protocol):
    """Vector database interface (ChromaDB adapter)."""

    async def upsert(
        self,
        workspace_id: str,
        items: list[VectorItem],
        *,
        collection_name: str | None = None,
        expected_dim: int | None = None,
        embedding_model: str | None = None,
    ) -> None:
        """Upsert vectors into a workspace collection."""
        ...

    async def query(
        self,
        workspace_id: str,
        vector: list[float],
        top_k: int,
        *,
        collection_name: str | None = None,
    ) -> list[Hit]:
        """Query the nearest vectors in a workspace collection."""
        ...

    async def delete(
        self,
        workspace_id: str,
        chunk_ids: list[str],
        *,
        collection_name: str | None = None,
    ) -> None:
        """Delete vectors by chunk IDs from a workspace collection."""
        ...

    async def delete_document_vectors(
        self,
        workspace_id: str,
        document_id: str,
        *,
        collection_name: str | None = None,
    ) -> None:
        """Delete all vectors belonging to a document in a workspace collection."""
        ...

    async def count(self, workspace_id: str, *, collection_name: str | None = None) -> int:
        """Return number of indexed vectors in the target workspace collection."""
        ...

    async def list_ids(self, workspace_id: str, *, collection_name: str | None = None) -> set[str]:
        """List all vector chunk IDs stored in a workspace collection."""
        ...

    async def delete_collection(self, collection_name: str) -> None:
        """Delete an entire vector collection safely (idempotent if absent)."""
        ...

    async def list_workspace_collections(self, workspace_id: str) -> list[str]:
        """List all collection names belonging to a workspace."""
        ...


@runtime_checkable
class LexicalIndex(Protocol):
    """BM25 lexical search interface."""

    async def search(self, workspace_id: str, query: str, top_k: int) -> list[Hit]:
        """Search by keyword within a workspace."""
        ...

    async def invalidate(self, workspace_id: str) -> None:
        """Invalidate the cached index for a workspace (triggers rebuild on next query)."""
        ...


@runtime_checkable
class Reranker(Protocol):
    """Cross-encoder reranker interface."""

    async def rerank(self, query: str, passages: list[Passage], top_n: int) -> list[Passage]:
        """Rerank passages by relevance to the query. Returns top_n sorted."""
        ...


@runtime_checkable
class LLM(Protocol):
    """Language model interface."""

    def stream(self, messages: list[dict[str, str]], *, model: str) -> AsyncIterator[str]:
        """Stream completion tokens."""
        ...

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        timeout: float,
        max_tokens: int | None = None,
    ) -> str:
        """Get a complete text response (non-streaming)."""
        ...

    async def complete_with_usage(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        timeout: float,
        max_tokens: int | None = None,
    ) -> LLMCompletionDTO:
        """Get a complete response paired with optional provider token usage."""
        ...

    def stream_with_usage(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        timeout: float,
        max_tokens: int | None = None,
        idle_timeout: float | None = None,
    ) -> AsyncIterator[LLMStreamChunkDTO]:
        """Stream completion deltas paired with optional terminal usage chunk."""
        ...


@runtime_checkable
class ObjectStore(Protocol):
    """S3-compatible object storage interface."""

    async def ensure_bucket(self) -> None:
        """Ensure the target bucket exists."""
        ...

    async def put(self, key: str, data: bytes, content_type: str) -> None:
        """Upload an object."""
        ...

    async def get(self, key: str) -> bytes:
        """Download an object."""
        ...

    async def signed_url(self, key: str, ttl_seconds: int, *, filename: str | None = None) -> str:
        """Generate a pre-signed download URL with attachment disposition."""
        ...

    async def delete(self, key: str) -> None:
        """Delete an object."""
        ...
