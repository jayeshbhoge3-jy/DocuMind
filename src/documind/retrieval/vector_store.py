"""Typed async HTTPX VectorStore adapter targeting ChromaDB 0.5.23 /api/v1.

Isolates all ChromaDB HTTP wire details behind the domain VectorStore protocol
(PRD §6.3, §14.3, ADR-004). Never uses embedded PersistentClient.
"""

from __future__ import annotations

import hashlib
import math
import re
import time
from typing import Any
from uuid import UUID

import httpx
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from documind.core.errors import PermanentIngestionError, TransientIngestionError
from documind.core.logging import get_logger
from documind.core.settings import Settings
from documind.domain.ports import Hit, VectorItem
from documind.ingestion.embedder import make_embedding_tag

logger = get_logger(__name__)

_COLLECTION_CLEAN_RE = re.compile(r"[^a-z0-9]+")
_TRANSIENT_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})


def make_collection_name(
    workspace_id: UUID | str,
    *,
    model_id: str,
    dim: int,
) -> str:
    """Build a Chroma-valid collection name scoped to workspace + embedding model/dim.

    Length is strictly <= 63 chars and alphanumeric-bounded: ws_<32hex>_emb_<8hex>.
    """
    raw_ws = str(workspace_id).strip()
    try:
        ws_part = UUID(raw_ws).hex
    except ValueError:
        ws_part = _COLLECTION_CLEAN_RE.sub("", raw_ws.lower())[:24]
        if not ws_part:
            ws_part = hashlib.sha256(raw_ws.encode("utf-8")).hexdigest()[:16]
    tag = make_embedding_tag(model_id, dim)
    return f"ws_{ws_part}_{tag}"


def sanitize_vector_metadata(
    workspace_id: str,
    metadata: dict[str, Any],
    *,
    embedding_model: str | None = None,
    embedding_dim: int | None = None,
) -> dict[str, str | int | float | bool]:
    """Produce scalar-only Chroma metadata without None values or raw chunk body text."""
    out: dict[str, str | int | float | bool] = {"workspace_id": str(workspace_id)}
    allowed_scalar = (str, int, float, bool)

    for key in ("document_id", "chunk_index", "chunker_version", "page", "heading"):
        val = metadata.get(key)
        if val is None or isinstance(val, bool) and key != "is_table":
            continue
        if isinstance(val, allowed_scalar):
            if key == "heading" and isinstance(val, str):
                out[key] = val[:500]
            else:
                out[key] = val

    if embedding_model:
        out["embedding_model"] = embedding_model
    elif isinstance(metadata.get("embedding_model"), str):
        out["embedding_model"] = str(metadata["embedding_model"])

    if embedding_dim is not None:
        out["embedding_dim"] = int(embedding_dim)
    elif isinstance(metadata.get("embedding_dim"), int):
        out["embedding_dim"] = int(metadata["embedding_dim"])

    return out


def _validate_single_vector(vector: list[float], *, expected_dim: int | None) -> list[float]:
    if not vector:
        raise PermanentIngestionError("INVALID_EMBEDDING", "Vector cannot be empty.")
    if expected_dim is not None and len(vector) != expected_dim:
        raise PermanentIngestionError(
            "VECTOR_DIM_MISMATCH",
            f"Vector dimension {len(vector)} does not match expected {expected_dim}.",
        )
    out: list[float] = []
    has_nonzero = False
    for v in vector:
        fv = float(v)
        if not math.isfinite(fv):
            raise PermanentIngestionError("INVALID_EMBEDDING", "Vector contains NaN or Inf.")
        if fv != 0.0:
            has_nonzero = True
        out.append(fv)
    if not has_nonzero:
        raise PermanentIngestionError("INVALID_EMBEDDING", "Vector norm cannot be zero.")
    return out


def _is_transient_chroma_exc(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.ConnectError, httpx.TimeoutException, httpx.TransportError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in _TRANSIENT_HTTP_CODES
    return False


class ChromaVectorStore:
    """Async HTTPX implementation of VectorStore verified against ChromaDB 0.5.23 /api/v1."""

    def __init__(
        self,
        *,
        base_url: str,
        token: str | None = None,
        tenant: str = "default_tenant",
        database: str = "default_database",
        timeout_seconds: float = 15.0,
        upsert_batch_size: int = 100,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._tenant = tenant
        self._database = database
        self._upsert_batch_size = max(1, upsert_batch_size)
        headers: dict[str, str] = {}
        if token and token.strip():
            headers["X-Chroma-Token"] = token.strip()
        self._client = httpx.AsyncClient(
            base_url=f"{base_url.strip().rstrip('/')}/api/v1",
            headers=headers,
            timeout=timeout_seconds,
            transport=transport,
        )

    async def aclose(self) -> None:
        """Close the underlying HTTPX client."""
        await self._client.aclose()

    async def _request(
        self,
        method: str,
        path: str,
        *,
        operation: str = "",
        **kwargs: Any,
    ) -> httpx.Response:
        op_name = operation or method.lower()
        started = time.perf_counter()
        attempt_num = 0
        try:
            async for attempt in AsyncRetrying(
                retry=retry_if_exception(_is_transient_chroma_exc),
                stop=stop_after_attempt(3),
                wait=wait_exponential_jitter(multiplier=0.25, max=3.0, jitter=0.25),
                reraise=True,
            ):
                with attempt:
                    attempt_num += 1
                    resp = await self._client.request(method, path, **kwargs)
                    if resp.status_code in _TRANSIENT_HTTP_CODES:
                        logger.warning(
                            "chroma_transient_response",
                            operation=op_name,
                            method=method,
                            status_code=resp.status_code,
                            attempt=attempt_num,
                        )
                        resp.raise_for_status()
                    return resp
        except Exception as exc:
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
            logger.warning(
                "chroma_request_failed",
                operation=op_name,
                method=method,
                status_code=status_code,
                error_type=type(exc).__name__,
                attempts=attempt_num,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            )
            raise TransientIngestionError(
                "VECTOR_STORE_UNAVAILABLE",
                f"ChromaDB request failed ({type(exc).__name__}).",
            ) from exc
        raise AssertionError("unreachable")  # pragma: no cover

    @staticmethod
    def _is_collection_missing(resp: httpx.Response) -> bool:
        if resp.status_code == 404:
            return True
        if resp.status_code == 400:
            body = resp.text.lower()
            return "does not exist" in body or "invalidcollection" in body
        return False

    async def _get_collection(self, collection_name: str) -> dict[str, Any] | None:
        resp = await self._request(
            "GET",
            f"/collections/{collection_name}",
            operation="get_collection",
        )
        if self._is_collection_missing(resp):
            return None
        if resp.status_code >= 400:
            logger.warning(
                "chroma_request_failed",
                operation="get_collection",
                method="GET",
                status_code=resp.status_code,
                error_type="HTTPStatusError",
            )
            raise TransientIngestionError(
                "VECTOR_STORE_UNAVAILABLE",
                f"ChromaDB get_collection failed ({resp.status_code}).",
            )
        data: dict[str, Any] = resp.json()
        return data

    async def _ensure_collection(
        self,
        collection_name: str,
        *,
        workspace_id: str,
        expected_dim: int,
        embedding_model: str | None = None,
    ) -> dict[str, Any]:
        meta: dict[str, str | int] = {
            "hnsw:space": "cosine",
            "workspace_id": str(workspace_id),
            "embedding_dim": int(expected_dim),
        }
        if embedding_model:
            meta["embedding_model"] = embedding_model

        resp = await self._request(
            "POST",
            "/collections",
            operation="ensure_collection",
            json={"name": collection_name, "metadata": meta, "get_or_create": True},
        )
        if resp.status_code >= 400:
            logger.warning(
                "chroma_request_failed",
                operation="ensure_collection",
                method="POST",
                status_code=resp.status_code,
                error_type="HTTPStatusError",
            )
            raise TransientIngestionError(
                "VECTOR_STORE_UNAVAILABLE",
                f"ChromaDB create_collection failed ({resp.status_code}).",
            )
        col: dict[str, Any] = resp.json()
        self._assert_collection_dimension(col, expected_dim=expected_dim)
        return col

    @staticmethod
    def _assert_collection_dimension(col: dict[str, Any], *, expected_dim: int) -> None:
        col_dim = col.get("dimension")
        if col_dim is not None and int(col_dim) != expected_dim:
            raise PermanentIngestionError(
                "VECTOR_DIM_MISMATCH",
                f"Chroma collection dimension {col_dim} != expected {expected_dim}.",
            )
        meta = col.get("metadata") or {}
        meta_dim = meta.get("embedding_dim")
        if meta_dim is not None and int(meta_dim) != expected_dim:
            raise PermanentIngestionError(
                "VECTOR_DIM_MISMATCH",
                f"Chroma collection metadata embedding_dim {meta_dim} != expected {expected_dim}.",
            )

    @staticmethod
    def _default_collection(workspace_id: str, collection_name: str | None) -> str:
        if collection_name:
            return collection_name
        return make_collection_name(workspace_id, model_id="default", dim=0)

    async def upsert(
        self,
        workspace_id: str,
        items: list[VectorItem],
        *,
        collection_name: str | None = None,
        expected_dim: int | None = None,
        embedding_model: str | None = None,
    ) -> None:
        """Upsert validated vectors in bounded batches into the workspace collection."""
        if not items:
            return

        started = time.perf_counter()
        target_dim = expected_dim if expected_dim is not None else len(items[0].embedding)
        validated_vecs = [
            _validate_single_vector(item.embedding, expected_dim=target_dim) for item in items
        ]
        col_name = self._default_collection(workspace_id, collection_name)
        col = await self._ensure_collection(
            col_name,
            workspace_id=workspace_id,
            expected_dim=target_dim,
            embedding_model=embedding_model,
        )
        col_id = str(col["id"])

        for start in range(0, len(items), self._upsert_batch_size):
            end = start + self._upsert_batch_size
            batch_items = items[start:end]
            batch_vecs = validated_vecs[start:end]
            payload = {
                "ids": [item.id for item in batch_items],
                "embeddings": batch_vecs,
                "metadatas": [
                    sanitize_vector_metadata(
                        workspace_id,
                        item.metadata,
                        embedding_model=embedding_model,
                        embedding_dim=target_dim,
                    )
                    for item in batch_items
                ],
            }
            resp = await self._request(
                "POST",
                f"/collections/{col_id}/upsert",
                operation="upsert",
                json=payload,
            )
            if resp.status_code == 400:
                logger.warning(
                    "chroma_request_failed",
                    operation="upsert",
                    method="POST",
                    status_code=400,
                    error_type="VECTOR_DIM_MISMATCH",
                    latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                )
                raise PermanentIngestionError(
                    "VECTOR_DIM_MISMATCH",
                    f"ChromaDB rejected upsert ({resp.text[:200]}).",
                )
            if resp.status_code >= 400:
                logger.warning(
                    "chroma_request_failed",
                    operation="upsert",
                    method="POST",
                    status_code=resp.status_code,
                    error_type="HTTPStatusError",
                    latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                )
                raise TransientIngestionError(
                    "VECTOR_STORE_UNAVAILABLE",
                    f"ChromaDB upsert failed ({resp.status_code}).",
                )
        logger.info(
            "chroma_upsert_completed",
            workspace_id=str(workspace_id),
            collection_name=col_name,
            item_count=len(items),
            latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )

    async def query(
        self,
        workspace_id: str,
        vector: list[float],
        top_k: int,
        *,
        collection_name: str | None = None,
    ) -> list[Hit]:
        """Query nearest vectors scoped strictly to workspace_id."""
        if top_k <= 0:
            return []

        started = time.perf_counter()
        col_name = self._default_collection(workspace_id, collection_name)
        col = await self._get_collection(col_name)
        if col is None:
            logger.info(
                "chroma_query_completed",
                workspace_id=str(workspace_id),
                collection_name=col_name,
                hit_count=0,
                collection_missing=True,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            )
            return []

        clean_vec = _validate_single_vector(vector, expected_dim=len(vector))
        self._assert_collection_dimension(col, expected_dim=len(clean_vec))

        resp = await self._request(
            "POST",
            f"/collections/{col['id']}/query",
            operation="query",
            json={
                "query_embeddings": [clean_vec],
                "n_results": top_k,
                "where": {"workspace_id": str(workspace_id)},
                "include": ["metadatas", "distances"],
            },
        )
        if resp.status_code >= 400:
            logger.warning(
                "chroma_request_failed",
                operation="query",
                method="POST",
                status_code=resp.status_code,
                error_type="HTTPStatusError",
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            )
            raise TransientIngestionError(
                "VECTOR_STORE_UNAVAILABLE",
                f"ChromaDB query failed ({resp.status_code}).",
            )

        body = resp.json()
        raw_ids = (body.get("ids") or [[]])[0]
        raw_dists = (body.get("distances") or [[]])[0]
        raw_metas = (body.get("metadatas") or [[]])[0]

        hits: list[Hit] = []
        for idx, cid in enumerate(raw_ids):
            meta = raw_metas[idx] if idx < len(raw_metas) and raw_metas[idx] else {}
            if str(meta.get("workspace_id", "")) != str(workspace_id):
                continue
            dist = float(raw_dists[idx]) if idx < len(raw_dists) else 1.0
            hits.append(Hit(chunk_id=str(cid), score=1.0 - dist))
        logger.info(
            "chroma_query_completed",
            workspace_id=str(workspace_id),
            collection_name=col_name,
            hit_count=len(hits),
            latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )
        return hits

    async def delete(
        self,
        workspace_id: str,
        chunk_ids: list[str],
        *,
        collection_name: str | None = None,
    ) -> None:
        """Delete vectors by chunk IDs from a workspace collection (idempotent)."""
        if not chunk_ids:
            return
        started = time.perf_counter()
        col = await self._get_collection(self._default_collection(workspace_id, collection_name))
        if col is None:
            return
        resp = await self._request(
            "POST",
            f"/collections/{col['id']}/delete",
            operation="delete",
            json={"ids": chunk_ids, "where": {"workspace_id": str(workspace_id)}},
        )
        if resp.status_code >= 400:
            logger.warning(
                "chroma_request_failed",
                operation="delete",
                method="POST",
                status_code=resp.status_code,
                error_type="HTTPStatusError",
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            )
            raise TransientIngestionError(
                "VECTOR_STORE_UNAVAILABLE",
                f"ChromaDB delete failed ({resp.status_code}).",
            )
        logger.info(
            "chroma_delete_completed",
            workspace_id=str(workspace_id),
            chunk_count=len(chunk_ids),
            latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )

    async def delete_document_vectors(
        self,
        workspace_id: str,
        document_id: str,
        *,
        collection_name: str | None = None,
    ) -> None:
        """Delete all vectors belonging to document_id from one or all workspace collections."""
        target_names = (
            [collection_name]
            if collection_name is not None
            else await self.list_workspace_collections(workspace_id)
        )
        for name in target_names:
            col = await self._get_collection(name)
            if col is None:
                continue
            resp = await self._request(
                "POST",
                f"/collections/{col['id']}/delete",
                json={
                    "where": {
                        "$and": [
                            {"workspace_id": str(workspace_id)},
                            {"document_id": str(document_id)},
                        ]
                    }
                },
            )
            if resp.status_code >= 400:
                raise TransientIngestionError(
                    "VECTOR_STORE_UNAVAILABLE",
                    f"ChromaDB delete_document_vectors failed ({resp.status_code}).",
                )

    async def count(self, workspace_id: str, *, collection_name: str | None = None) -> int:
        """Return vector count in a workspace collection (0 if absent)."""
        col = await self._get_collection(self._default_collection(workspace_id, collection_name))
        if col is None:
            return 0
        resp = await self._request("GET", f"/collections/{col['id']}/count")
        if resp.status_code >= 400:
            raise TransientIngestionError(
                "VECTOR_STORE_UNAVAILABLE",
                f"ChromaDB count failed ({resp.status_code}).",
            )
        return int(resp.json())

    async def list_ids(self, workspace_id: str, *, collection_name: str | None = None) -> set[str]:
        """List all chunk IDs in a workspace collection via paginated /get."""
        col = await self._get_collection(self._default_collection(workspace_id, collection_name))
        if col is None:
            return set()

        ids: set[str] = set()
        offset = 0
        page_limit = 500
        while True:
            resp = await self._request(
                "POST",
                f"/collections/{col['id']}/get",
                json={
                    "where": {"workspace_id": str(workspace_id)},
                    "limit": page_limit,
                    "offset": offset,
                    "include": [],
                },
            )
            if resp.status_code >= 400:
                raise TransientIngestionError(
                    "VECTOR_STORE_UNAVAILABLE",
                    f"ChromaDB list_ids failed ({resp.status_code}).",
                )
            batch_ids = resp.json().get("ids") or []
            if not batch_ids:
                break
            ids.update(str(cid) for cid in batch_ids)
            if len(batch_ids) < page_limit:
                break
            offset += len(batch_ids)
        return ids

    async def delete_collection(self, collection_name: str) -> None:
        """Delete a collection by name cleanly (idempotent if missing)."""
        resp = await self._request("DELETE", f"/collections/{collection_name}")
        if self._is_collection_missing(resp):
            return
        if resp.status_code >= 400:
            raise TransientIngestionError(
                "VECTOR_STORE_UNAVAILABLE",
                f"ChromaDB delete_collection failed ({resp.status_code}).",
            )

    async def list_workspace_collections(self, workspace_id: str) -> list[str]:
        """List all Chroma collection names belonging to workspace_id."""
        resp = await self._request("GET", "/collections")
        if resp.status_code >= 400:
            raise TransientIngestionError(
                "VECTOR_STORE_UNAVAILABLE",
                f"ChromaDB list_collections failed ({resp.status_code}).",
            )
        raw_ws = str(workspace_id).strip()
        try:
            ws_prefix = f"ws_{UUID(raw_ws).hex}_"
        except ValueError:
            clean = _COLLECTION_CLEAN_RE.sub("", raw_ws.lower())[:24]
            ws_prefix = f"ws_{clean}_"
        cols: list[dict[str, Any]] = resp.json()
        return sorted(str(c["name"]) for c in cols if str(c.get("name", "")).startswith(ws_prefix))


def build_vector_store(settings: Settings) -> ChromaVectorStore:
    """Build ChromaVectorStore configured from application Settings."""
    return ChromaVectorStore(
        base_url=settings.chroma_base_url,
        token=settings.chroma_token,
        tenant=settings.chroma_tenant,
        database=settings.chroma_database,
        timeout_seconds=settings.chroma_timeout_seconds,
    )
