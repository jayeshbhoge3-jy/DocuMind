"""Unit tests for ChromaVectorStore collection naming, metadata hygiene, and error handling."""

from __future__ import annotations

import json
import re
from uuid import uuid4

import httpx
import pytest

from documind.core.errors import PermanentIngestionError, TransientIngestionError
from documind.domain.ports import VectorItem
from documind.retrieval.vector_store import (
    ChromaVectorStore,
    make_collection_name,
    sanitize_vector_metadata,
)


def test_collection_name_is_deterministic_and_within_chroma_constraints() -> None:
    ws_id = uuid4()
    c1 = make_collection_name(ws_id, model_id="openai/text-embedding-3-small@v1", dim=1536)
    c2 = make_collection_name(ws_id, model_id="openai/text-embedding-3-small@v1", dim=1536)
    c3 = make_collection_name(ws_id, model_id="openai/text-embedding-3-small@v1", dim=512)

    assert c1 == c2
    assert c1 != c3
    assert len(c1) <= 63
    assert re.fullmatch(r"[a-z0-9][a-z0-9_]*[a-z0-9]", c1)


def test_sanitize_vector_metadata_drops_none_and_raw_content() -> None:
    meta = sanitize_vector_metadata(
        "ws-1",
        {
            "document_id": "doc-1",
            "chunk_index": 2,
            "page": None,
            "heading": "Section A",
            "content": "sensitive full body text should never be stored",
        },
        embedding_model="openai/text-embedding-3-small@v1",
        embedding_dim=1536,
    )
    assert meta == {
        "workspace_id": "ws-1",
        "document_id": "doc-1",
        "chunk_index": 2,
        "heading": "Section A",
        "embedding_model": "openai/text-embedding-3-small@v1",
        "embedding_dim": 1536,
    }
    assert "page" not in meta
    assert "content" not in meta


async def test_chroma_vector_store_validates_dimension_before_upsert() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/api/v1/collections":
            return httpx.Response(
                200,
                json={
                    "id": "col-123",
                    "name": "ws_test",
                    "dimension": 1536,
                    "metadata": {"hnsw:space": "cosine", "embedding_dim": 1536},
                },
            )
        raise AssertionError(f"Unexpected HTTP call: {request.method} {request.url}")

    store = ChromaVectorStore(
        base_url="http://chroma.local:8000",
        transport=httpx.MockTransport(_handler),
    )
    try:
        with pytest.raises(PermanentIngestionError) as exc_info:
            await store.upsert(
                "ws-1",
                [VectorItem(id="c1", embedding=[1.0, 0.0, 0.0, 0.0], metadata={})],
                collection_name="ws_test",
                expected_dim=4,
            )
        assert exc_info.value.error_code == "VECTOR_DIM_MISMATCH"
    finally:
        await store.aclose()


async def test_chroma_vector_store_query_scopes_workspace_and_maps_503_to_transient() -> None:
    captured_query: dict[str, object] = {}

    def _ok_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/api/v1/collections/ws_col":
            return httpx.Response(
                200,
                json={"id": "col-1", "name": "ws_col", "dimension": 2, "metadata": {}},
            )
        if request.method == "POST" and request.url.path == "/api/v1/collections/col-1/query":
            captured_query.update(json.loads(request.content.decode()))
            return httpx.Response(
                200,
                json={
                    "ids": [["c1", "c_wrong_ws"]],
                    "distances": [[0.1, 0.0]],
                    "metadatas": [[{"workspace_id": "ws-a"}, {"workspace_id": "ws-b"}]],
                },
            )
        return httpx.Response(404)

    store = ChromaVectorStore(
        base_url="http://chroma.local:8000",
        transport=httpx.MockTransport(_ok_handler),
    )
    try:
        hits = await store.query("ws-a", [1.0, 0.0], 5, collection_name="ws_col")
        assert captured_query["where"] == {"workspace_id": "ws-a"}
        assert [h.chunk_id for h in hits] == ["c1"]
        assert abs(hits[0].score - 0.9) < 1e-6
    finally:
        await store.aclose()

    def _down_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="unavailable")

    down_store = ChromaVectorStore(
        base_url="http://chroma.local:8000",
        token="secret-chroma-token-999",
        transport=httpx.MockTransport(_down_handler),
    )
    try:
        with pytest.raises(TransientIngestionError) as exc:
            await down_store.count("ws-a", collection_name="ws_col")
        assert exc.value.error_code == "VECTOR_STORE_UNAVAILABLE"
    finally:
        await down_store.aclose()


async def test_chroma_vector_store_logs_operation_latency_and_redacts_failures(
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import logging

    from documind.core.logging import setup_logging

    setup_logging(log_level="INFO", json_output=False)
    root_logger = logging.getLogger()
    if caplog.handler not in root_logger.handlers:
        root_logger.addHandler(caplog.handler)

    secret_token = "chroma-secret-token-xyz"
    secret_body = "SENSITIVE_CHROMA_BODY_LEAK"

    def _err_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("X-Chroma-Token") == secret_token
        return httpx.Response(418, text=secret_body)

    store = ChromaVectorStore(
        base_url="http://chroma.local:8000",
        token=secret_token,
        transport=httpx.MockTransport(_err_handler),
    )
    try:
        with caplog.at_level(logging.INFO), pytest.raises(TransientIngestionError):
            await store.query("ws-a", [1.0, 0.0], 5, collection_name="ws_col")
    finally:
        await store.aclose()

    combined = f"{caplog.text}\n{capsys.readouterr().out}"
    assert "chroma_request_failed" in combined
    assert "418" in combined
    assert secret_token not in combined
    assert secret_body not in combined
