"""Unit tests for OpenAIEmbedder, FakeEmbedder, batching, validation, and error handling."""

from __future__ import annotations

import math
import os
from collections.abc import Iterable
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import httpx
import openai
import pytest
from starlette.requests import Request

from documind.api.retrieval import get_hybrid_retriever
from documind.core.errors import PermanentIngestionError, TransientIngestionError
from documind.core.settings import Settings, get_settings
from documind.domain.fakes import FakeEmbedder
from documind.domain.ports import Embedder, VectorItem
from documind.ingestion.embedder import (
    FastEmbedEmbedder,
    OpenAIEmbedder,
    build_embedder,
    make_embedding_model_id,
    make_embedding_tag,
    pack_embedding_batches,
    validate_vectors,
)
from documind.retrieval.vector_store import ChromaVectorStore, make_collection_name


class _StubLangChainBackend:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[list[str]] = []

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        result: list[list[float]] = await self._handler(texts, len(self.calls))
        return result


def test_pack_embedding_batches_respects_size_and_token_limits() -> None:
    texts = ["alpha", "beta", "gamma", "delta", "epsilon"]
    batches = pack_embedding_batches(
        texts,
        max_batch_size=3,
        max_batch_tokens=10,
        token_counts=[4, 4, 4, 4, 4],
    )
    # 4 + 4 = 8 <= 10; adding third would be 12 > 10 -> split into [0,1], [2,3], [4]
    assert [[item[0] for item in b] for b in batches] == [[0, 1], [2, 3], [4]]


def test_validate_vectors_rejects_bad_dimension_nan_inf_and_zero_vector() -> None:
    with pytest.raises(PermanentIngestionError, match="Expected 2 embeddings"):
        validate_vectors([[1.0, 0.0]], expected_count=2, expected_dim=2)

    with pytest.raises(PermanentIngestionError, match="Expected embedding dim 3"):
        validate_vectors([[1.0, 0.0]], expected_count=1, expected_dim=3)

    with pytest.raises(PermanentIngestionError, match="NaN or Inf"):
        validate_vectors([[float("nan"), 1.0]], expected_count=1, expected_dim=2)

    with pytest.raises(PermanentIngestionError, match="must not be all zeros"):
        validate_vectors([[0.0, 0.0, 0.0]], expected_count=1, expected_dim=3)


async def test_fake_embedder_deterministic_and_unit_normalized() -> None:
    embedder = FakeEmbedder(model="fake/text@v1", dim=16)
    v1 = await embedder.embed(["hello world", "documind vector"])
    v2 = await embedder.embed(["hello world", "documind vector"])
    assert v1 == v2
    assert len(v1[0]) == 16
    assert abs(sum(x * x for x in v1[0]) - 1.0) < 1e-6


async def test_openai_embedder_preserves_order_and_retries_429() -> None:
    attempts_seen = 0

    async def _handler(texts: list[str], call_num: int) -> list[list[float]]:
        nonlocal attempts_seen
        attempts_seen += 1
        if call_num == 1:
            req = httpx.Request("POST", "https://api.openai.com/v1/embeddings")
            resp = httpx.Response(429, request=req)
            raise openai.RateLimitError("rate limited", response=resp, body=None)
        return [[float(idx + 1), 0.5, 0.25, 0.1] for idx, _ in enumerate(texts)]

    backend = _StubLangChainBackend(_handler)
    embedder = OpenAIEmbedder(
        api_key="sk-secret-value-never-logged",
        model_name="text-embedding-3-small",
        model_version="v1",
        dim=4,
        batch_size=2,
        max_batch_tokens=100,
        concurrency=1,
        client=backend,
    )
    vectors = await embedder.embed(["a", "b", "c"], token_counts=[5, 5, 5])
    assert attempts_seen == 3  # 1 failed + 2 succeeded batches
    assert len(vectors) == 3
    assert embedder.model == "openai/text-embedding-3-small@v1"


async def test_openai_embedder_maps_exhausted_rate_limit_and_auth_errors() -> None:
    secret_key = "sk-test-super-secret-do-not-expose"

    async def _always_429(texts: list[str], _call_num: int) -> list[list[float]]:
        req = httpx.Request("POST", "https://api.openai.com/v1/embeddings")
        resp = httpx.Response(429, request=req)
        raise openai.RateLimitError(f"429 with {secret_key}", response=resp, body=None)

    rate_embedder = OpenAIEmbedder(
        api_key=secret_key, dim=4, concurrency=1, client=_StubLangChainBackend(_always_429)
    )
    with pytest.raises(TransientIngestionError) as transient_exc:
        await rate_embedder.embed(["hello"])
    assert transient_exc.value.error_code == "EMBEDDING_RATE_LIMITED"
    assert secret_key not in str(transient_exc.value)

    async def _auth_fail(texts: list[str], _call_num: int) -> list[list[float]]:
        req = httpx.Request("POST", "https://api.openai.com/v1/embeddings")
        resp = httpx.Response(401, request=req)
        raise openai.AuthenticationError(f"invalid key {secret_key}", response=resp, body=None)

    auth_embedder = OpenAIEmbedder(
        api_key=secret_key, dim=4, concurrency=1, client=_StubLangChainBackend(_auth_fail)
    )
    with pytest.raises(PermanentIngestionError) as perm_exc:
        await auth_embedder.embed(["hello"])
    assert perm_exc.value.error_code == "EMBEDDING_FAILED"
    assert secret_key not in str(perm_exc.value)


def test_settings_rejects_fake_embedder_in_production_and_builds_embedder() -> None:
    with pytest.raises(ValueError, match="forbidden in production"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            environment="production",
            database_url="postgresql+asyncpg://user:pass@db:5432/documind",
            jwt_secret="unit_test_production_jwt_secret_value_32_plus",
            embedding_provider="fake",
        )

    dev_settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        environment="development",
        database_url="postgresql+asyncpg://user:pass@localhost:5433/documind",
        jwt_secret="super-secret-jwt-key",
        embedding_provider="fake",
        embedding_dim=32,
    )
    emb = build_embedder(dev_settings)
    assert emb.dim == 32
    assert emb.model == make_embedding_model_id("fake", "text-embedding-3-small", "v1")
    assert len(make_embedding_tag(emb.model, emb.dim)) == 12


class _StubFastEmbedBackend:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[tuple[list[str], int]] = []

    def embed(
        self, documents: str | Iterable[str], batch_size: int = 256, **_kwargs: Any
    ) -> Iterable[list[float]]:
        docs = [documents] if isinstance(documents, str) else list(documents)
        self.calls.append((docs, batch_size))
        result: list[list[float]] = self._handler(docs)
        return result


def _unit_vec_384(marker: float) -> list[float]:
    vec = [0.0] * 384
    vec[0] = marker
    vec[1] = 1.0
    return vec


async def test_fastembed_embedder_model_dim_batching_order_and_reuse() -> None:
    factory_calls = 0

    def _encode(docs: list[str]) -> list[list[float]]:
        return [_unit_vec_384(float(len(text))) for text in docs]

    backend = _StubFastEmbedBackend(_encode)

    def _factory() -> _StubFastEmbedBackend:
        nonlocal factory_calls
        factory_calls += 1
        return backend

    embedder = FastEmbedEmbedder(
        model_name="BAAI/bge-small-en-v1.5",
        model_version="v1",
        dim=384,
        batch_size=2,
        threads=2,
        encoder_factory=_factory,
    )
    assert isinstance(embedder, Embedder)
    assert embedder.model == "fastembed/BAAI/bge-small-en-v1.5@v1"
    assert embedder.dim == 384

    # Empty input returns [] without loading model
    assert await embedder.embed([]) == []
    assert factory_calls == 0

    # Batching preserves exact input/output order
    inputs = ["a", "bb", "ccc", "dddd", "eeeee"]
    first = await embedder.embed(inputs)
    assert len(first) == 5
    assert [len(v) for v in first] == [384] * 5
    assert [v[0] for v in first] == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert [batch for batch, _bs in backend.calls] == [["a", "bb"], ["ccc", "dddd"], ["eeeee"]]

    # Repeated calls reuse the loaded model (loaded only once)
    second = await embedder.embed(["ffffff"])
    assert len(second) == 1
    assert second[0][0] == 6.0
    assert factory_calls == 1

    await embedder.aclose()


async def test_fastembed_embedder_rejects_invalid_vectors_and_inputs() -> None:
    with pytest.raises(PermanentIngestionError, match="does not match"):
        FastEmbedEmbedder(model_name="BAAI/bge-small-en-v1.5", dim=1536)

    bad_dim_backend = _StubFastEmbedBackend(lambda docs: [[1.0, 2.0] for _ in docs])
    emb_bad_dim = FastEmbedEmbedder(dim=384, encoder_factory=lambda: bad_dim_backend)
    with pytest.raises(PermanentIngestionError) as exc_dim:
        await emb_bad_dim.embed(["hello"])
    assert exc_dim.value.error_code == "EMBEDDING_DIM_MISMATCH"
    await emb_bad_dim.aclose()

    zero_vec_backend = _StubFastEmbedBackend(lambda docs: [[0.0] * 384 for _ in docs])
    emb_zero = FastEmbedEmbedder(dim=384, encoder_factory=lambda: zero_vec_backend)
    with pytest.raises(PermanentIngestionError) as exc_zero:
        await emb_zero.embed(["hello"])
    assert exc_zero.value.error_code == "INVALID_EMBEDDING"
    await emb_zero.aclose()

    nan_backend = _StubFastEmbedBackend(lambda docs: [[float("nan")] + [0.0] * 383 for _ in docs])
    emb_nan = FastEmbedEmbedder(dim=384, encoder_factory=lambda: nan_backend)
    with pytest.raises(PermanentIngestionError) as exc_nan:
        await emb_nan.embed(["hello"])
    assert exc_nan.value.error_code == "INVALID_EMBEDDING"
    await emb_nan.aclose()

    count_mismatch_backend = _StubFastEmbedBackend(lambda _docs: [])
    emb_count = FastEmbedEmbedder(dim=384, encoder_factory=lambda: count_mismatch_backend)
    with pytest.raises(PermanentIngestionError) as exc_count:
        await emb_count.embed(["hello"])
    assert exc_count.value.error_code == "INVALID_EMBEDDING"
    await emb_count.aclose()

    emb_type = FastEmbedEmbedder(dim=384, encoder_factory=lambda: bad_dim_backend)
    with pytest.raises(PermanentIngestionError) as exc_type:
        await emb_type.embed([None])  # type: ignore[list-item]
    assert exc_type.value.error_code == "INVALID_EMBEDDING"
    await emb_type.aclose()


async def test_fastembed_embedder_maps_init_and_inference_failures_without_fallback() -> None:
    def _boom_factory() -> _StubFastEmbedBackend:
        raise RuntimeError("missing ONNX cache")

    emb_init_fail = FastEmbedEmbedder(
        dim=384,
        local_files_only=True,
        encoder_factory=_boom_factory,
    )
    with pytest.raises(PermanentIngestionError) as exc_init:
        await emb_init_fail.embed(["test"])
    assert exc_init.value.error_code == "EMBEDDING_INIT_FAILED"
    await emb_init_fail.aclose()

    def _boom_embed(_docs: list[str]) -> list[list[float]]:
        raise ValueError("onnx runtime failure")

    emb_infer_fail = FastEmbedEmbedder(
        dim=384,
        encoder_factory=lambda: _StubFastEmbedBackend(_boom_embed),
    )
    with pytest.raises(PermanentIngestionError) as exc_infer:
        await emb_infer_fail.embed(["test"])
    assert exc_infer.value.error_code == "EMBEDDING_FAILED"
    await emb_infer_fail.aclose()


async def test_fastembed_provider_wiring_no_openai_and_collection_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fail_openai(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("OpenAIEmbeddings must never be instantiated for fastembed")

    monkeypatch.setattr("documind.ingestion.embedder.OpenAIEmbeddings", _fail_openai)

    fast_settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        environment="production",
        database_url="postgresql+asyncpg://user:pass@db:5432/documind",
        jwt_secret="unit_test_production_jwt_secret_value_32_plus",
        embedding_provider="fastembed",
        reranker_provider="fastembed",
        llm_provider="groq",
        groq_api_key="gsk-test-only",
        allowed_origins=["https://app.documind.example.com"],
        object_store_access_key="test-access-key",
        object_store_secret_key="test-secret-key",
    )

    built = build_embedder(fast_settings)
    assert isinstance(built, FastEmbedEmbedder)
    assert built.model == "fastembed/BAAI/bge-small-en-v1.5@v1"
    assert built.dim == 384
    await built.aclose()

    # API retrieval wiring caches FastEmbedEmbedder cleanly on app.state
    fake_app = SimpleNamespace(state=SimpleNamespace(session_factory=object()))
    fake_request = Request({"type": "http", "app": fake_app, "headers": []})
    retriever = get_hybrid_retriever(fake_request, fast_settings)
    assert isinstance(fake_app.state.embedder, FastEmbedEmbedder)
    assert retriever is not None
    await fake_app.state.embedder.aclose()

    # Existing 1536-dim collection identity remains unchanged and distinct from 384-dim FastEmbed
    ws_id = UUID("11111111-1111-1111-1111-111111111111")
    legacy_fake_col = make_collection_name(
        ws_id, model_id="fake/text-embedding-3-small@v1", dim=1536
    )
    legacy_openai_col = make_collection_name(
        ws_id, model_id="openai/text-embedding-3-small@v1", dim=1536
    )
    fastembed_col = make_collection_name(ws_id, model_id=built.model, dim=built.dim)
    assert legacy_fake_col == "ws_11111111111111111111111111111111_emb_92c89ecf"
    assert fastembed_col != legacy_fake_col
    assert fastembed_col != legacy_openai_col

    # Isolated Chroma dimension safety check via MockTransport (no live ChromaDB touched)
    def _chroma_1536_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/api/v1/collections":
            return httpx.Response(
                200,
                json={
                    "id": "col-1536",
                    "name": legacy_fake_col,
                    "metadata": {
                        "embedding_dim": 1536,
                        "embedding_model": "fake/text-embedding-3-small@v1",
                    },
                },
            )
        return httpx.Response(404, json={"error": "not found"})

    store = ChromaVectorStore(
        base_url="http://chroma.local:8000",
        transport=httpx.MockTransport(_chroma_1536_handler),
    )
    try:
        with pytest.raises(PermanentIngestionError) as exc_chroma:
            await store.upsert(
                str(ws_id),
                [
                    VectorItem(
                        id="c-1",
                        embedding=_unit_vec_384(1.0),
                        metadata={"embedding_dim": 384, "embedding_model": built.model},
                    )
                ],
                collection_name=legacy_fake_col,
            )
        assert exc_chroma.value.error_code == "VECTOR_DIM_MISMATCH"
    finally:
        await store.aclose()


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b)


@pytest.mark.skipif(
    os.environ.get("RUN_FASTEMBED_LIVE") != "1",
    reason="Opt-in live FastEmbed ONNX weights smoke test (set RUN_FASTEMBED_LIVE=1)",
)
async def test_fastembed_live_smoke_opt_in() -> None:
    cache_dir = get_settings().effective_embedding_cache_dir
    embedder = FastEmbedEmbedder(
        model_name="BAAI/bge-small-en-v1.5",
        dim=384,
        cache_dir=cache_dir,
    )
    try:
        texts = [
            "What is the incident response SLA?",
            "Critical security incidents are acknowledged within 15 minutes.",
            "Classic sourdough fermentation takes 12 hours at room temperature.",
        ]
        first = await embedder.embed(texts)
        assert len(first) == 3
        assert all(len(vec) == 384 for vec in first)

        # Verify repeat inference produces deterministic matching 384-dim vectors
        second = await embedder.embed([texts[0]])
        assert len(second) == 1
        assert len(second[0]) == 384
        assert _cosine_similarity(first[0], second[0]) > 0.99999

        # Verify semantic similarity separates relevant passage from unrelated passage
        sim_relevant = _cosine_similarity(first[0], first[1])
        sim_unrelated = _cosine_similarity(first[0], first[2])
        assert sim_relevant > sim_unrelated
    finally:
        await embedder.aclose()
