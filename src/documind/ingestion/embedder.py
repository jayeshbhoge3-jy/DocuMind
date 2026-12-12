"""Embedding provider adapters with token/size batching, retries, validation, and telemetry.

Uses langchain-openai strictly inside this module so vendor types never leak into
domain/ or services/ (PRD §14.2, §14.3, ADR-004).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import math
import threading
import time
from collections.abc import Callable, Iterable
from typing import Any, Protocol

import openai
import tiktoken
from langchain_openai import OpenAIEmbeddings
from pydantic import SecretStr
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from documind.core.errors import PermanentIngestionError, TransientIngestionError
from documind.core.logging import get_logger
from documind.core.settings import (
    DEFAULT_FASTEMBED_EMBEDDING_DIM,
    DEFAULT_FASTEMBED_EMBEDDING_MODEL,
    FASTEMBED_EMBEDDING_MODEL_DIMS,
    Settings,
)
from documind.domain.fakes import FakeEmbedder
from documind.domain.ports import Embedder

logger = get_logger(__name__)


class _LangChainEmbeddingsBackend(Protocol):
    """Minimal subset of LangChain Embeddings needed by OpenAIEmbedder."""

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]: ...


class _TextEmbeddingBackend(Protocol):
    """Minimal subset of fastembed.TextEmbedding consumed by FastEmbedEmbedder."""

    def embed(
        self, documents: str | Iterable[str], batch_size: int = 256, **kwargs: Any
    ) -> Iterable[Any]: ...


def make_embedding_model_id(provider: str, model: str, version: str) -> str:
    """Return canonical embedding model identifier stored on chunks and collections."""
    clean_provider = provider.strip().lower()
    clean_model = model.strip()
    clean_version = version.strip()
    return f"{clean_provider}/{clean_model}@{clean_version}"


def make_embedding_tag(model_id: str, dim: int) -> str:
    """Return deterministic 12-char Chroma-safe suffix encoding model, version, and dim."""
    digest = hashlib.sha256(f"{model_id}:{dim}".encode()).hexdigest()[:8]
    return f"emb_{digest}"


def validate_vectors(
    vectors: list[list[float]],
    *,
    expected_count: int,
    expected_dim: int,
) -> list[list[float]]:
    """Verify vector count, exact dimensionality, finite floats, and non-zero magnitude."""
    if len(vectors) != expected_count:
        raise PermanentIngestionError(
            "INVALID_EMBEDDING",
            f"Expected {expected_count} embeddings, got {len(vectors)}.",
        )

    validated: list[list[float]] = []
    for vec in vectors:
        if len(vec) != expected_dim:
            raise PermanentIngestionError(
                "EMBEDDING_DIM_MISMATCH",
                f"Expected embedding dim {expected_dim}, got {len(vec)}.",
            )
        floats: list[float] = []
        has_nonzero = False
        for value in vec:
            fval = float(value)
            if not math.isfinite(fval):
                raise PermanentIngestionError(
                    "INVALID_EMBEDDING",
                    "Embedding vector contains NaN or Inf.",
                )
            if fval != 0.0:
                has_nonzero = True
            floats.append(fval)
        if not has_nonzero:
            raise PermanentIngestionError(
                "INVALID_EMBEDDING",
                "Embedding vector must not be all zeros.",
            )
        validated.append(floats)
    return validated


def pack_embedding_batches(
    texts: list[str],
    *,
    max_batch_size: int,
    max_batch_tokens: int,
    token_counts: list[int] | None = None,
) -> list[list[tuple[int, str, int]]]:
    """Pack texts into ordered batches respecting both item-count and token budgets."""
    if not texts:
        return []
    if token_counts is not None and len(token_counts) != len(texts):
        raise ValueError("token_counts length must match texts length")

    encoding = None if token_counts is not None else tiktoken.get_encoding("cl100k_base")
    batches: list[list[tuple[int, str, int]]] = []
    current: list[tuple[int, str, int]] = []
    current_tokens = 0

    for idx, text in enumerate(texts):
        tokens = (
            token_counts[idx] if token_counts is not None else len(encoding.encode(text))  # type: ignore[union-attr]
        )
        if current and (
            len(current) >= max_batch_size or (current_tokens + tokens) > max_batch_tokens
        ):
            batches.append(current)
            current = []
            current_tokens = 0
        current.append((idx, text, tokens))
        current_tokens += tokens

    if current:
        batches.append(current)
    return batches


def _is_transient_provider_error(exc: BaseException) -> bool:
    if isinstance(
        exc,
        (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError),
    ):
        return True
    if isinstance(exc, openai.APIStatusError):
        return exc.status_code in {408, 429, 500, 502, 503, 504}
    return isinstance(exc, TimeoutError)


class OpenAIEmbedder:
    """Async Embedder adapter backed by langchain_openai.OpenAIEmbeddings."""

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str = "text-embedding-3-small",
        model_version: str = "v1",
        dim: int = 1536,
        base_url: str = "",
        batch_size: int = 64,
        max_batch_tokens: int = 20_000,
        concurrency: int = 2,
        timeout_seconds: float = 30.0,
        cost_per_1m_tokens: float = 0.02,
        client: _LangChainEmbeddingsBackend | None = None,
    ) -> None:
        if dim <= 0:
            raise PermanentIngestionError("EMBEDDING_CONFIG_ERROR", "EMBEDDING_DIM must be > 0.")

        clean_key = api_key.strip()
        clean_base_url = base_url.strip()
        if client is None and not clean_key and not clean_base_url:
            raise PermanentIngestionError(
                "EMBEDDING_CONFIG_ERROR",
                "EMBEDDING_API_KEY or LLM_API_KEY must be set for OpenAI embeddings.",
            )

        self.raw_model = model_name
        self.model_version = model_version
        self.model = make_embedding_model_id("openai", model_name, model_version)
        self.dim = dim
        self._batch_size = batch_size
        self._max_batch_tokens = max_batch_tokens
        self._concurrency = max(1, concurrency)
        self._cost_per_1m_tokens = max(0.0, cost_per_1m_tokens)

        if client is not None:
            self._client = client
        else:
            kwargs: dict[str, Any] = {
                "model": model_name,
                "api_key": SecretStr(clean_key or "local-endpoint"),
                "request_timeout": timeout_seconds,
                "max_retries": 0,  # handled explicitly by tenacity with transient classification
            }
            if clean_base_url:
                kwargs["base_url"] = clean_base_url
            if model_name.startswith("text-embedding-3-"):
                kwargs["dimensions"] = dim
            self._client = OpenAIEmbeddings(**kwargs)

    async def _embed_single_batch(
        self,
        batch: list[tuple[int, str, int]],
        semaphore: asyncio.Semaphore,
    ) -> tuple[list[tuple[int, list[float]]], int, int]:
        texts = [item[1] for item in batch]
        batch_tokens = sum(item[2] for item in batch)
        attempts = 0
        start = time.monotonic()

        async with semaphore:
            try:
                async for attempt in AsyncRetrying(
                    retry=retry_if_exception(_is_transient_provider_error),
                    stop=stop_after_attempt(3),
                    wait=wait_exponential_jitter(multiplier=0.5, max=8.0, jitter=0.5),
                    reraise=True,
                ):
                    with attempt:
                        attempts += 1
                        raw_vectors = await self._client.aembed_documents(texts)
            except PermanentIngestionError:
                raise
            except openai.RateLimitError as exc:
                raise TransientIngestionError(
                    "EMBEDDING_RATE_LIMITED",
                    "Embedding provider rate limit reached; retrying.",
                ) from exc
            except (
                openai.APITimeoutError,
                openai.APIConnectionError,
                openai.InternalServerError,
                TimeoutError,
            ) as exc:
                raise TransientIngestionError(
                    "EMBEDDING_UNAVAILABLE",
                    f"Temporary embedding provider error ({type(exc).__name__}).",
                ) from exc
            except openai.APIStatusError as exc:
                if _is_transient_provider_error(exc):
                    raise TransientIngestionError(
                        "EMBEDDING_UNAVAILABLE",
                        f"Temporary embedding provider status ({exc.status_code}).",
                    ) from exc
                raise PermanentIngestionError(
                    "EMBEDDING_FAILED",
                    f"Embedding provider rejected request ({exc.status_code}).",
                ) from exc
            except Exception as exc:
                raise PermanentIngestionError(
                    "EMBEDDING_FAILED",
                    f"Embedding request failed ({type(exc).__name__}).",
                ) from exc

        validated = validate_vectors(
            raw_vectors,
            expected_count=len(batch),
            expected_dim=self.dim,
        )
        latency_ms = round((time.monotonic() - start) * 1000, 1)
        estimated_cost_usd = round((batch_tokens / 1_000_000) * self._cost_per_1m_tokens, 8)
        logger.info(
            "embedding_batch_completed",
            provider="openai",
            model=self.model,
            dim=self.dim,
            chunk_count=len(batch),
            total_tokens=batch_tokens,
            retries=max(0, attempts - 1),
            latency_ms=latency_ms,
            estimated_cost_usd=estimated_cost_usd,
        )
        indexed = [(batch[pos][0], validated[pos]) for pos in range(len(batch))]
        return indexed, batch_tokens, max(0, attempts - 1)

    async def embed(
        self,
        texts: list[str],
        *,
        token_counts: list[int] | None = None,
    ) -> list[list[float]]:
        """Embed texts in bounded concurrent batches and return ordered validated vectors."""
        if not texts:
            return []

        batches = pack_embedding_batches(
            texts,
            max_batch_size=self._batch_size,
            max_batch_tokens=self._max_batch_tokens,
            token_counts=token_counts,
        )
        semaphore = asyncio.Semaphore(self._concurrency)
        results = await asyncio.gather(
            *(self._embed_single_batch(batch, semaphore) for batch in batches)
        )

        ordered: list[list[float] | None] = [None] * len(texts)
        for indexed_vecs, _tokens, _retries in results:
            for idx, vec in indexed_vecs:
                ordered[idx] = vec

        return [vec for vec in ordered if vec is not None]


class FastEmbedEmbedder:
    """Bounded local CPU ONNX Embedder adapter backed by fastembed.TextEmbedding."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_FASTEMBED_EMBEDDING_MODEL,
        model_version: str = "v1",
        dim: int = DEFAULT_FASTEMBED_EMBEDDING_DIM,
        cache_dir: str | None = None,
        local_files_only: bool = False,
        batch_size: int = 64,
        threads: int = 2,
        encoder_factory: Callable[[], _TextEmbeddingBackend] | None = None,
    ) -> None:
        clean_model = model_name.strip()
        if not clean_model:
            raise PermanentIngestionError(
                "EMBEDDING_CONFIG_ERROR",
                "EMBEDDING_MODEL must not be empty for FastEmbed embeddings.",
            )
        if dim <= 0:
            raise PermanentIngestionError("EMBEDDING_CONFIG_ERROR", "EMBEDDING_DIM must be > 0.")
        expected_dim = FASTEMBED_EMBEDDING_MODEL_DIMS.get(clean_model)
        if expected_dim is None:
            raise PermanentIngestionError(
                "EMBEDDING_CONFIG_ERROR",
                f"Unsupported FastEmbed embedding model {clean_model!r}.",
            )
        if dim != expected_dim:
            raise PermanentIngestionError(
                "EMBEDDING_CONFIG_ERROR",
                f"EMBEDDING_DIM={dim} does not match {clean_model!r} (expected {expected_dim}).",
            )
        if batch_size < 1:
            raise PermanentIngestionError(
                "EMBEDDING_CONFIG_ERROR",
                "EMBEDDING_BATCH_SIZE must be >= 1.",
            )
        if threads < 1:
            raise PermanentIngestionError(
                "EMBEDDING_CONFIG_ERROR",
                "EMBEDDING_THREADS must be >= 1.",
            )

        self.raw_model = clean_model
        self.model_version = model_version
        self.model = make_embedding_model_id("fastembed", clean_model, model_version)
        self.dim = dim
        self._cache_dir = cache_dir.strip() if cache_dir else None
        self._local_files_only = local_files_only
        self._batch_size = batch_size
        self._threads = threads
        self._encoder_factory = encoder_factory or self._default_encoder_factory

        self._model: _TextEmbeddingBackend | None = None
        self._init_lock = threading.Lock()
        self._closing = False
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="documind-embed",
        )

    def _default_encoder_factory(self) -> _TextEmbeddingBackend:
        from fastembed import TextEmbedding

        return TextEmbedding(
            model_name=self.raw_model,
            cache_dir=self._cache_dir,
            threads=self._threads,
            providers=["CPUExecutionProvider"],
            lazy_load=False,
            local_files_only=self._local_files_only,
        )

    def _ensure_loaded_sync(self) -> _TextEmbeddingBackend:
        """Load the FastEmbed ONNX model once and reuse it across requests."""
        existing = self._model
        if existing is not None:
            return existing

        with self._init_lock:
            if self._model is None:
                try:
                    self._model = self._encoder_factory()
                except PermanentIngestionError:
                    raise
                except Exception as exc:
                    raise PermanentIngestionError(
                        "EMBEDDING_INIT_FAILED",
                        f"Failed to initialize local FastEmbed model {self.raw_model!r} "
                        f"({type(exc).__name__}).",
                    ) from exc
            return self._model

    def _embed_batch_sync(self, batch: list[str]) -> list[list[float]]:
        model = self._ensure_loaded_sync()
        try:
            raw_iter = model.embed(batch, batch_size=self._batch_size)
            raw_list = list(raw_iter)
        except PermanentIngestionError:
            raise
        except Exception as exc:
            raise PermanentIngestionError(
                "EMBEDDING_FAILED",
                f"Local embedding inference failed ({type(exc).__name__}).",
            ) from exc

        vectors: list[list[float]] = []
        for item in raw_list:
            try:
                vectors.append([float(val) for val in item])
            except (TypeError, ValueError) as exc:
                raise PermanentIngestionError(
                    "INVALID_EMBEDDING",
                    f"Malformed embedding vector from FastEmbed ({type(exc).__name__}).",
                ) from exc

        return validate_vectors(
            vectors,
            expected_count=len(batch),
            expected_dim=self.dim,
        )

    async def embed(
        self,
        texts: list[str],
        *,
        token_counts: list[int] | None = None,
    ) -> list[list[float]]:
        """Embed texts locally in ordered batches without blocking the asyncio event loop."""
        del token_counts  # local FastEmbed batches by item count rather than API token billing
        if self._closing:
            raise PermanentIngestionError(
                "EMBEDDING_UNAVAILABLE",
                "Local FastEmbed embedder is shutting down.",
            )
        if not texts:
            return []
        for idx, item in enumerate(texts):
            if not isinstance(item, str):
                raise PermanentIngestionError(
                    "INVALID_EMBEDDING",
                    f"Embedding input at index {idx} must be a string.",
                )

        loop = asyncio.get_running_loop()
        ordered: list[list[float]] = []
        for start_idx in range(0, len(texts), self._batch_size):
            batch = texts[start_idx : start_idx + self._batch_size]
            started = time.monotonic()
            validated = await loop.run_in_executor(self._executor, self._embed_batch_sync, batch)
            latency_ms = round((time.monotonic() - started) * 1000, 1)
            logger.info(
                "embedding_batch_completed",
                provider="fastembed",
                model=self.model,
                dim=self.dim,
                chunk_count=len(batch),
                retries=0,
                latency_ms=latency_ms,
                estimated_cost_usd=0.0,
            )
            ordered.extend(validated)
        return ordered

    async def aclose(self) -> None:
        """Shut down the dedicated ONNX worker thread pool."""
        self._closing = True
        self._executor.shutdown(wait=False, cancel_futures=True)


def build_embedder(settings: Settings) -> Embedder:
    """Construct the active Embedder adapter from validated Settings."""
    if settings.embedding_provider == "fake":
        if settings.environment == "production":
            raise PermanentIngestionError(
                "EMBEDDING_CONFIG_ERROR",
                "Fake embedder is forbidden in production.",
            )
        return FakeEmbedder(
            model=make_embedding_model_id(
                "fake", settings.embedding_model, settings.embedding_model_version
            ),
            dim=settings.embedding_dim,
        )

    if settings.embedding_provider == "fastembed":
        return FastEmbedEmbedder(
            model_name=settings.embedding_model,
            model_version=settings.embedding_model_version,
            dim=settings.embedding_dim,
            cache_dir=settings.effective_embedding_cache_dir,
            local_files_only=settings.effective_embedding_local_files_only,
            batch_size=settings.embedding_batch_size,
            threads=settings.embedding_threads,
        )

    if settings.embedding_provider == "openai":
        return OpenAIEmbedder(
            api_key=settings.effective_embedding_api_key,
            model_name=settings.embedding_model,
            model_version=settings.embedding_model_version,
            dim=settings.embedding_dim,
            base_url=settings.embedding_base_url,
            batch_size=settings.embedding_batch_size,
            max_batch_tokens=settings.embedding_max_batch_tokens,
            concurrency=settings.embedding_concurrency,
            timeout_seconds=settings.embedding_timeout_seconds,
            cost_per_1m_tokens=settings.embedding_cost_per_1m_tokens,
        )

    raise PermanentIngestionError(
        "EMBEDDING_CONFIG_ERROR",
        f"Unsupported embedding provider: {settings.embedding_provider!r}.",
    )
