"""Cross-encoder reranker adapter backed by FastEmbed ONNX Runtime (Phase 5)."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import math
import threading
import time
from collections.abc import Callable, Iterable
from typing import Any, Protocol

from documind.core.logging import get_logger
from documind.core.settings import Settings
from documind.domain.fakes import FakeReranker
from documind.domain.models import RerankerState
from documind.domain.ports import Passage

logger = get_logger(__name__)


class CrossEncoderBackend(Protocol):
    """Minimal synchronous protocol satisfied by fastembed.rerank.cross_encoder.TextCrossEncoder."""

    def rerank(
        self, query: str, documents: Iterable[str], batch_size: int = 64, **kwargs: Any
    ) -> Iterable[float]:
        """Score query against documents sequentially/batched and yield raw float logits."""
        ...


class RerankerUnavailableError(RuntimeError):
    """Raised when the reranker model is unavailable, failed to load, or shutting down."""


class RerankerOverloadedError(RerankerUnavailableError):
    """Raised when bounded active + queued inference capacity is exhausted."""


class RerankerTimeoutError(TimeoutError):
    """Raised when caller wait for reranker inference exceeds configured timeout."""


def logistic_display_score(raw_score: float) -> float:
    """Apply monotonic logistic squashing to raw logit for (0, 1) display ONLY.

    Explicitly NOT a calibrated probability; ranking and thresholds operate on raw scores.
    """
    clipped = max(-60.0, min(60.0, float(raw_score)))
    return 1.0 / (1.0 + math.exp(-clipped))


def _truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars]


class FastEmbedReranker:
    """Bounded-executor, lifecycle-aware FastEmbed ONNX Cross-Encoder reranker."""

    def __init__(
        self,
        *,
        model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2",
        cache_dir: str | None = None,
        local_files_only: bool = False,
        batch_size: int = 16,
        max_chars: int = 4000,
        max_query_chars: int = 1000,
        threads: int = 2,
        max_concurrency: int = 2,
        max_queued: int = 2,
        timeout_seconds: float = 3.0,
        shutdown_timeout_seconds: float = 5.0,
        encoder_factory: Callable[[], CrossEncoderBackend] | None = None,
    ) -> None:
        if batch_size < 1:
            msg = "batch_size must be >= 1"
            raise ValueError(msg)
        if max_concurrency < 1:
            msg = "max_concurrency must be >= 1"
            raise ValueError(msg)
        if max_queued < 0:
            msg = "max_queued must be >= 0"
            raise ValueError(msg)
        if timeout_seconds <= 0.0:
            msg = "timeout_seconds must be > 0"
            raise ValueError(msg)

        self._model_name = model_name
        self._cache_dir = cache_dir.strip() if cache_dir else None
        self._local_files_only = local_files_only
        self._batch_size = batch_size
        self._max_chars = max_chars
        self._max_query_chars = max_query_chars
        self._threads = threads
        self._max_concurrency = max_concurrency
        self._max_queued = max_queued
        self._max_pending = max_concurrency + max_queued
        self._timeout_seconds = timeout_seconds
        self._shutdown_timeout_seconds = shutdown_timeout_seconds
        self._encoder_factory = encoder_factory or self._default_encoder_factory

        self._state: RerankerState = "loading"
        self._last_error: str | None = None
        self._model: CrossEncoderBackend | None = None
        self._state_lock = threading.Lock()
        self._init_lock = threading.Lock()
        self._init_task: asyncio.Task[None] | None = None

        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=self._max_concurrency,
            thread_name_prefix="documind-rerank",
        )
        self._pending_jobs = 0
        self._closing = False

    def _default_encoder_factory(self) -> CrossEncoderBackend:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        return TextCrossEncoder(
            model_name=self._model_name,
            cache_dir=self._cache_dir,
            threads=self._threads,
            providers=["CPUExecutionProvider"],
            lazy_load=False,
            local_files_only=self._local_files_only,
        )

    @property
    def model_name(self) -> str:
        """Configured Hugging Face / FastEmbed model identifier."""
        return self._model_name

    @property
    def state(self) -> RerankerState:
        """Current thread-safe model lifecycle state (loading | ready | failed)."""
        with self._state_lock:
            return self._state

    @property
    def pending_jobs(self) -> int:
        """Current count of active + queued inference jobs awaiting thread completion."""
        return self._pending_jobs

    def status_snapshot(self) -> dict[str, Any]:
        """Return non-sensitive runtime status for readiness and diagnostics."""
        with self._state_lock:
            current_state = self._state
            last_error = self._last_error
        return {
            "status": current_state,
            "provider": "fastembed",
            "model": self._model_name,
            "pending_jobs": self._pending_jobs,
            "max_pending": self._max_pending,
            "last_error": last_error,
        }

    def _read_existing_or_fail(self) -> CrossEncoderBackend | None:
        with self._state_lock:
            if self._state == "ready" and self._model is not None:
                return self._model
            if self._state == "failed":
                raise RerankerUnavailableError(
                    f"Reranker failed initialization ({self._last_error or 'unknown'})."
                )
        return None

    def _ensure_loaded_sync(self) -> CrossEncoderBackend:
        """Load ONNX session once under lock and transition state atomically."""
        existing = self._read_existing_or_fail()
        if existing is not None:
            return existing

        with self._init_lock:
            existing = self._read_existing_or_fail()
            if existing is not None:
                return existing

            started = time.perf_counter()
            try:
                loaded = self._encoder_factory()
            except Exception as exc:
                err_name = type(exc).__name__
                with self._state_lock:
                    self._model = None
                    self._last_error = err_name
                    self._state = "failed"
                logger.error(
                    "reranker_init_failed",
                    model=self._model_name,
                    error_type=err_name,
                )
                raise RerankerUnavailableError(
                    f"Reranker initialization failed ({err_name})."
                ) from exc

            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            with self._state_lock:
                # Publish model reference before marking state ready
                self._model = loaded
                self._last_error = None
                self._state = "ready"
            logger.info(
                "reranker_ready",
                model=self._model_name,
                load_ms=elapsed_ms,
                threads=self._threads,
                max_concurrency=self._max_concurrency,
            )
            return loaded

    async def _preload_runner(self) -> None:
        with contextlib.suppress(RerankerUnavailableError):
            await asyncio.to_thread(self._ensure_loaded_sync)

    async def start_preload(self) -> asyncio.Task[None]:
        """Begin single-flight background warmup without blocking caller startup."""
        with self._state_lock:
            already_terminal = self._state in ("ready", "failed")
        if self._init_task is None:
            if already_terminal:

                async def _noop() -> None:
                    return None

                self._init_task = asyncio.create_task(_noop())
            else:
                self._init_task = asyncio.create_task(self._preload_runner())
        return self._init_task

    async def _await_model_ready(self) -> CrossEncoderBackend:
        with self._state_lock:
            state = self._state
            model = self._model
            last_error = self._last_error

        if state == "ready" and model is not None:
            return model
        if state == "failed":
            raise RerankerUnavailableError(
                f"Reranker unavailable due to previous load failure ({last_error or 'unknown'})."
            )

        init_task = await self.start_preload()
        try:
            await asyncio.wait_for(asyncio.shield(init_task), timeout=self._timeout_seconds)
        except TimeoutError as exc:
            raise RerankerTimeoutError("Timed out waiting for reranker warmup.") from exc

        with self._state_lock:
            if self._state == "ready" and self._model is not None:
                return self._model
            err = self._last_error or "unavailable"
        raise RerankerUnavailableError(f"Reranker failed to initialize ({err}).")

    def _score_sync(
        self,
        model: CrossEncoderBackend,
        query: str,
        docs: list[str],
    ) -> list[float]:
        scores = list(model.rerank(query=query, documents=docs, batch_size=self._batch_size))
        if len(scores) != len(docs):
            msg = f"Reranker returned {len(scores)} scores for {len(docs)} documents"
            raise RuntimeError(msg)
        return [float(s) for s in scores]

    async def rerank(self, query: str, passages: list[Passage], top_n: int) -> list[Passage]:
        """Deduplicate passages and score them with bounded ONNX CPU execution."""
        if self._closing:
            raise RerankerUnavailableError("Reranker is shutting down.")

        cleaned_query = _truncate_text(query.strip(), self._max_query_chars)
        if not cleaned_query or not passages or top_n <= 0:
            return []

        deduped: list[Passage] = []
        seen_ids: set[str] = set()
        for p in passages:
            if p.chunk_id in seen_ids:
                continue
            seen_ids.add(p.chunk_id)
            deduped.append(p)

        model = await self._await_model_ready()

        if self._closing or self._pending_jobs >= self._max_pending:
            raise RerankerOverloadedError("Reranker bounded inference capacity reached.")

        bounded_docs = [_truncate_text(p.text, self._max_chars) for p in deduped]
        loop = asyncio.get_running_loop()
        self._pending_jobs += 1

        try:
            exec_future = loop.run_in_executor(
                self._executor,
                self._score_sync,
                model,
                cleaned_query,
                bounded_docs,
            )
        except Exception:
            self._pending_jobs = max(0, self._pending_jobs - 1)
            raise

        def _release_slot(done_fut: asyncio.Future[list[float]]) -> None:
            # Consume any delayed exception from timed-out worker futures cleanly
            if not done_fut.cancelled():
                with contextlib.suppress(BaseException):
                    _ = done_fut.exception()
            self._pending_jobs = max(0, self._pending_jobs - 1)

        exec_future.add_done_callback(_release_slot)

        try:
            raw_scores = await asyncio.wait_for(
                asyncio.shield(exec_future),
                timeout=self._timeout_seconds,
            )
        except TimeoutError as exc:
            raise RerankerTimeoutError(
                f"Reranker inference timed out after {self._timeout_seconds}s."
            ) from exc

        scored = [
            (
                idx,
                raw_score,
                Passage(
                    chunk_id=passage.chunk_id,
                    text=passage.text,
                    score=raw_score,
                    metadata=passage.metadata,
                ),
            )
            for idx, (passage, raw_score) in enumerate(zip(deduped, raw_scores, strict=True))
        ]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return [item[2] for item in scored[:top_n]]

    async def aclose(self) -> None:
        """Reject new requests, cancel queued work, and allow active ONNX calls to drain."""
        self._closing = True
        if self._init_task is not None and not self._init_task.done():
            with contextlib.suppress(TimeoutError, BaseException):
                await asyncio.wait_for(
                    asyncio.shield(self._init_task),
                    timeout=min(1.0, self._shutdown_timeout_seconds),
                )
        try:
            await asyncio.wait_for(
                asyncio.to_thread(self._shutdown_executor_wait),
                timeout=self._shutdown_timeout_seconds,
            )
        except TimeoutError:
            logger.warning(
                "reranker_shutdown_drain_timeout",
                pending_jobs=self._pending_jobs,
                timeout_seconds=self._shutdown_timeout_seconds,
            )
            self._executor.shutdown(wait=False, cancel_futures=True)

    def _shutdown_executor_wait(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)


def build_reranker(settings: Settings) -> FastEmbedReranker | FakeReranker:
    """Construct configured Reranker adapter cleanly from Settings."""
    if settings.reranker_provider == "fake":
        return FakeReranker()
    return FastEmbedReranker(
        model_name=settings.reranker_model,
        cache_dir=settings.reranker_cache_dir or None,
        local_files_only=settings.reranker_local_files_only,
        batch_size=settings.reranker_batch_size,
        max_chars=settings.reranker_max_chars,
        max_query_chars=settings.reranker_max_query_chars,
        threads=settings.reranker_threads,
        max_concurrency=settings.reranker_max_concurrency,
        max_queued=settings.reranker_max_queued,
        timeout_seconds=settings.reranker_timeout_seconds,
        shutdown_timeout_seconds=settings.reranker_shutdown_timeout_seconds,
    )
