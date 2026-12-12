"""Unit tests for OpenAILLM adapter, allowlist mappings, concurrency, timeout, and errors."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import httpx
import openai
import pytest
from langchain_openai import ChatOpenAI

from documind.core.errors import ServiceUnavailableError
from documind.core.settings import (
    ALLOWLISTED_OPENAI_MODEL_ENCODINGS,
    OFFICIAL_GROQ_BASE_URL,
    Settings,
)
from documind.domain.fakes import FakeLLM
from documind.domain.models import LLMUsageDTO
from documind.domain.ports import LLM
from documind.rag.llm import OpenAILLM, build_llm, build_rewrite_llm, get_model_encoding


class _StubChatBackend:
    """In-memory deterministic LangChain ChatModel stub with concurrency tracking."""

    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []
        self.in_flight = 0
        self.max_in_flight = 0

    async def ainvoke(self, input: Any, **kwargs: Any) -> Any:
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        self.calls.append({"messages": input, "kwargs": dict(kwargs)})
        try:
            return await self._handler(input, len(self.calls), kwargs)
        finally:
            self.in_flight -= 1

    async def astream(self, input: Any, **kwargs: Any) -> Any:
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        self.calls.append({"messages": input, "kwargs": dict(kwargs)})
        try:
            chunks = await self._handler(input, len(self.calls), kwargs)
            if hasattr(chunks, "__aiter__"):
                async for chunk in chunks:
                    yield chunk
            else:
                for chunk in chunks:
                    yield chunk
        finally:
            self.in_flight -= 1


@pytest.mark.parametrize(
    "model_name,expected_encoding", sorted(ALLOWLISTED_OPENAI_MODEL_ENCODINGS.items())
)
async def test_allowlisted_models_encoding_and_completion_contract(
    model_name: str,
    expected_encoding: str,
) -> None:
    assert get_model_encoding(model_name) == expected_encoding

    async def _ok(_msgs: Any, _num: int, kwargs: dict[str, Any]) -> Any:
        assert kwargs.get("n") == 1
        assert "tools" not in kwargs
        assert kwargs.get("max_tokens") == 1024
        return SimpleNamespace(
            content="Grounded answer [1].",
            usage_metadata={"input_tokens": 110, "output_tokens": 12, "total_tokens": 122},
            response_metadata={"finish_reason": "stop"},
        )

    backend = _StubChatBackend(_ok)
    adapter = OpenAILLM(
        api_key="sk-test-never-logged",
        model=model_name,
        environment="production",
        client=backend,
    )
    assert isinstance(adapter, LLM)
    res = await adapter.complete_with_usage(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}],
        model=model_name,
        timeout=15.0,
        max_tokens=1024,
    )
    assert res.content == "Grounded answer [1]."
    assert res.model == model_name
    assert res.usage == LLMUsageDTO(prompt_tokens=110, completion_tokens=12, total_tokens=122)
    assert res.finish_reason == "stop"
    assert len(backend.calls) == 1

    plain = await adapter.complete(
        [{"role": "user", "content": "q"}], model=model_name, timeout=15.0
    )
    assert plain == "Grounded answer [1]."


def test_unknown_model_and_production_guards_rejected() -> None:
    with pytest.raises(ValueError, match="ALLOWLISTED_OPENAI_MODEL_ENCODINGS"):
        get_model_encoding("unknown-model-xyz")

    with pytest.raises(ServiceUnavailableError) as bad_model:
        OpenAILLM(
            api_key="sk-test",
            model="custom-model",
            environment="production",
            client=_StubChatBackend(lambda *_a: None),
        )
    assert bad_model.value.code == "LLM_CONFIG_ERROR"

    with pytest.raises(ServiceUnavailableError) as bad_proxy:
        OpenAILLM(
            api_key="sk-test",
            model="gpt-4o-mini",
            base_url="https://proxy.example.com/v1",
            environment="production",
            allow_unverified_proxy_in_prod=False,
            client=_StubChatBackend(lambda *_a: None),
        )
    assert bad_proxy.value.code == "LLM_CONFIG_ERROR"

    with pytest.raises(ServiceUnavailableError) as missing_key:
        OpenAILLM(api_key="   ", model="gpt-4o-mini", environment="development")
    assert missing_key.value.code == "LLM_UNAVAILABLE"


def test_real_chat_openai_construction_enforces_no_tools_n1_and_no_retries() -> None:
    adapter = OpenAILLM(
        api_key="sk-dummy-offline-construction",
        model="gpt-4o-mini",
        default_max_tokens=1024,
        default_timeout_seconds=20.0,
        environment="production",
    )
    chat_client = adapter._client
    assert isinstance(chat_client, ChatOpenAI)
    assert chat_client.n == 1
    assert chat_client.max_retries == 0
    assert chat_client.max_tokens == 1024
    assert chat_client.request_timeout == 20.0
    payload = chat_client._get_request_payload([], max_tokens=512, n=1)
    assert payload.get("n") == 1
    assert payload.get("tools") is None


async def test_usage_extraction_response_metadata_and_missing_usage() -> None:
    async def _legacy_usage(_msgs: Any, _num: int, _kw: dict[str, Any]) -> Any:
        return SimpleNamespace(
            content="From token_usage [1].",
            usage_metadata=None,
            response_metadata={
                "token_usage": {
                    "prompt_tokens": 80,
                    "completion_tokens": 10,
                    "total_tokens": 90,
                }
            },
        )

    legacy_adapter = OpenAILLM(api_key="sk-test", client=_StubChatBackend(_legacy_usage))
    legacy_res = await legacy_adapter.complete_with_usage([{"role": "user", "content": "hi"}])
    assert legacy_res.usage == LLMUsageDTO(prompt_tokens=80, completion_tokens=10, total_tokens=90)

    async def _missing_usage(_msgs: Any, _num: int, _kw: dict[str, Any]) -> Any:
        return SimpleNamespace(
            content="No usage metadata [1].", usage_metadata=None, response_metadata={}
        )

    missing_adapter = OpenAILLM(api_key="sk-test", client=_StubChatBackend(_missing_usage))
    missing_res = await missing_adapter.complete_with_usage([{"role": "user", "content": "hi"}])
    assert missing_res.usage == LLMUsageDTO(
        prompt_tokens=None,
        completion_tokens=None,
        total_tokens=None,
    )


async def test_concurrency_semaphore_bounds_in_flight_calls() -> None:
    async def _slow_ok(_msgs: Any, num: int, _kw: dict[str, Any]) -> Any:
        await asyncio.sleep(0.03)
        return SimpleNamespace(
            content=f"Reply {num} [1].", usage_metadata=None, response_metadata={}
        )

    backend = _StubChatBackend(_slow_ok)
    adapter = OpenAILLM(api_key="sk-test", concurrency=2, client=backend)
    results = await asyncio.gather(
        *(adapter.complete_with_usage([{"role": "user", "content": f"q{i}"}]) for i in range(5))
    )
    assert len(results) == 5
    assert backend.max_in_flight == 2


async def test_timeout_cancellation_and_no_auto_retry_on_provider_failures(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_key = "sk-super-secret-value-never-expose"
    secret_prompt = "CONFIDENTIAL PROMPT CONTENT"

    # 1. Slow timeout -> 503 LLM_UNAVAILABLE, single call only, semaphore released
    async def _hang(_msgs: Any, _num: int, _kw: dict[str, Any]) -> Any:
        await asyncio.sleep(0.5)
        return SimpleNamespace(content="too late")

    hang_backend = _StubChatBackend(_hang)
    timeout_adapter = OpenAILLM(api_key=secret_key, concurrency=1, client=hang_backend)
    with pytest.raises(ServiceUnavailableError) as timeout_exc:
        await timeout_adapter.complete_with_usage(
            [{"role": "user", "content": secret_prompt}],
            timeout=0.02,
        )
    assert timeout_exc.value.status_code == 503
    assert timeout_exc.value.code == "LLM_UNAVAILABLE"
    assert len(hang_backend.calls) == 1
    assert hang_backend.in_flight == 0

    # Non-positive timeout fails fast prior to touching provider backend
    with pytest.raises(ServiceUnavailableError) as zero_exc:
        await timeout_adapter.complete_with_usage([{"role": "user", "content": "q"}], timeout=0.0)
    assert zero_exc.value.code == "LLM_UNAVAILABLE"
    assert len(hang_backend.calls) == 1

    # 2. Task cancellation propagates CancelledError cleanly and releases semaphore
    started = asyncio.Event()
    release_event = asyncio.Event()

    async def _cancellable(_msgs: Any, num: int, _kw: dict[str, Any]) -> Any:
        if num == 1:
            started.set()
            await release_event.wait()
        return SimpleNamespace(content="ok [1].", usage_metadata=None, response_metadata={})

    cancel_backend = _StubChatBackend(_cancellable)
    cancel_adapter = OpenAILLM(api_key=secret_key, concurrency=1, client=cancel_backend)
    task = asyncio.create_task(
        cancel_adapter.complete_with_usage([{"role": "user", "content": "cancel me"}], timeout=5.0)
    )
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cancel_backend.in_flight == 0
    # Next call succeeds proving semaphore capacity did not leak
    follow = await cancel_adapter.complete_with_usage(
        [{"role": "user", "content": "next"}], timeout=1.0
    )
    assert follow.content == "ok [1]."

    # 3. Provider errors map cleanly to 503 with ZERO retries and ZERO secret/prompt logging
    req: Any = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    resp_429: Any = httpx.Response(429, request=req)
    resp_502: Any = httpx.Response(502, request=req)
    for err in (
        openai.APITimeoutError(request=req),
        openai.APIConnectionError(message=f"failed with {secret_key}", request=req),
        openai.RateLimitError(
            f"rate limited {secret_key} {secret_prompt}",
            response=resp_429,
            body=None,
        ),
        openai.APIStatusError(
            f"server err {secret_key}",
            response=resp_502,
            body=None,
        ),
    ):

        async def _raise(_msgs: Any, _num: int, _kw: dict[str, Any], exc: Exception = err) -> Any:
            raise exc

        err_backend = _StubChatBackend(_raise)
        err_adapter = OpenAILLM(api_key=secret_key, client=err_backend)
        with caplog.at_level(logging.WARNING), pytest.raises(ServiceUnavailableError) as mapped:
            await err_adapter.complete_with_usage([{"role": "user", "content": secret_prompt}])
        assert mapped.value.status_code == 503
        assert mapped.value.code == "LLM_UNAVAILABLE"
        assert len(err_backend.calls) == 1  # zero automatic retries
        assert secret_key not in str(mapped.value)
        assert secret_prompt not in str(mapped.value)

    assert secret_key not in caplog.text
    assert secret_prompt not in caplog.text


def test_build_llm_factory_defaults_to_fake_and_respects_production_guards() -> None:
    dev_settings = Settings(
        _env_file=None,
        database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
        jwt_secret="super-secret-jwt-key",
    )
    fake = build_llm(dev_settings)
    assert isinstance(fake, FakeLLM)

    prod_settings = Settings(
        _env_file=None,
        environment="production",
        database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
        jwt_secret="unit_test_production_jwt_secret_value_32_plus",
        llm_provider="openai",
        llm_api_key="sk-dummy-build-test",
        llm_answer_model="gpt-4o-mini",
        allowed_origins=["https://app.documind.example.com"],
        object_store_access_key="test-access-key",
        object_store_secret_key="test-secret-key",
    )
    prod_llm = build_llm(prod_settings)
    assert isinstance(prod_llm, OpenAILLM)

    prod_rewrite_llm = build_rewrite_llm(prod_settings)
    assert isinstance(prod_rewrite_llm, OpenAILLM)
    assert isinstance(build_rewrite_llm(dev_settings), FakeLLM)


async def test_openai_stream_with_usage_separate_chunk_timeouts_cancel_and_errors(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_key = "sk-stream-secret-9999"
    secret_prompt = "CONFIDENTIAL_STREAM_TOKEN"

    # 1. Deltas + separate final empty-delta usage chunk (stream_options={"include_usage": True})
    async def _stream_ok(_msgs: Any, _num: int, kwargs: dict[str, Any]) -> list[Any]:
        assert kwargs.get("n") == 1
        assert kwargs.get("stream_options") == {"include_usage": True}
        assert "tools" not in kwargs
        return [
            SimpleNamespace(content="Grounded ", usage_metadata=None, response_metadata={}),
            SimpleNamespace(content="answer [1].", usage_metadata=None, response_metadata={}),
            SimpleNamespace(
                content="",
                usage_metadata={"input_tokens": 90, "output_tokens": 14, "total_tokens": 104},
                response_metadata={"finish_reason": "stop"},
            ),
        ]

    ok_backend = _StubChatBackend(_stream_ok)
    ok_adapter = OpenAILLM(api_key=secret_key, client=ok_backend)
    received = [
        chunk
        async for chunk in ok_adapter.stream_with_usage(
            [{"role": "user", "content": "q"}],
            model="gpt-4o-mini",
            timeout=10.0,
            max_tokens=256,
            idle_timeout=5.0,
        )
    ]
    assert "".join(c.delta for c in received) == "Grounded answer [1]."
    assert received[-1].delta == ""
    assert received[-1].usage == LLMUsageDTO(
        prompt_tokens=90, completion_tokens=14, total_tokens=104
    )
    assert received[-1].finish_reason == "stop"
    assert len(ok_backend.calls) == 1

    # 2. Idle timeout aborts stalled stream without hanging
    async def _stalled(_msgs: Any, _num: int, _kwargs: dict[str, Any]) -> Any:
        async def _gen() -> AsyncIterator[Any]:
            yield SimpleNamespace(content="first ", usage_metadata=None, response_metadata={})
            await asyncio.sleep(0.5)
            yield SimpleNamespace(content="never", usage_metadata=None, response_metadata={})

        return _gen()

    idle_adapter = OpenAILLM(api_key=secret_key, client=_StubChatBackend(_stalled))
    collected: list[str] = []
    with pytest.raises(ServiceUnavailableError) as idle_exc:
        async for chunk in idle_adapter.stream_with_usage(
            [{"role": "user", "content": "q"}],
            timeout=2.0,
            idle_timeout=0.05,
        ):
            collected.append(chunk.delta)
    assert idle_exc.value.code == "LLM_UNAVAILABLE"
    assert collected == ["first "]

    # 3. Total timeout aborts stream even when chunks trickle before idle timeout
    async def _slow_total(_msgs: Any, _num: int, _kwargs: dict[str, Any]) -> Any:
        async def _gen() -> AsyncIterator[Any]:
            for i in range(10):
                await asyncio.sleep(0.03)
                yield SimpleNamespace(content=f"w{i} ", usage_metadata=None, response_metadata={})

        return _gen()

    total_adapter = OpenAILLM(api_key=secret_key, client=_StubChatBackend(_slow_total))
    with pytest.raises(ServiceUnavailableError) as total_exc:
        async for _chunk in total_adapter.stream_with_usage(
            [{"role": "user", "content": "q"}],
            timeout=0.07,
            idle_timeout=5.0,
        ):
            pass
    assert total_exc.value.code == "LLM_UNAVAILABLE"

    # 4. Mid-stream cancellation releases semaphore cleanly
    started = asyncio.Event()

    async def _wait_stream(_msgs: Any, _num: int, _kwargs: dict[str, Any]) -> Any:
        async def _gen() -> AsyncIterator[Any]:
            started.set()
            yield SimpleNamespace(content="partial ", usage_metadata=None, response_metadata={})
            await asyncio.sleep(5.0)

        return _gen()

    cancel_backend = _StubChatBackend(_wait_stream)
    cancel_adapter = OpenAILLM(api_key=secret_key, concurrency=1, client=cancel_backend)

    async def _consume() -> None:
        async for _c in cancel_adapter.stream_with_usage(
            [{"role": "user", "content": "cancel"}], timeout=5.0
        ):
            pass

    task = asyncio.create_task(_consume())
    await started.wait()
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cancel_backend.in_flight == 0

    # 5. Mid-stream provider errors map cleanly with zero retries and no secret leaks
    req: Any = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    resp_502: Any = httpx.Response(502, request=req)

    async def _mid_error(_msgs: Any, _num: int, _kwargs: dict[str, Any]) -> Any:
        async def _gen() -> AsyncIterator[Any]:
            yield SimpleNamespace(content="half ", usage_metadata=None, response_metadata={})
            raise openai.APIStatusError(
                f"upstream err {secret_key} {secret_prompt}",
                response=resp_502,
                body=None,
            )

        return _gen()

    err_backend = _StubChatBackend(_mid_error)
    err_adapter = OpenAILLM(api_key=secret_key, client=err_backend)
    with caplog.at_level(logging.WARNING), pytest.raises(ServiceUnavailableError) as mapped:
        async for _c in err_adapter.stream_with_usage(
            [{"role": "user", "content": secret_prompt}], timeout=5.0
        ):
            pass
    assert mapped.value.status_code == 503
    assert len(err_backend.calls) == 1
    assert secret_key not in str(mapped.value)
    assert secret_key not in caplog.text
    assert secret_prompt not in caplog.text


async def test_groq_provider_factory_config_errors_streaming_and_rate_limits(
    caplog: pytest.LogCaptureFixture,
) -> None:
    groq_secret = "gsk-secret-value-never-expose-12345"
    secret_prompt = "CONFIDENTIAL_GROQ_PROMPT"

    # 1. Missing GROQ_API_KEY raises explicit LLM_CONFIG_ERROR
    missing_key_settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
        jwt_secret="super-secret-jwt-key",
        llm_provider="groq",
        groq_api_key="   ",
    )
    with pytest.raises(ServiceUnavailableError) as cfg_err:
        build_llm(missing_key_settings)
    assert cfg_err.value.status_code == 503
    assert cfg_err.value.code == "LLM_CONFIG_ERROR"

    with pytest.raises(ServiceUnavailableError) as rw_cfg_err:
        build_rewrite_llm(missing_key_settings)
    assert rw_cfg_err.value.code == "LLM_CONFIG_ERROR"

    # 2. Provider factory constructs ChatOpenAI pointed at Groq official OpenAI-compatible URL
    groq_settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        environment="production",
        database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
        jwt_secret="unit_test_production_jwt_secret_value_32_plus",
        llm_provider="groq",
        groq_api_key=groq_secret,
        embedding_provider="openai",
        allowed_origins=["https://app.documind.example.com"],
        object_store_access_key="test-access-key",
        object_store_secret_key="test-secret-key",
    )
    answer_llm = build_llm(groq_settings)
    rewrite_llm = build_rewrite_llm(groq_settings)
    assert isinstance(answer_llm, OpenAILLM)
    assert isinstance(rewrite_llm, OpenAILLM)
    assert answer_llm._provider == "groq"
    assert isinstance(answer_llm._client, ChatOpenAI)
    assert answer_llm._client.model_name == "openai/gpt-oss-120b"
    assert answer_llm._client.openai_api_base == OFFICIAL_GROQ_BASE_URL
    assert answer_llm._client.n == 1
    assert answer_llm._client.max_retries == 0
    assert isinstance(rewrite_llm._client, ChatOpenAI)
    assert rewrite_llm._client.model_name == "openai/gpt-oss-20b"
    assert rewrite_llm._client.temperature == 0.0

    # 3. Streaming extracts standard & x_groq.usage cleanly, sets reasoning bounds on gpt-oss,
    #    and ignores non-text reasoning content blocks
    async def _groq_stream(_msgs: Any, _num: int, kwargs: dict[str, Any]) -> list[Any]:
        assert kwargs.get("n") == 1
        assert kwargs.get("stream_options") == {"include_usage": True}
        assert kwargs.get("extra_body") == {
            "reasoning_effort": "low",
            "include_reasoning": False,
        }
        return [
            SimpleNamespace(
                content=[
                    {"type": "reasoning", "text": "hidden chain of thought"},
                    {"type": "text", "text": "Groq "},
                ],
                usage_metadata=None,
                response_metadata={},
            ),
            SimpleNamespace(content="response [1].", usage_metadata=None, response_metadata={}),
            SimpleNamespace(
                content="",
                usage_metadata=None,
                response_metadata={
                    "finish_reason": "stop",
                    "x_groq": {
                        "usage": {
                            "prompt_tokens": 55,
                            "completion_tokens": 9,
                            "total_tokens": 64,
                        }
                    },
                },
            ),
        ]

    stream_adapter = OpenAILLM(
        api_key=groq_secret,
        model="openai/gpt-oss-120b",
        base_url=OFFICIAL_GROQ_BASE_URL,
        provider_name="groq",
        client=_StubChatBackend(_groq_stream),
    )
    chunks = [
        c
        async for c in stream_adapter.stream_with_usage(
            [{"role": "user", "content": "q"}],
            model="openai/gpt-oss-120b",
            timeout=10.0,
        )
    ]
    assert "".join(c.delta for c in chunks) == "Groq response [1]."
    assert chunks[-1].usage == LLMUsageDTO(prompt_tokens=55, completion_tokens=9, total_tokens=64)

    # 4. Upstream 429 RateLimitError maps safely to 503 with Retry-After and zero secret leakage
    req: Any = httpx.Request("POST", f"{OFFICIAL_GROQ_BASE_URL}/chat/completions")
    resp_429: Any = httpx.Response(429, headers={"retry-after": "12"}, request=req)

    async def _raise_429(_msgs: Any, _num: int, _kw: dict[str, Any]) -> Any:
        raise openai.RateLimitError(
            f"Groq rate limit {groq_secret} {secret_prompt}",
            response=resp_429,
            body=None,
        )

    rl_adapter = OpenAILLM(
        api_key=groq_secret,
        model="openai/gpt-oss-120b",
        base_url=OFFICIAL_GROQ_BASE_URL,
        provider_name="groq",
        client=_StubChatBackend(_raise_429),
    )
    with caplog.at_level(logging.WARNING), pytest.raises(ServiceUnavailableError) as rl_exc:
        await rl_adapter.complete_with_usage([{"role": "user", "content": secret_prompt}])
    assert rl_exc.value.status_code == 503
    assert rl_exc.value.code == "LLM_UNAVAILABLE"
    assert rl_exc.value.detail == {"retry_after": 12}
    assert groq_secret not in str(rl_exc.value)
    assert groq_secret not in caplog.text
    assert secret_prompt not in caplog.text
