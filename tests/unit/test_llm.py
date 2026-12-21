"""Unit tests for the LLM layer (Step 9): service, fake provider, Gemini mapping.

No network: a configurable stub provider drives every branch of the LLM service,
and Gemini's request/response handling is exercised with a fake httpx transport.
"""

from __future__ import annotations

import httpx
import pytest

from app.core.config import Settings, get_settings
from app.llm.base import (
    LLMPermanentError,
    LLMResponse,
    LLMResponseError,
    LLMTransientError,
    Message,
    TokenUsage,
)
from app.llm.fake import FakeLLMProvider
from app.llm.gemini import GeminiLLMProvider
from app.llm.service import LLMService


def _msgs() -> list[Message]:
    return [
        Message(role="system", content="You are helpful."),
        Message(role="user", content="What is X?"),
    ]


class _StubProvider:
    name = "stub"
    model = "stub-model"

    def __init__(self, *, text="answer", raises=None, calls_before_ok=0) -> None:
        self._text = text
        self._raises = raises
        self._calls_before_ok = calls_before_ok
        self.calls = 0

    async def generate(self, messages):
        self.calls += 1
        if self._raises is not None and self.calls <= self._calls_before_ok:
            raise self._raises
        if self._raises is not None and self._calls_before_ok == 0:
            raise self._raises
        return LLMResponse(
            text=self._text, model=self.model, provider=self.name,
            usage=TokenUsage(input_tokens=3, output_tokens=2, total_tokens=5),
        )


# --------------------------------------------------------------- happy path
async def test_successful_generation() -> None:
    svc = LLMService(_StubProvider(text="hello world"))
    result = await svc.generate(_msgs())
    assert result.text == "hello world"
    assert result.provider == "stub"
    assert result.usage.total_tokens == 5


async def test_empty_messages_rejected() -> None:
    svc = LLMService(_StubProvider())
    with pytest.raises(LLMResponseError):
        await svc.generate([])


# --------------------------------------------------------------- validation
async def test_empty_provider_text_rejected() -> None:
    svc = LLMService(_StubProvider(text="   "))
    with pytest.raises(LLMResponseError):
        await svc.generate(_msgs())


async def test_non_llmresponse_rejected() -> None:
    class Bad:
        name = "bad"
        model = "bad"

        async def generate(self, messages):
            return "just a string"

    svc = LLMService(Bad())
    with pytest.raises(LLMResponseError):
        await svc.generate(_msgs())


async def test_text_is_stripped() -> None:
    svc = LLMService(_StubProvider(text="  padded answer  "))
    result = await svc.generate(_msgs())
    assert result.text == "padded answer"


# --------------------------------------------------------------- error classification
async def test_permanent_failure_not_retried() -> None:
    stub = _StubProvider(raises=LLMPermanentError("bad key"))
    svc = LLMService(stub)
    with pytest.raises(LLMPermanentError):
        await svc.generate(_msgs())
    assert stub.calls == 1


async def test_transient_failure_retried_then_succeeds(monkeypatch) -> None:
    monkeypatch.setenv("LLM_MAX_RETRIES", "1")
    get_settings.cache_clear()
    try:
        stub = _StubProvider(raises=LLMTransientError("timeout"), calls_before_ok=1)
        svc = LLMService(stub)
        result = await svc.generate(_msgs())
        assert result.text == "answer"
        assert stub.calls == 2  # one retry
    finally:
        get_settings.cache_clear()


async def test_transient_failure_exhausts_retries_and_raises(monkeypatch) -> None:
    monkeypatch.setenv("LLM_MAX_RETRIES", "1")
    get_settings.cache_clear()
    try:
        stub = _StubProvider(raises=LLMTransientError("503"))
        svc = LLMService(stub)
        with pytest.raises(LLMTransientError):
            await svc.generate(_msgs())
        assert stub.calls == 2  # initial + one retry, then surface
    finally:
        get_settings.cache_clear()


async def test_no_retry_when_max_retries_zero(monkeypatch) -> None:
    monkeypatch.setenv("LLM_MAX_RETRIES", "0")
    get_settings.cache_clear()
    try:
        stub = _StubProvider(raises=LLMTransientError("429"))
        svc = LLMService(stub)
        with pytest.raises(LLMTransientError):
            await svc.generate(_msgs())
        assert stub.calls == 1
    finally:
        get_settings.cache_clear()


# --------------------------------------------------------------- fake provider
async def test_fake_provider_is_deterministic_and_cites_sources() -> None:
    fp = FakeLLMProvider()
    messages = [
        Message(role="system", content="sys"),
        Message(role="user", content="<<<S1_START>>>\nx\n<<<S1_END>>>\n<<<S2_START>>>\ny\n<<<S2_END>>>"),
    ]
    a = await fp.generate(messages)
    b = await fp.generate(messages)
    assert a.text == b.text
    assert "[S1]" in a.text and "[S2]" in a.text
    assert fp.call_count == 2


async def test_fake_provider_no_sources_gives_insufficient_answer() -> None:
    fp = FakeLLMProvider()
    resp = await fp.generate([Message(role="user", content="no context here")])
    assert "enough information" in resp.text.lower()


async def test_fake_provider_scripted_and_error() -> None:
    fp = FakeLLMProvider()
    fp.scripted_response = "scripted"
    assert (await fp.generate(_msgs())).text == "scripted"

    fp2 = FakeLLMProvider()
    fp2.raise_error = LLMTransientError("boom")
    with pytest.raises(LLMTransientError):
        await fp2.generate(_msgs())


# --------------------------------------------------------------- gemini mapping
def _gemini_provider() -> GeminiLLMProvider:
    return GeminiLLMProvider(
        api_key="test-key",
        model="gemini-2.0-flash",
        timeout_seconds=5,
        max_output_tokens=256,
        temperature=0.2,
    )


def test_gemini_requires_api_key() -> None:
    with pytest.raises(LLMPermanentError):
        GeminiLLMProvider(
            api_key="", model="m", timeout_seconds=5,
            max_output_tokens=10, temperature=0.2,
        )


def test_gemini_builds_payload_with_system_and_generation_config() -> None:
    p = _gemini_provider()
    payload = p._build_payload(_msgs())
    assert payload["system_instruction"]["parts"][0]["text"] == "You are helpful."
    assert payload["contents"][0]["role"] == "user"
    assert payload["generationConfig"]["maxOutputTokens"] == 256
    assert payload["generationConfig"]["temperature"] == 0.2


async def test_gemini_parses_successful_response(monkeypatch) -> None:
    p = _gemini_provider()

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith(":generateContent")
        assert request.headers["x-goog-api-key"] == "test-key"
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": "Grounded "}, {"text": "answer."}]},
                     "finishReason": "STOP"}
                ],
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "candidatesTokenCount": 4,
                    "totalTokenCount": 14,
                },
            },
        )

    transport = httpx.MockTransport(handler)
    orig = httpx.AsyncClient

    def patched(*args, **kwargs):
        kwargs["transport"] = transport
        return orig(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", patched)
    resp = await p.generate(_msgs())
    assert resp.text == "Grounded answer."
    assert resp.finish_reason == "STOP"
    assert resp.usage.total_tokens == 14


async def test_gemini_empty_text_is_invalid_response(monkeypatch) -> None:
    p = _gemini_provider()

    def handler(request):
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "  "}]}}]})

    monkeypatch.setattr(httpx, "AsyncClient", _mock_client(handler))
    with pytest.raises(LLMResponseError):
        await p.generate(_msgs())


async def test_gemini_malformed_body_is_invalid_response(monkeypatch) -> None:
    p = _gemini_provider()

    def handler(request):
        return httpx.Response(200, json={"unexpected": True})

    monkeypatch.setattr(httpx, "AsyncClient", _mock_client(handler))
    with pytest.raises(LLMResponseError):
        await p.generate(_msgs())


async def test_gemini_429_is_transient(monkeypatch) -> None:
    p = _gemini_provider()
    monkeypatch.setattr(httpx, "AsyncClient", _mock_client(lambda r: httpx.Response(429)))
    with pytest.raises(LLMTransientError):
        await p.generate(_msgs())


async def test_gemini_500_is_transient(monkeypatch) -> None:
    p = _gemini_provider()
    monkeypatch.setattr(httpx, "AsyncClient", _mock_client(lambda r: httpx.Response(503)))
    with pytest.raises(LLMTransientError):
        await p.generate(_msgs())


async def test_gemini_401_is_permanent(monkeypatch) -> None:
    p = _gemini_provider()
    monkeypatch.setattr(httpx, "AsyncClient", _mock_client(lambda r: httpx.Response(401)))
    with pytest.raises(LLMPermanentError):
        await p.generate(_msgs())


async def test_gemini_timeout_is_transient(monkeypatch) -> None:
    p = _gemini_provider()

    def handler(request):
        raise httpx.TimeoutException("timed out")

    monkeypatch.setattr(httpx, "AsyncClient", _mock_client(handler))
    with pytest.raises(LLMTransientError):
        await p.generate(_msgs())


def _mock_client(handler):
    orig = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return orig(*args, **kwargs)

    return factory


# --------------------------------------------------------------- settings validation
def test_settings_gemini_requires_key(monkeypatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(ValueError, match="LLM_API_KEY"):
        Settings()


def test_settings_reject_bad_temperature(monkeypatch) -> None:
    monkeypatch.setenv("LLM_TEMPERATURE", "5")
    with pytest.raises(ValueError, match="LLM_TEMPERATURE"):
        Settings()


def test_settings_reject_zero_timeout(monkeypatch) -> None:
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "0")
    with pytest.raises(ValueError, match="LLM_TIMEOUT_SECONDS"):
        Settings()


# --------------------------------------------------------------- streaming: service
class _StreamStub:
    """Stub provider whose ``stream`` yields chunks, optionally failing first."""

    name = "stream-stub"
    model = "m"

    def __init__(self, *, chunks=None, fail_before=None, fail_after=0) -> None:
        self._chunks = chunks or ["Hello ", "world."]
        self._fail_before = fail_before  # raise on first call, before any chunk
        self._fail_after = fail_after  # raise after N chunks
        self.calls = 0

    def stream(self, messages):
        self.calls += 1
        return self._gen(self.calls)

    async def _gen(self, call_no):
        if self._fail_before is not None and call_no <= 1:
            raise self._fail_before
        for index, chunk in enumerate(self._chunks):
            if self._fail_after and index == self._fail_after:
                raise LLMTransientError("mid-stream drop")
            yield chunk


async def _collect(iterator) -> str:
    return "".join([chunk async for chunk in iterator])


async def test_stream_concatenates_chunks() -> None:
    svc = LLMService(_StreamStub(chunks=["a", "b", "c"]))
    assert await _collect(svc.stream(_msgs())) == "abc"


async def test_stream_empty_messages_rejected() -> None:
    svc = LLMService(_StreamStub())
    with pytest.raises(LLMResponseError):
        await _collect(svc.stream([]))


async def test_stream_retries_transient_failure_before_first_chunk(monkeypatch) -> None:
    monkeypatch.setenv("LLM_MAX_RETRIES", "1")
    get_settings.cache_clear()
    try:
        stub = _StreamStub(fail_before=LLMTransientError("timeout"))
        svc = LLMService(stub)
        assert await _collect(svc.stream(_msgs())) == "Hello world."
        assert stub.calls == 2  # initial + one retry
    finally:
        get_settings.cache_clear()


async def test_stream_does_not_retry_after_output_started(monkeypatch) -> None:
    monkeypatch.setenv("LLM_MAX_RETRIES", "3")
    get_settings.cache_clear()
    try:
        stub = _StreamStub(chunks=["a", "b", "c"], fail_after=1)
        svc = LLMService(stub)
        received: list[str] = []
        with pytest.raises(LLMTransientError):
            async for chunk in svc.stream(_msgs()):
                received.append(chunk)
        # The first chunk was delivered, then the failure surfaced without retry.
        assert received == ["a"]
        assert stub.calls == 1
    finally:
        get_settings.cache_clear()


async def test_stream_permanent_failure_not_retried() -> None:
    stub = _StreamStub(fail_before=LLMPermanentError("bad key"))
    svc = LLMService(stub)
    with pytest.raises(LLMPermanentError):
        await _collect(svc.stream(_msgs()))
    assert stub.calls == 1


# --------------------------------------------------------------- streaming: gemini
def _sse_body(*frames: dict) -> bytes:
    import json

    lines = [f"data: {json.dumps(f)}\n\n" for f in frames]
    return "".join(lines).encode()


async def test_gemini_streams_sse_frames(monkeypatch) -> None:
    p = _gemini_provider()
    body = _sse_body(
        {"candidates": [{"content": {"parts": [{"text": "Grounded "}]}}]},
        {"candidates": [{"content": {"parts": [{"text": "answer."}]}}]},
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith(":streamGenerateContent")
        assert request.url.params.get("alt") == "sse"
        return httpx.Response(200, content=body)

    monkeypatch.setattr(httpx, "AsyncClient", _mock_client(handler))
    assert await _collect(p.stream(_msgs())) == "Grounded answer."


async def test_gemini_stream_skips_malformed_frames(monkeypatch) -> None:
    p = _gemini_provider()
    body = (
        'data: {"unexpected": true}\n\n'
        'data: {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}\n\n'
        ': heartbeat\n\n'
    )

    monkeypatch.setattr(
        httpx, "AsyncClient", _mock_client(lambda r: httpx.Response(200, content=body))
    )
    assert await _collect(p.stream(_msgs())) == "ok"


async def test_gemini_stream_empty_is_invalid_response(monkeypatch) -> None:
    p = _gemini_provider()
    monkeypatch.setattr(
        httpx, "AsyncClient",
        _mock_client(lambda r: httpx.Response(200, content=b"data: [DONE]\n\n")),
    )
    with pytest.raises(LLMResponseError):
        await _collect(p.stream(_msgs()))


async def test_gemini_stream_429_is_transient(monkeypatch) -> None:
    p = _gemini_provider()
    monkeypatch.setattr(
        httpx, "AsyncClient", _mock_client(lambda r: httpx.Response(429, content=b""))
    )
    with pytest.raises(LLMTransientError):
        await _collect(p.stream(_msgs()))


async def test_gemini_stream_401_is_permanent(monkeypatch) -> None:
    p = _gemini_provider()
    monkeypatch.setattr(
        httpx, "AsyncClient", _mock_client(lambda r: httpx.Response(401, content=b""))
    )
    with pytest.raises(LLMPermanentError):
        await _collect(p.stream(_msgs()))
