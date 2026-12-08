"""Unit tests for neuroroute.clients."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from neuroroute.cache import CallCache
from neuroroute.clients import (
    BaseLLMClient,
    ClientRegistry,
    GeminiClient,
    GroqClient,
    LLMClientError,
    LLMResponse,
    MockLLMClient,
    create_client_registry,
)
from neuroroute.config import ModelRoleConfig, NeuroRouteConfig, RetryConfig, StorageConfig, load_config


def test_groq_client_retries_429_and_separates_retry_wait() -> None:
    calls = {"count": 0}
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        if calls["count"] == 1:
            return httpx.Response(429, headers={"Retry-After": "1"}, text="rate limit")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "42"}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 3},
            },
        )

    transport = httpx.MockTransport(handler)
    http_client = httpx.Client(transport=transport)
    retry = RetryConfig(timeout_seconds=5.0, max_retries=2, base_backoff_seconds=0.5)
    client = GroqClient("dummy-groq", retry, http_client=http_client, sleep_fn=sleeps.append)

    resp = client.generate("openai/gpt-oss-20b", "What is 6*7?")
    assert resp.text == "42"
    assert resp.tokens_in == 12
    assert resp.tokens_out == 3
    assert resp.retry_wait_ms > 0
    assert resp.latency_ms >= 0
    assert len(sleeps) == 2  # Retry-After sleep + backoff sleep


def test_gemini_client_parses_usage_and_json_mode() -> None:
    captured_headers: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.update(dict(request.headers))
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": '{"verdict": "supported"}'}]}}],
                "usageMetadata": {
                    "promptTokenCount": 20,
                    "candidatesTokenCount": 8,
                    "thoughtsTokenCount": 4,
                },
            },
        )

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = GeminiClient("dummy-gemini", http_client=http_client)
    resp = client.generate("gemini-3.8-flash", "verify", json_mode=True)

    assert captured_headers.get("x-goog-api-key") == "dummy-gemini"
    assert resp.text == '{"verdict": "supported"}'
    assert resp.tokens_in == 20
    assert resp.tokens_out == 12


class _FailingClient(BaseLLMClient):
    provider = "gemini"

    def generate(self, model: str, prompt: str, **kwargs) -> LLMResponse:
        raise LLMClientError("upstream 503", retryable=False, status_code=503)


class _StubClient(BaseLLMClient):
    provider = "groq"

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, model: str, prompt: str, **kwargs) -> LLMResponse:
        self.calls += 1
        return LLMResponse(
            text=f"ok:{model}",
            tokens_in=15,
            tokens_out=5,
            latency_ms=11.0,
            provider=self.provider,
            model=model,
        )


def test_registry_fallback_and_call_cache(tmp_path: Path) -> None:
    cfg = NeuroRouteConfig(
        models={
            "small": ModelRoleConfig("groq", "openai/gpt-oss-20b"),
            "mid": ModelRoleConfig("groq", "openai/gpt-oss-120b"),
            "large": ModelRoleConfig("gemini", "gemini-4-hydrogen"),
            "verifier": ModelRoleConfig("gemini", "gemini-3.8-flash"),
        },
        single_provider_fallback={
            "large": ModelRoleConfig("groq", "openai/gpt-oss-120b"),
            "verifier": ModelRoleConfig("groq", "openai/gpt-oss-120b"),
        },
        pricing={},
        groq_api_key="g1",
        gemini_api_key="g2",
    )
    stub_groq = _StubClient()
    cache = CallCache(tmp_path / "calls.db")
    registry = ClientRegistry(
        cfg,
        clients={"groq": stub_groq, "gemini": _FailingClient()},
        call_cache=cache,
    )

    resp1 = registry.generate_for_role("large", "Solve x+1=2")
    assert resp1.text == "ok:openai/gpt-oss-120b"
    assert resp1.fallback_from == "gemini:gemini-4-hydrogen"
    assert resp1.cached is False
    assert stub_groq.calls == 1

    # Second identical call hits SQLite cache via fallback role
    resp2 = registry.generate_for_role("large", "Solve x+1=2")
    assert resp2.cached is True
    assert stub_groq.calls == 1


def test_groq_client_retries_timeout_with_exponential_backoff() -> None:
    attempts = {"count": 0}
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] <= 2:
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Paris"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            },
        )

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    retry = RetryConfig(timeout_seconds=1.5, max_retries=2, base_backoff_seconds=0.25, max_backoff_seconds=2.0)
    client = GroqClient("dummy-groq", retry, http_client=http_client, sleep_fn=sleeps.append)

    resp = client.generate("llama-3.1-8b-instant", "What is the capital of France?")
    assert resp.text == "Paris"
    assert attempts["count"] == 3
    assert sleeps == [0.25, 0.5]
    assert resp.retry_wait_ms == 750.0


def test_groq_client_does_not_retry_non_retryable_400() -> None:
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        return httpx.Response(400, text="bad request")

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    retry = RetryConfig(timeout_seconds=2.0, max_retries=3, base_backoff_seconds=0.1)
    client = GroqClient("dummy-groq", retry, http_client=http_client, sleep_fn=lambda _: None)

    with pytest.raises(LLMClientError) as exc_info:
        client.generate("llama-3.1-8b-instant", "hello")
    assert exc_info.value.status_code == 400
    assert exc_info.value.retryable is False
    assert attempts["count"] == 1


def test_mock_client_and_use_mock_flag_unified_generate_with_disk_cache(
    sample_config_path: Path,
    clean_neuroroute_env: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file = tmp_path / "offline_cache.db"
    monkeypatch.setenv("USE_MOCK", "true")
    monkeypatch.setenv("NEUROROUTE_DB_PATH", str(db_file))

    cfg = load_config(sample_config_path, load_env=False)
    assert cfg.use_mock is True

    registry = create_client_registry(cfg)
    assert registry.is_mock is True

    r1 = registry.generate("What is the capital of France?", "small", 0.0, 128)
    assert r1.provider == "mock"
    assert r1.text == "Paris"
    assert r1.input_tokens > 0
    assert r1.output_tokens > 0
    assert r1.latency_ms > 0
    assert r1.cached is False

    # Re-create registry from disk SQLite cache and verify deterministic cache hit
    registry2 = create_client_registry(cfg)
    r2 = registry2.generate("What is the capital of France?", "small", 0.0, 128)
    assert r2.cached is True
    assert r2.text == r1.text
    assert r2.tokens_in == r1.tokens_in
    assert r2.tokens_out == r1.tokens_out

    # Verify explicit model_key (not a role alias) also works via common interface
    r3 = registry2.generate("Compute 6 * 7", "llama-3.1-8b-instant", 0.0, 256)
    assert "42" in r3.text
    assert r3.model == "llama-3.1-8b-instant"


def test_mock_client_deterministic_json_and_canned_responses() -> None:
    mock = MockLLMClient(canned_responses={"ping": "pong"})
    ping_resp = mock.generate("openai/gpt-oss-20b", "ping")
    assert ping_resp.text == "pong"

    router_resp = mock.generate(
        "openai/gpt-oss-20b",
        'Return ONLY valid JSON: {"query_type": "..."}. Query: Calculate 15 * 4',
        json_mode=True,
    )
    assert '"query_type": "math_problem"' in router_resp.text

    verifier_resp = mock.generate(
        "gemini-3.8-flash",
        "Verify claim verdict supported or unsupported: water boils at 100C.",
        json_mode=True,
    )
    assert '"verdict": "supported"' in verifier_resp.text

    bad_verifier_resp = mock.generate(
        "gemini-3.8-flash",
        "Verify claim verdict supported or unsupported: 1+1=3 (incorrect).",
        json_mode=True,
    )
    assert '"verdict": "unsupported"' in bad_verifier_resp.text
