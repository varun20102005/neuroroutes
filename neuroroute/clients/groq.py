"""Groq OpenAI-compatible HTTP client wrapper."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import httpx

from neuroroute.clients.base import (
    BaseLLMClient,
    LLMClientError,
    LLMResponse,
    is_retryable_status,
    parse_retry_after,
    run_with_retry,
)
from neuroroute.config import RetryConfig

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"


class GroqClient(BaseLLMClient):
    """HTTP wrapper for Groq chat completion models."""

    provider = "groq"

    def __init__(
        self,
        api_key: str,
        retry_config: RetryConfig | None = None,
        *,
        http_client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._api_key = api_key
        self._retry_config = retry_config or RetryConfig()
        self._http_client = http_client
        self._sleep_fn = sleep_fn

    def _build_payload(
        self,
        model: str,
        prompt: str,
        system_prompt: str,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> dict[str, Any]:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def _post_once(self, model: str, payload: dict[str, Any]) -> LLMResponse:
        if not self._api_key:
            raise LLMClientError("GROQ_API_KEY is not configured", retryable=False)

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        started = time.perf_counter()
        if self._http_client is not None:
            response = self._http_client.post(
                GROQ_CHAT_URL,
                headers=headers,
                json=payload,
                timeout=self._retry_config.timeout_seconds,
            )
        else:
            with httpx.Client(timeout=self._retry_config.timeout_seconds) as client:
                response = client.post(GROQ_CHAT_URL, headers=headers, json=payload)
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)

        if response.status_code >= 400:
            retry_after = parse_retry_after(response.headers.get("Retry-After"))
            if retry_after is not None and response.status_code == 429:
                self._sleep_fn(min(retry_after, self._retry_config.max_backoff_seconds))
            raise LLMClientError(
                f"Groq API error {response.status_code}: {response.text[:300]}",
                retryable=is_retryable_status(response.status_code),
                status_code=response.status_code,
            )

        data = response.json()
        choices = data.get("choices", [])
        if not choices:
            raise LLMClientError("Groq response contained no choices", retryable=False)
        text = str(choices[0].get("message", {}).get("content", "")).strip()
        usage = data.get("usage", {})
        return LLMResponse(
            text=text,
            tokens_in=int(usage.get("prompt_tokens", 0)),
            tokens_out=int(usage.get("completion_tokens", 0)),
            latency_ms=elapsed_ms,
            provider=self.provider,
            model=model,
        )

    def generate(
        self,
        model: str,
        prompt: str,
        *,
        system_prompt: str = "",
        temperature: float = 0.0,
        max_tokens: int = 512,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Call Groq chat completions with retry and backoff."""
        payload = self._build_payload(
            model=model,
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )
        return run_with_retry(
            lambda: self._post_once(model, payload),
            self._retry_config,
            sleep_fn=self._sleep_fn,
        )
