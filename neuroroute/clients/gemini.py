"""Google Gemini REST API client wrapper."""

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

GEMINI_URL_TEMPLATE = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)


class GeminiClient(BaseLLMClient):
    """HTTP wrapper for Gemini Developer API text generation models."""

    provider = "gemini"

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
        prompt: str,
        system_prompt: str,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> dict[str, Any]:
        gen_config: dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        }
        if json_mode:
            gen_config["responseMimeType"] = "application/json"

        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": gen_config,
        }
        if system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}
        return payload

    def _extract_text(self, data: dict[str, Any]) -> str:
        candidates = data.get("candidates", [])
        if not candidates:
            raise LLMClientError("Gemini response contained no candidates", retryable=False)
        parts = candidates[0].get("content", {}).get("parts", [])
        texts = [str(part.get("text", "")) for part in parts if "text" in part]
        return "".join(texts).strip()

    def _post_once(self, model: str, payload: dict[str, Any]) -> LLMResponse:
        if not self._api_key:
            raise LLMClientError("GEMINI_API_KEY is not configured", retryable=False)

        url = GEMINI_URL_TEMPLATE.format(model=model)
        headers = {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }
        started = time.perf_counter()
        if self._http_client is not None:
            response = self._http_client.post(
                url,
                headers=headers,
                json=payload,
                timeout=self._retry_config.timeout_seconds,
            )
        else:
            with httpx.Client(timeout=self._retry_config.timeout_seconds) as client:
                response = client.post(url, headers=headers, json=payload)
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)

        if response.status_code >= 400:
            retry_after = parse_retry_after(response.headers.get("Retry-After"))
            if retry_after is not None and response.status_code == 429:
                self._sleep_fn(min(retry_after, self._retry_config.max_backoff_seconds))
            raise LLMClientError(
                f"Gemini API error {response.status_code}: {response.text[:300]}",
                retryable=is_retryable_status(response.status_code),
                status_code=response.status_code,
            )

        data = response.json()
        text = self._extract_text(data)
        usage = data.get("usageMetadata", {})
        tokens_in = int(usage.get("promptTokenCount", 0))
        cand_tokens = int(usage.get("candidatesTokenCount", 0))
        thought_tokens = int(usage.get("thoughtsTokenCount", 0))
        return LLMResponse(
            text=text,
            tokens_in=tokens_in,
            tokens_out=cand_tokens + thought_tokens,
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
        """Call Gemini generateContent with retry and backoff."""
        payload = self._build_payload(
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
