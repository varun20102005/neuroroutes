"""Shared LLM client interfaces, response schema, and retry backoff helpers."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

import httpx

from neuroroute.config import RetryConfig


@dataclass(frozen=True)
class LLMResponse:
    """Normalized response returned by every provider wrapper."""

    text: str
    tokens_in: int
    tokens_out: int
    latency_ms: float
    provider: str
    model: str
    retry_wait_ms: float = 0.0
    cached: bool = False
    fallback_from: str | None = None

    @property
    def input_tokens(self) -> int:
        """Alias for tokens_in for callers using input_tokens."""
        return self.tokens_in

    @property
    def output_tokens(self) -> int:
        """Alias for tokens_out for callers using output_tokens."""
        return self.tokens_out


class LLMClientError(RuntimeError):
    """Error raised by an LLM provider client."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code


class BaseLLMClient(ABC):
    """Abstract base class for provider-specific LLM wrappers."""

    provider: str

    @abstractmethod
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
        """Send a completion request and return a normalized LLMResponse."""


def parse_retry_after(header_value: str | None) -> float | None:
    """Parse numeric Retry-After header in seconds if present."""
    if not header_value:
        return None
    try:
        seconds = float(header_value.strip())
    except ValueError:
        return None
    return max(0.0, seconds)


def is_retryable_status(status_code: int) -> bool:
    """Return True if an HTTP status code is transient and safe to retry."""
    return status_code in {408, 429, 500, 502, 503, 504}


def run_with_retry(
    operation: Callable[[], LLMResponse],
    retry_config: RetryConfig,
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> LLMResponse:
    """Execute operation with exponential backoff, tracking retry wait separately."""
    total_retry_wait_ms = 0.0
    attempts = max(1, retry_config.max_retries + 1)

    for attempt in range(attempts):
        try:
            response = operation()
            if total_retry_wait_ms == 0.0:
                return response
            return LLMResponse(
                text=response.text,
                tokens_in=response.tokens_in,
                tokens_out=response.tokens_out,
                latency_ms=response.latency_ms,
                provider=response.provider,
                model=response.model,
                retry_wait_ms=round(response.retry_wait_ms + total_retry_wait_ms, 2),
                cached=response.cached,
                fallback_from=response.fallback_from,
            )
        except LLMClientError as exc:
            if not exc.retryable or attempt >= attempts - 1:
                raise
            delay = min(
                retry_config.max_backoff_seconds,
                retry_config.base_backoff_seconds * (2**attempt),
            )
            sleep_fn(delay)
            total_retry_wait_ms += delay * 1000.0
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            if attempt >= attempts - 1:
                raise LLMClientError(
                    f"Transport error after retries: {exc}",
                    retryable=True,
                ) from exc
            delay = min(
                retry_config.max_backoff_seconds,
                retry_config.base_backoff_seconds * (2**attempt),
            )
            sleep_fn(delay)
            total_retry_wait_ms += delay * 1000.0

    raise LLMClientError("Exhausted retries unexpectedly", retryable=False)
