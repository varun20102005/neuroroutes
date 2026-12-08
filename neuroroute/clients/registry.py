"""Client registry managing provider wrappers, mock mode, call cache, and fallbacks."""

from __future__ import annotations

import logging
from pathlib import Path

from neuroroute.cache import CallCache, build_call_cache_key
from neuroroute.clients.base import BaseLLMClient, LLMClientError, LLMResponse
from neuroroute.clients.gemini import GeminiClient
from neuroroute.clients.groq import GroqClient
from neuroroute.clients.mock import MockLLMClient
from neuroroute.config import ModelRoleConfig, NeuroRouteConfig

logger = logging.getLogger(__name__)

ROLE_FALLBACK_ORDER: dict[str, tuple[str, ...]] = {
    "large": ("large", "mid", "small"),
    "verifier": ("verifier", "mid", "small"),
    "mid": ("mid", "small"),
    "small": ("small", "mid"),
}


class ClientRegistry:
    """Dispatches calls across providers or mock client with caching and fallback."""

    def __init__(
        self,
        config: NeuroRouteConfig,
        *,
        clients: dict[str, BaseLLMClient] | None = None,
        call_cache: CallCache | None = None,
    ) -> None:
        self._config = config
        self._call_cache = call_cache
        self.is_mock = bool(config.use_mock and clients is None)
        if clients is not None:
            self._clients = dict(clients)
        elif config.use_mock:
            mock_client = MockLLMClient()
            self._clients = {"mock": mock_client}
        else:
            self._clients = {
                "groq": GroqClient(config.groq_api_key, config.retry),
                "gemini": GeminiClient(config.gemini_api_key, config.retry),
            }
        self.single_provider_mode = False if self.is_mock else not config.has_second_provider()

    @classmethod
    def from_config(
        cls,
        config: NeuroRouteConfig,
        *,
        db_path: str | Path | None = None,
    ) -> ClientRegistry:
        """Create a ClientRegistry wired with a SQLite disk CallCache when enabled."""
        cache = CallCache(db_path or config.storage.db_path) if config.cache.enabled else None
        return cls(config, call_cache=cache)

    def resolve_role_config(self, role: str) -> ModelRoleConfig:
        """Resolve provider and model for a logical role, applying mock or fallback mode."""
        base = self._config.models[role]
        if self.is_mock or "mock" in self._clients and base.provider not in self._clients:
            return ModelRoleConfig(
                provider="mock",
                model=base.model,
                max_tokens=base.max_tokens,
                temperature=base.temperature,
            )
        if base.provider == "gemini" and not self._config.gemini_api_key and self._config.groq_api_key:
            fallback = self._config.single_provider_fallback.get(role)
            if fallback is not None:
                return fallback
        if base.provider == "groq" and not self._config.groq_api_key and self._config.gemini_api_key:
            if role in {"small", "mid"}:
                return self._config.models["verifier"]
        return base

    def _resolve_model_key_config(
        self,
        model_key: str,
        temperature: float | None,
        max_tokens: int | None,
    ) -> ModelRoleConfig:
        """Resolve either a role key or an explicit model ID to a ModelRoleConfig."""
        if model_key in self._config.models:
            cfg = self.resolve_role_config(model_key)
        else:
            provider = "mock" if self.is_mock else self._infer_provider(model_key)
            cfg = ModelRoleConfig(provider=provider, model=model_key)
        return ModelRoleConfig(
            provider=cfg.provider,
            model=cfg.model,
            max_tokens=cfg.max_tokens if max_tokens is None else max_tokens,
            temperature=cfg.temperature if temperature is None else temperature,
        )

    def _infer_provider(self, model_name: str) -> str:
        """Infer provider name for an explicit model ID."""
        for role_cfg in self._config.models.values():
            if role_cfg.model == model_name:
                return role_cfg.provider
        if "gemini" in model_name.lower():
            return "gemini"
        return "groq"

    def _invoke_single(
        self,
        role_cfg: ModelRoleConfig,
        prompt: str,
        *,
        system_prompt: str,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
        use_cache: bool,
    ) -> LLMResponse:
        client = self._clients.get(role_cfg.provider)
        if client is None:
            raise LLMClientError(
                f"No client registered for provider '{role_cfg.provider}'",
                retryable=False,
            )

        cache_key = build_call_cache_key(
            provider=role_cfg.provider,
            model=role_cfg.model,
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )
        if use_cache and self._config.cache.enabled and self._call_cache is not None:
            hit = self._call_cache.get(cache_key)
            if hit is not None:
                return LLMResponse(
                    text=hit.text,
                    tokens_in=hit.tokens_in,
                    tokens_out=hit.tokens_out,
                    latency_ms=hit.latency_ms,
                    provider=hit.provider,
                    model=hit.model,
                    cached=True,
                )

        response = client.generate(
            model=role_cfg.model,
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )
        if use_cache and self._config.cache.enabled and self._call_cache is not None:
            self._call_cache.put(
                cache_key=cache_key,
                provider=response.provider,
                model=response.model,
                text=response.text,
                tokens_in=response.tokens_in,
                tokens_out=response.tokens_out,
                latency_ms=response.latency_ms,
            )
        return response

    def generate(
        self,
        prompt: str,
        model_key: str = "small",
        temperature: float | None = None,
        max_tokens: int | None = None,
        *,
        system_prompt: str = "",
        json_mode: bool = False,
        use_cache: bool = True,
    ) -> LLMResponse:
        """Common provider-agnostic generation interface across roles or model IDs."""
        if model_key in self._config.models:
            return self.generate_for_role(
                model_key,
                prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=json_mode,
                use_cache=use_cache,
            )
        cfg = self._resolve_model_key_config(model_key, temperature, max_tokens)
        return self._invoke_single(
            cfg,
            prompt,
            system_prompt=system_prompt,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            json_mode=json_mode,
            use_cache=use_cache,
        )

    def generate_for_role(
        self,
        role: str,
        prompt: str,
        *,
        system_prompt: str = "",
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
        use_cache: bool = True,
    ) -> LLMResponse:
        """Invoke a logical model role with automatic provider fallback on failure."""
        chain = ROLE_FALLBACK_ORDER.get(role, (role,))
        primary_cfg = self.resolve_role_config(role)
        errors: list[str] = []

        for idx, candidate_role in enumerate(chain):
            cfg = self.resolve_role_config(candidate_role)
            effective_temp = cfg.temperature if temperature is None else temperature
            effective_tokens = cfg.max_tokens if max_tokens is None else max_tokens
            try:
                resp = self._invoke_single(
                    cfg,
                    prompt,
                    system_prompt=system_prompt,
                    temperature=effective_temp,
                    max_tokens=effective_tokens,
                    json_mode=json_mode,
                    use_cache=use_cache,
                )
                if idx > 0:
                    logger.warning(
                        "Role %s failed; fell back from %s/%s to %s/%s",
                        role,
                        primary_cfg.provider,
                        primary_cfg.model,
                        resp.provider,
                        resp.model,
                    )
                    return LLMResponse(
                        text=resp.text,
                        tokens_in=resp.tokens_in,
                        tokens_out=resp.tokens_out,
                        latency_ms=resp.latency_ms,
                        provider=resp.provider,
                        model=resp.model,
                        retry_wait_ms=resp.retry_wait_ms,
                        cached=resp.cached,
                        fallback_from=f"{primary_cfg.provider}:{primary_cfg.model}",
                    )
                return resp
            except LLMClientError as exc:
                errors.append(f"{cfg.provider}/{cfg.model}: {exc}")

        raise LLMClientError(
            f"All fallback candidates failed for role '{role}': {'; '.join(errors)}",
            retryable=False,
        )


def create_client_registry(
    config: NeuroRouteConfig,
    *,
    call_cache: CallCache | None = None,
    enable_disk_cache: bool = True,
) -> ClientRegistry:
    """Factory creating a provider-agnostic ClientRegistry from config."""
    if call_cache is not None or not enable_disk_cache:
        return ClientRegistry(config, call_cache=call_cache)
    return ClientRegistry.from_config(config)
