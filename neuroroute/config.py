"""Configuration loading from YAML and environment variables."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

DEFAULT_CONFIG_PATH = Path("config.yaml")


@dataclass(frozen=True)
class ModelRoleConfig:
    """Configuration for one logical model tier/role."""

    provider: str
    model: str
    max_tokens: int = 512
    temperature: float = 0.0


@dataclass(frozen=True)
class ModelPrice:
    """Per-million-token pricing in USD for a model."""

    input_per_million: float
    output_per_million: float
    needs_manual_update: bool = True


@dataclass(frozen=True)
class EmbeddingsConfig:
    """Configuration for local sentence embeddings and retrieval."""

    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    local_files_only: bool = True
    chunk_size_words: int = 120
    chunk_overlap_words: int = 25
    top_k: int = 3
    retrieval_signal_threshold: float = 0.32


@dataclass(frozen=True)
class RouterConfig:
    """Configuration for query classification and escalation limits."""

    stage1_threshold: float = 0.60
    use_llm_fallback: bool = True
    model_path: str = "data/router_model.pkl"
    max_escalations: int = 2


@dataclass(frozen=True)
class ConfidenceConfig:
    """Configuration for confidence estimation and calibration."""

    acceptance_threshold: float = 0.78
    target_precision: float = 0.90
    secondary_temperature: float = 0.35
    calibrator_path: str = "data/calibrator.pkl"
    conditional_sample_agreement: bool = True
    parallel_sample_agreement: bool = True
    strong_evidence_threshold: float = 0.85


@dataclass(frozen=True)
class RetryConfig:
    """Configuration for API timeouts and exponential backoff retries."""

    timeout_seconds: float = 30.0
    max_retries: int = 3
    base_backoff_seconds: float = 1.0
    max_backoff_seconds: float = 16.0


@dataclass(frozen=True)
class CacheConfig:
    """Configuration for deterministic call caching and semantic caching."""

    enabled: bool = True
    semantic_enabled: bool = True
    semantic_similarity_threshold: float = 0.92
    semantic_ttl_seconds: int = 3600


@dataclass(frozen=True)
class BudgetDefaults:
    """Default per-query cost and latency constraints."""

    max_cost_usd: float = 0.01
    max_latency_ms: float = 15000.0


@dataclass(frozen=True)
class StorageConfig:
    """Local SQLite database, corpus, and demo quota settings."""

    db_path: str = "data/neuroroute.db"
    corpus_path: str = "data/corpus.json"
    session_query_limit: int = 25


@dataclass(frozen=True)
class NeuroRouteConfig:
    """Top-level NeuroRoute configuration object."""

    models: dict[str, ModelRoleConfig]
    single_provider_fallback: dict[str, ModelRoleConfig]
    pricing: dict[str, ModelPrice]
    embeddings: EmbeddingsConfig = field(default_factory=EmbeddingsConfig)
    router: RouterConfig = field(default_factory=RouterConfig)
    confidence: ConfidenceConfig = field(default_factory=ConfidenceConfig)
    retry: RetryConfig = field(default_factory=RetryConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    budget_defaults: BudgetDefaults = field(default_factory=BudgetDefaults)
    storage: StorageConfig = field(default_factory=StorageConfig)
    use_mock: bool = False
    groq_api_key: str = field(default="", repr=False)
    gemini_api_key: str = field(default="", repr=False)

    def has_second_provider(self) -> bool:
        """Return True if both Groq and Gemini API keys are configured."""
        return bool(self.groq_api_key and self.gemini_api_key)

    def has_placeholder_prices(self) -> bool:
        """Return True if any configured price is still marked as a placeholder."""
        return any(price.needs_manual_update for price in self.pricing.values())

    def placeholder_price_models(self) -> list[str]:
        """Return sorted model names whose prices still need manual update."""
        return sorted(
            model_id
            for model_id, price in self.pricing.items()
            if price.needs_manual_update
        )

    def estimate_cost(self, model: str, tokens_in: int, tokens_out: int) -> float:
        """Estimate USD cost for a single model call from token counts."""
        return estimate_call_cost(self.pricing, model, tokens_in, tokens_out)


def estimate_call_cost(
    pricing: dict[str, ModelPrice],
    model: str,
    tokens_in: int,
    tokens_out: int,
) -> float:
    """Compute USD cost for a model call given token counts and pricing table."""
    price = pricing.get(model)
    if price is None:
        return 0.0
    in_cost = (max(0, tokens_in) / 1_000_000.0) * price.input_per_million
    out_cost = (max(0, tokens_out) / 1_000_000.0) * price.output_per_million
    return round(in_cost + out_cost, 8)


def _read_yaml(path: Path) -> dict[str, Any]:
    """Read YAML configuration file into a dictionary."""
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return data if isinstance(data, dict) else {}


def _env_float(env_var: str, fallback: float) -> float:
    """Read a float from an environment variable if set and non-empty."""
    raw = os.getenv(env_var, "").strip()
    return float(raw) if raw else float(fallback)


def _env_int(env_var: str, fallback: int) -> int:
    """Read an int from an environment variable if set and non-empty."""
    raw = os.getenv(env_var, "").strip()
    return int(raw) if raw else int(fallback)


def _env_bool(env_var: str, fallback: bool) -> bool:
    """Read a boolean from an environment variable if set and non-empty."""
    raw = os.getenv(env_var, "").strip().lower()
    if not raw:
        return bool(fallback)
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value for {env_var}: {raw!r}")


def _parse_use_mock(raw: dict[str, Any]) -> bool:
    """Resolve mock-client flag from YAML and USE_MOCK / NEUROROUTE_USE_MOCK."""
    yaml_default = bool(raw.get("use_mock", False))
    if os.getenv("USE_MOCK", "").strip():
        return _env_bool("USE_MOCK", yaml_default)
    return _env_bool("NEUROROUTE_USE_MOCK", yaml_default)


def _apply_model_env_override(role: str, base: ModelRoleConfig) -> ModelRoleConfig:
    """Override a model role's provider or model ID from environment variables."""
    prefix = f"NEUROROUTE_{role.upper()}"
    provider = os.getenv(f"{prefix}_PROVIDER", base.provider).strip() or base.provider
    model = os.getenv(f"{prefix}_MODEL", base.model).strip() or base.model
    return ModelRoleConfig(
        provider=provider,
        model=model,
        max_tokens=base.max_tokens,
        temperature=base.temperature,
    )


def _parse_models(raw: dict[str, Any]) -> dict[str, ModelRoleConfig]:
    """Parse model roles from YAML and apply environment overrides."""
    defaults = {
        "small": ModelRoleConfig("groq", "openai/gpt-oss-20b", 512, 0.0),
        "mid": ModelRoleConfig("groq", "openai/gpt-oss-120b", 768, 0.0),
        "large": ModelRoleConfig("gemini", "gemini-4-hydrogen", 1024, 0.0),
        "verifier": ModelRoleConfig("gemini", "gemini-3.8-flash", 512, 0.0),
    }
    parsed: dict[str, ModelRoleConfig] = {}
    for role, default_cfg in defaults.items():
        entry = raw.get(role, {})
        base = ModelRoleConfig(
            provider=str(entry.get("provider", default_cfg.provider)),
            model=str(entry.get("model", default_cfg.model)),
            max_tokens=int(entry.get("max_tokens", default_cfg.max_tokens)),
            temperature=float(entry.get("temperature", default_cfg.temperature)),
        )
        parsed[role] = _apply_model_env_override(role, base)
    return parsed


def _parse_fallbacks(raw: dict[str, Any]) -> dict[str, ModelRoleConfig]:
    """Parse single-provider fallback model definitions."""
    defaults = {
        "large": ModelRoleConfig("groq", "openai/gpt-oss-120b", 1024, 0.0),
        "verifier": ModelRoleConfig("groq", "openai/gpt-oss-120b", 512, 0.0),
    }
    parsed: dict[str, ModelRoleConfig] = {}
    for role, default_cfg in defaults.items():
        entry = raw.get(role, {})
        parsed[role] = ModelRoleConfig(
            provider=str(entry.get("provider", default_cfg.provider)),
            model=str(entry.get("model", default_cfg.model)),
            max_tokens=int(entry.get("max_tokens", default_cfg.max_tokens)),
            temperature=float(entry.get("temperature", default_cfg.temperature)),
        )
    return parsed


def _parse_pricing(raw: dict[str, Any]) -> dict[str, ModelPrice]:
    """Parse per-million-token pricing entries and apply JSON env overrides."""
    pricing: dict[str, ModelPrice] = {}
    for model_id, entry in raw.items():
        if isinstance(entry, dict):
            pricing[str(model_id)] = ModelPrice(
                input_per_million=float(entry.get("input", 0.0)),
                output_per_million=float(entry.get("output", 0.0)),
                needs_manual_update=bool(entry.get("needs_manual_update", True)),
            )

    env_json = os.getenv("NEUROROUTE_PRICING_JSON", "").strip()
    if env_json:
        overrides = json.loads(env_json)
        if not isinstance(overrides, dict):
            raise ValueError("NEUROROUTE_PRICING_JSON must decode to a JSON object")
        for model_id, entry in overrides.items():
            if not isinstance(entry, dict):
                raise ValueError(f"Pricing override for {model_id!r} must be an object")
            pricing[str(model_id)] = ModelPrice(
                input_per_million=float(entry.get("input", 0.0)),
                output_per_million=float(entry.get("output", 0.0)),
                needs_manual_update=bool(entry.get("needs_manual_update", False)),
            )
    return pricing


def _parse_embeddings(raw: dict[str, Any]) -> EmbeddingsConfig:
    """Parse embedding and retrieval threshold configuration."""
    return EmbeddingsConfig(
        model_name=str(raw.get("model_name", "sentence-transformers/all-MiniLM-L6-v2")),
        local_files_only=bool(raw.get("local_files_only", True)),
        chunk_size_words=int(raw.get("chunk_size_words", 120)),
        chunk_overlap_words=int(raw.get("chunk_overlap_words", 25)),
        top_k=int(raw.get("top_k", 3)),
        retrieval_signal_threshold=_env_float(
            "NEUROROUTE_RETRIEVAL_THRESHOLD",
            float(raw.get("retrieval_signal_threshold", 0.32)),
        ),
    )


def _parse_router(raw: dict[str, Any]) -> RouterConfig:
    """Parse router threshold and escalation limit configuration."""
    return RouterConfig(
        stage1_threshold=_env_float(
            "NEUROROUTE_STAGE1_THRESHOLD",
            float(raw.get("stage1_threshold", 0.60)),
        ),
        use_llm_fallback=bool(raw.get("use_llm_fallback", True)),
        model_path=str(raw.get("model_path", "data/router_model.pkl")),
        max_escalations=_env_int(
            "NEUROROUTE_MAX_ESCALATIONS",
            int(raw.get("max_escalations", 2)),
        ),
    )


def _parse_confidence(raw: dict[str, Any]) -> ConfidenceConfig:
    """Parse confidence threshold and calibration configuration."""
    return ConfidenceConfig(
        acceptance_threshold=_env_float(
            "NEUROROUTE_ACCEPTANCE_THRESHOLD",
            float(raw.get("acceptance_threshold", 0.78)),
        ),
        target_precision=_env_float(
            "NEUROROUTE_TARGET_PRECISION",
            float(raw.get("target_precision", 0.90)),
        ),
        secondary_temperature=float(raw.get("secondary_temperature", 0.35)),
        calibrator_path=str(raw.get("calibrator_path", "data/calibrator.pkl")),
        conditional_sample_agreement=_env_bool(
            "NEUROROUTE_CONDITIONAL_SAMPLE_AGREEMENT",
            bool(raw.get("conditional_sample_agreement", True)),
        ),
        parallel_sample_agreement=_env_bool(
            "NEUROROUTE_PARALLEL_SAMPLE_AGREEMENT",
            bool(raw.get("parallel_sample_agreement", True)),
        ),
        strong_evidence_threshold=_env_float(
            "NEUROROUTE_STRONG_EVIDENCE_THRESHOLD",
            float(raw.get("strong_evidence_threshold", 0.85)),
        ),
    )


def _parse_retry(raw: dict[str, Any]) -> RetryConfig:
    """Parse API retry and backoff configuration."""
    return RetryConfig(
        timeout_seconds=float(raw.get("timeout_seconds", 30.0)),
        max_retries=int(raw.get("max_retries", 3)),
        base_backoff_seconds=float(raw.get("base_backoff_seconds", 1.0)),
        max_backoff_seconds=float(raw.get("max_backoff_seconds", 16.0)),
    )


def _parse_cache(raw: dict[str, Any]) -> CacheConfig:
    """Parse call and semantic cache configuration."""
    return CacheConfig(
        enabled=bool(raw.get("enabled", True)),
        semantic_enabled=bool(raw.get("semantic_enabled", True)),
        semantic_similarity_threshold=_env_float(
            "NEUROROUTE_SEMANTIC_THRESHOLD",
            float(raw.get("semantic_similarity_threshold", 0.92)),
        ),
        semantic_ttl_seconds=int(raw.get("semantic_ttl_seconds", 3600)),
    )


def _parse_budget(raw: dict[str, Any]) -> BudgetDefaults:
    """Parse default per-query cost and latency constraints."""
    return BudgetDefaults(
        max_cost_usd=_env_float(
            "NEUROROUTE_MAX_COST_USD",
            float(raw.get("max_cost_usd", 0.01)),
        ),
        max_latency_ms=_env_float(
            "NEUROROUTE_MAX_LATENCY_MS",
            float(raw.get("max_latency_ms", 15000.0)),
        ),
    )


def _parse_storage(raw: dict[str, Any]) -> StorageConfig:
    """Parse storage settings with optional environment overrides."""
    db_path = os.getenv("NEUROROUTE_DB_PATH", str(raw.get("db_path", "data/neuroroute.db")))
    corpus_path = str(raw.get("corpus_path", "data/corpus.json"))
    limit_raw = os.getenv(
        "NEUROROUTE_SESSION_QUERY_LIMIT",
        str(raw.get("session_query_limit", 25)),
    )
    return StorageConfig(
        db_path=db_path,
        corpus_path=corpus_path,
        session_query_limit=max(1, int(limit_raw)),
    )


def _validate_probability(value: float, label: str) -> None:
    """Ensure a threshold lies within [0.0, 1.0]."""
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{label} must be between 0.0 and 1.0, got {value}")


def _validate_config(config: NeuroRouteConfig) -> None:
    """Validate threshold ranges, pricing entries, and numeric bounds."""
    _validate_probability(config.router.stage1_threshold, "router.stage1_threshold")
    _validate_probability(config.confidence.acceptance_threshold, "confidence.acceptance_threshold")
    _validate_probability(config.confidence.target_precision, "confidence.target_precision")
    _validate_probability(
        config.confidence.strong_evidence_threshold,
        "confidence.strong_evidence_threshold",
    )
    _validate_probability(
        config.embeddings.retrieval_signal_threshold,
        "embeddings.retrieval_signal_threshold",
    )
    _validate_probability(
        config.cache.semantic_similarity_threshold,
        "cache.semantic_similarity_threshold",
    )
    if config.router.max_escalations < 0:
        raise ValueError("router.max_escalations must be >= 0")
    if config.budget_defaults.max_cost_usd < 0.0 or config.budget_defaults.max_latency_ms < 0.0:
        raise ValueError("budget defaults must be non-negative")
    for model_id, price in config.pricing.items():
        if price.input_per_million < 0.0 or price.output_per_million < 0.0:
            raise ValueError(f"Pricing for {model_id!r} must be non-negative")


def load_config(
    config_path: str | Path | None = None,
    *,
    load_env: bool = True,
) -> NeuroRouteConfig:
    """Load NeuroRoute configuration from YAML and environment variables."""
    if load_env:
        load_dotenv(override=False)

    env_cfg = os.getenv("NEUROROUTE_CONFIG_PATH")
    resolved_path = Path(config_path or env_cfg or DEFAULT_CONFIG_PATH)
    raw = _read_yaml(resolved_path)

    cfg = NeuroRouteConfig(
        models=_parse_models(raw.get("models", {})),
        single_provider_fallback=_parse_fallbacks(raw.get("single_provider_fallback", {})),
        pricing=_parse_pricing(raw.get("pricing_per_million", {})),
        embeddings=_parse_embeddings(raw.get("embeddings", {})),
        router=_parse_router(raw.get("router", {})),
        confidence=_parse_confidence(raw.get("confidence", {})),
        retry=_parse_retry(raw.get("retry", {})),
        cache=_parse_cache(raw.get("cache", {})),
        budget_defaults=_parse_budget(raw.get("budget_defaults", {})),
        storage=_parse_storage(raw.get("storage", {})),
        use_mock=_parse_use_mock(raw),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
    )
    _validate_config(cfg)
    return cfg
