"""Unit tests for neuroroute.config."""

from __future__ import annotations

from pathlib import Path

import pytest

from neuroroute.config import ModelPrice, estimate_call_cost, load_config


def test_estimate_call_cost_known_and_unknown() -> None:
    pricing = {
        "openai/gpt-oss-20b": ModelPrice(input_per_million=0.075, output_per_million=0.30),
    }
    cost = estimate_call_cost(pricing, "openai/gpt-oss-20b", tokens_in=1000, tokens_out=500)
    assert cost == round((1000 / 1_000_000) * 0.075 + (500 / 1_000_000) * 0.30, 8)
    assert estimate_call_cost(pricing, "unknown-model", 500, 500) == 0.0


def test_load_config_reads_yaml_and_env_overrides(
    sample_config_path: Path,
    clean_neuroroute_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "dummy-groq")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("NEUROROUTE_SMALL_MODEL", "llama-3.1-8b-instant")

    cfg = load_config(sample_config_path, load_env=False)
    assert cfg.models["small"].model == "llama-3.1-8b-instant"
    assert cfg.groq_api_key == "dummy-groq"
    assert cfg.has_second_provider() is False
    assert cfg.pricing["openai/gpt-oss-20b"].output_per_million == 0.30
    assert cfg.pricing["openai/gpt-oss-20b"].needs_manual_update is True
    assert cfg.has_placeholder_prices() is True
    assert cfg.placeholder_price_models() == ["openai/gpt-oss-20b"]


def test_load_config_overrides_thresholds_and_pricing_from_env(
    sample_config_path: Path,
    clean_neuroroute_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NEUROROUTE_STAGE1_THRESHOLD", "0.72")
    monkeypatch.setenv("NEUROROUTE_MAX_ESCALATIONS", "1")
    monkeypatch.setenv("NEUROROUTE_ACCEPTANCE_THRESHOLD", "0.85")
    monkeypatch.setenv("NEUROROUTE_TARGET_PRECISION", "0.95")
    monkeypatch.setenv("NEUROROUTE_RETRIEVAL_THRESHOLD", "0.45")
    monkeypatch.setenv("NEUROROUTE_SEMANTIC_THRESHOLD", "0.94")
    monkeypatch.setenv("NEUROROUTE_MAX_COST_USD", "0.025")
    monkeypatch.setenv("NEUROROUTE_MAX_LATENCY_MS", "9000")
    monkeypatch.setenv(
        "NEUROROUTE_PRICING_JSON",
        '{"openai/gpt-oss-20b": {"input": 0.10, "output": 0.40, "needs_manual_update": false}}',
    )

    cfg = load_config(sample_config_path, load_env=False)
    assert cfg.router.stage1_threshold == 0.72
    assert cfg.router.max_escalations == 1
    assert cfg.confidence.acceptance_threshold == 0.85
    assert cfg.confidence.target_precision == 0.95
    assert cfg.embeddings.retrieval_signal_threshold == 0.45
    assert cfg.cache.semantic_similarity_threshold == 0.94
    assert cfg.budget_defaults.max_cost_usd == 0.025
    assert cfg.budget_defaults.max_latency_ms == 9000.0
    assert cfg.pricing["openai/gpt-oss-20b"].input_per_million == 0.10
    assert cfg.pricing["openai/gpt-oss-20b"].needs_manual_update is False
    assert cfg.has_placeholder_prices() is False


def test_config_masks_api_keys_in_repr(
    sample_config_path: Path,
    clean_neuroroute_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "secret-groq-value")
    monkeypatch.setenv("GEMINI_API_KEY", "secret-gemini-value")

    cfg = load_config(sample_config_path, load_env=False)
    rendered = repr(cfg)
    assert "secret-groq-value" not in rendered
    assert "secret-gemini-value" not in rendered
    assert cfg.has_second_provider() is True


def test_config_validation_rejects_out_of_range_thresholds(
    sample_config_path: Path,
    clean_neuroroute_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NEUROROUTE_STAGE1_THRESHOLD", "1.5")
    with pytest.raises(ValueError, match="stage1_threshold"):
        load_config(sample_config_path, load_env=False)


def test_default_repo_config_marks_all_prices_as_placeholders(
    clean_neuroroute_env: None,
) -> None:
    cfg = load_config("config.yaml", load_env=False)
    assert cfg.pricing
    assert cfg.has_placeholder_prices() is True
    assert all(price.needs_manual_update for price in cfg.pricing.values())


def test_load_config_reads_use_mock_flag(
    sample_config_path: Path,
    clean_neuroroute_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert load_config(sample_config_path, load_env=False).use_mock is False
    monkeypatch.setenv("USE_MOCK", "true")
    assert load_config(sample_config_path, load_env=False).use_mock is True
    monkeypatch.setenv("USE_MOCK", "invalid")
    with pytest.raises(ValueError, match="USE_MOCK"):
        load_config(sample_config_path, load_env=False)
