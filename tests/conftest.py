"""Shared pytest fixtures for NeuroRoute unit and integration tests."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def sample_config_path(tmp_path: Path) -> Path:
    """Write a minimal temporary config.yaml file and return its path."""
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
models:
  small:
    provider: groq
    model: openai/gpt-oss-20b
  mid:
    provider: groq
    model: openai/gpt-oss-120b
  large:
    provider: gemini
    model: gemini-4-hydrogen
  verifier:
    provider: gemini
    model: gemini-3.8-flash
pricing_per_million:
  openai/gpt-oss-20b:
    input: 0.075
    output: 0.30
    needs_manual_update: true
router:
  stage1_threshold: 0.60
  max_escalations: 2
confidence:
  acceptance_threshold: 0.78
  target_precision: 0.90
""".strip()
        + "\n",
        encoding="utf-8",
    )
    return cfg_file


@pytest.fixture
def clean_neuroroute_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear NeuroRoute API key and override env vars for isolated tests."""
    for key in (
        "GROQ_API_KEY",
        "GEMINI_API_KEY",
        "USE_MOCK",
        "NEUROROUTE_USE_MOCK",
        "NEUROROUTE_CONFIG_PATH",
        "NEUROROUTE_DB_PATH",
        "NEUROROUTE_SESSION_QUERY_LIMIT",
        "NEUROROUTE_SMALL_PROVIDER",
        "NEUROROUTE_SMALL_MODEL",
        "NEUROROUTE_MID_PROVIDER",
        "NEUROROUTE_MID_MODEL",
        "NEUROROUTE_LARGE_PROVIDER",
        "NEUROROUTE_LARGE_MODEL",
        "NEUROROUTE_VERIFIER_PROVIDER",
        "NEUROROUTE_VERIFIER_MODEL",
        "NEUROROUTE_STAGE1_THRESHOLD",
        "NEUROROUTE_MAX_ESCALATIONS",
        "NEUROROUTE_ACCEPTANCE_THRESHOLD",
        "NEUROROUTE_TARGET_PRECISION",
        "NEUROROUTE_RETRIEVAL_THRESHOLD",
        "NEUROROUTE_SEMANTIC_THRESHOLD",
        "NEUROROUTE_MAX_COST_USD",
        "NEUROROUTE_MAX_LATENCY_MS",
        "NEUROROUTE_PRICING_JSON",
    ):
        monkeypatch.delenv(key, raising=False)
