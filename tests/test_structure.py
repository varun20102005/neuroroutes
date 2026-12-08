"""Repository structure and module import smoke tests."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest


EXPECTED_MODULES = [
    "neuroroute",
    "neuroroute.config",
    "neuroroute.clients",
    "neuroroute.clients.base",
    "neuroroute.clients.groq",
    "neuroroute.clients.gemini",
    "neuroroute.clients.mock",
    "neuroroute.clients.registry",
    "neuroroute.tracker",
    "neuroroute.signals",
    "neuroroute.router",
    "neuroroute.retrieval",
    "neuroroute.graph",
    "neuroroute.tools",
    "neuroroute.executor",
    "neuroroute.confidence",
    "neuroroute.calibration",
    "neuroroute.pipeline",
    "neuroroute.cache",
    "eval",
    "eval.datasets",
    "eval.baselines",
    "eval.harness",
    "eval.report",
    "app",
    "app.dashboard",
]


@pytest.mark.parametrize("module_name", EXPECTED_MODULES)
def test_trd_modules_import_cleanly(module_name: str) -> None:
    module = importlib.import_module(module_name)
    assert module is not None


def test_expected_repo_files_exist() -> None:
    root = Path(__file__).resolve().parent.parent
    required = [
        "requirements.txt",
        ".env.example",
        "config.yaml",
        "pyproject.toml",
        "README.md",
        "docs/PRD.md",
        "docs/TRD.md",
        "eval/results",
    ]
    for rel_path in required:
        assert (root / rel_path).exists(), f"Missing required path: {rel_path}"
