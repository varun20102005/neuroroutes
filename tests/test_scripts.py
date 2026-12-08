"""Unit tests for scripts/run_full_benchmark.py."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from neuroroute.config import load_config
from scripts.run_full_benchmark import main, run_full_benchmark, validate_benchmark_readiness


class _ScriptTestEmbedder:
    def embed(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            low = text.lower()
            rows.append(
                [
                    1.0 if "choice" in low or "b." in low else 0.0,
                    1.0 if "apollo" in low or "passage" in low else 0.0,
                    1.0 if "12" in low or "apples" in low else 0.0,
                    1.0 if "dosage" in low or "insulin" in low else 0.0,
                    0.05,
                ]
            )
        return np.asarray(rows, dtype=np.float32)


def test_validate_benchmark_readiness_fails_without_keys_unless_mock(
    clean_neuroroute_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = load_config("config.yaml", load_env=False)
    with pytest.raises(RuntimeError, match="No provider API keys"):
        validate_benchmark_readiness(cfg)

    mock_cfg = replace(cfg, use_mock=True)
    validate_benchmark_readiness(mock_cfg)

    monkeypatch.setattr("scripts.run_full_benchmark.load_config", lambda: cfg)
    assert main(["--n-test", "5"]) == 1


def test_run_full_benchmark_end_to_end_with_mock_and_fake_datasets(
    tmp_path: Path,
    clean_neuroroute_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NEUROROUTE_DB_PATH", str(tmp_path / "bench.db"))
    cfg = replace(load_config("config.yaml", load_env=False), use_mock=True)

    def fake_loader(name: str, *args, **kwargs):
        if name == "allenai/ai2_arc":
            return [
                {
                    "id": f"arc_{i}",
                    "question": f"Easy question {i}?",
                    "choices": {"label": ["A", "B"], "text": ["x", "y"]},
                    "answerKey": "B",
                }
                for i in range(10)
            ]
        if name == "rajpurkar/squad":
            return [
                {
                    "id": f"sq_{i}",
                    "title": "Apollo_11",
                    "context": "Apollo 11 landed on the Moon on July 20, 1969.",
                    "question": f"When did Apollo {i} land?",
                    "answers": {"text": ["July 20, 1969"], "answer_start": [32]},
                }
                for i in range(8)
            ]
        return [
            {
                "question": f"Compute 6 * 7 for item {i}",
                "answer": "6 * 7 = 42\n#### 42",
            }
            for i in range(8)
        ]

    out_dir = tmp_path / "results"
    summary = run_full_benchmark(
        config=cfg,
        n_train=8,
        n_cal=6,
        n_test=8,
        seed=42,
        runs=1,
        use_mock=True,
        output_dir=out_dir,
        skip_ablations=True,
        dataset_loader=fake_loader,
        embedder=_ScriptTestEmbedder(),
    )
    assert summary["mode"] == "mock"
    assert (out_dir / "report.md").exists()
    assert (out_dir / "per_query_results.csv").exists()
    assert (out_dir / "pareto_cost_vs_accuracy.png").exists()


def test_demo_queries_script_runs_after_single_warmup_and_prints_table(
    tmp_path: Path,
    clean_neuroroute_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from scripts import demo_queries

    monkeypatch.setenv("NEUROROUTE_DB_PATH", str(tmp_path / "demo.db"))
    cfg = replace(load_config("config.yaml", load_env=False), use_mock=True)
    monkeypatch.setattr(demo_queries, "load_config", lambda: cfg)

    class _MockDemoEmbedder(_ScriptTestEmbedder):
        def __init__(self, *args, **kwargs) -> None:
            self._loaded = False

        @property
        def is_loaded(self) -> bool:
            return self._loaded

        def warmup(self) -> float:
            self._loaded = True
            return 10.0

    monkeypatch.setattr(demo_queries, "DEFAULT_INDEX_DIR", tmp_path / "no_index")
    monkeypatch.setattr(demo_queries, "SentenceTransformerEmbedder", _MockDemoEmbedder)
    assert demo_queries.main(["--use-mock"]) == 0
    out = capsys.readouterr().out
    assert "| # | Query Type | Chosen Graph | Answer | Confidence | Total Cost | Total ms (excl. warm-up) | Escalations |" in out
    assert "simple_fast" in out
    assert "math_standard" in out
    assert "risky_verified" in out
    assert "Query 2" in out and "embedding_ms" in out
    assert "Query 3" in out and "embedding_ms" in out
