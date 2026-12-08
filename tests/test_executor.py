"""Unit tests for neuroroute.executor (DAG execution, concurrency, and traces)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from neuroroute.clients import BaseLLMClient, ClientRegistry, LLMResponse, MockLLMClient
from neuroroute.config import load_config
from neuroroute.executor import GraphExecutor
from neuroroute.graph import build_template_catalog
from neuroroute.retrieval import VectorStore
from neuroroute.tracker import Tracker


class _TopicEmbedder:
    def embed(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            low = text.lower()
            rows.append(
                [
                    1.0 if ("apollo" in low or "moon" in low or "1969" in low) else 0.0,
                    1.0 if ("paris" in low or "eiffel" in low) else 0.0,
                    0.05,
                ]
            )
        return np.asarray(rows, dtype=np.float32)


def test_executor_runs_independent_nodes_concurrently(
    tmp_path: Path,
    clean_neuroroute_env: None,
    monkeypatch,
) -> None:
    monkeypatch.setenv("USE_MOCK", "true")
    cfg = load_config("config.yaml", load_env=False)
    registry = ClientRegistry(cfg)
    catalog = build_template_catalog()
    tpl = catalog["doc_verified"]  # wave 2 runs grounding_check and independent_verifier concurrently

    class _SlowVerifier(BaseLLMClient):
        provider = "mock"

        def generate(self, model: str, prompt: str, **kwargs) -> LLMResponse:
            if "verify whether" in prompt.lower():
                time.sleep(0.06)
                return LLMResponse(
                    text='{"verdict": "supported", "score": 0.92, "reason": "ok"}',
                    tokens_in=20,
                    tokens_out=10,
                    latency_ms=60.0,
                    provider="mock",
                    model=model,
                )
            return MockLLMClient().generate(model, prompt, **kwargs)

    store = VectorStore(_TopicEmbedder())
    store.add_documents([{"doc_id": "d1", "title": "Apollo", "text": "Apollo 11 landed on the Moon in 1969."}])
    slow_registry = ClientRegistry(cfg, clients={"mock": _SlowVerifier()})
    executor = GraphExecutor(cfg, slow_registry, vector_store=store)

    def _slow_grounding(*args, **kwargs):
        time.sleep(0.06)
        from neuroroute.tools import GroundingCheckResult

        return GroundingCheckResult(
            available=True,
            score=1.0,
            supported_claims=("Apollo 11 landed in 1969.",),
            unsupported_claims=(),
            total_claims=1,
            note="1/1 supported",
        )

    monkeypatch.setattr("neuroroute.executor.grounding_check", _slow_grounding)

    started = time.perf_counter()
    result = executor.execute("When did Apollo 11 land on the Moon?", tpl, query_id="q_par_1")
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    # Parallel wave must overlap both 60ms sleeps (significantly under 120ms sequential sum)
    assert ("ground", "verify") in result.parallel_waves
    assert elapsed_ms < 110.0
    assert result.trace["query_id"] == "q_par_1"
    assert result.trace["chosen_graph"] == "doc_verified"
    assert len(result.trace["steps"]) == len(tpl.nodes)


def test_executor_math_pathway_and_tracker_logging(
    tmp_path: Path,
    clean_neuroroute_env: None,
    monkeypatch,
) -> None:
    monkeypatch.setenv("USE_MOCK", "true")
    cfg = load_config("config.yaml", load_env=False)
    registry = ClientRegistry(cfg)
    tracker = Tracker(tmp_path / "exec_tracker.db", config=cfg)
    executor = GraphExecutor(cfg, registry, tracker=tracker)
    tpl = build_template_catalog()["math_standard"]

    result = executor.execute("What is 12 * 8?", tpl, query_id="q_math_1")
    assert "96" in result.answer
    assert result.evidence["calc_result"].value == 96.0
    assert result.evidence["math_check"].matched is True
    assert result.confidence >= cfg.confidence.acceptance_threshold
    assert result.low_confidence is False
    # Conditional sample_agreement skips the 2nd call when math_recompute_check passes strongly
    assert len(tracker.get_calls_for_query("q_math_1")) == 1
    conf_step = [s for s in result.steps if s["name"] == "confidence_check"][0]
    assert conf_step["sample_agreement_skipped"] is True


def test_executor_conditional_large_node_skips_when_confident_and_runs_when_low(
    clean_neuroroute_env: None,
    monkeypatch,
) -> None:
    monkeypatch.setenv("USE_MOCK", "true")
    cfg = load_config("config.yaml", load_env=False)
    registry = ClientRegistry(cfg)
    tpl = build_template_catalog()["reasoning_standard"]

    high_exec = GraphExecutor(cfg, registry, confidence_scorer=lambda _: 0.91)
    res_high = high_exec.execute("Explain why tides occur.", tpl, query_id="q_cond_hi")
    skipped_steps = [s for s in res_high.steps if s["node_id"] == "escalate_large"]
    assert skipped_steps[0]["status"] == "skipped"
    assert res_high.low_confidence is False

    low_exec = GraphExecutor(cfg, registry, confidence_scorer=lambda _: 0.35)
    res_low = low_exec.execute("Explain why tides occur.", tpl, query_id="q_cond_lo")
    ran_steps = [s for s in res_low.steps if s["node_id"] == "escalate_large"]
    assert ran_steps[0].get("status") != "skipped"
    assert ran_steps[0]["name"] == "llm_large"


def test_executor_logs_second_sample_step_and_preserves_cached_cost(
    tmp_path: Path,
    clean_neuroroute_env: None,
) -> None:
    from neuroroute.cache import CallCache

    cfg = load_config("config.yaml", load_env=False)
    tracker = Tracker(tmp_path / "exec_sample.db", config=cfg)
    call_cache = CallCache(tmp_path / "exec_sample.db")

    class _TwoSampleGroqClient(BaseLLMClient):
        provider = "groq"

        def __init__(self) -> None:
            self.calls = 0

        def generate(self, model: str, prompt: str, *, temperature: float = 0.0, **kwargs) -> LLMResponse:
            self.calls += 1
            text = "Paris" if temperature == 0.0 else "Paris."
            return LLMResponse(
                text=text,
                tokens_in=60,
                tokens_out=15,
                latency_ms=42.0,
                provider="groq",
                model=model,
            )

    client = _TwoSampleGroqClient()
    registry = ClientRegistry(cfg, clients={"groq": client, "gemini": client}, call_cache=call_cache)
    tpl = build_template_catalog()["simple_fast"]
    executor = GraphExecutor(cfg, registry, embedder=_TopicEmbedder(), tracker=tracker)

    first = executor.execute("What is the capital of France?", tpl, query_id="q_sample_1")
    sample_steps = [s for s in first.steps if s["name"] == "sample_agreement_generation"]
    conf_steps = [s for s in first.steps if s["name"] == "confidence_check"]
    assert len(sample_steps) == 1
    assert len(conf_steps) == 1
    s_step = sample_steps[0]
    c_step = conf_steps[0]
    assert s_step["tokens_in"] == 60
    assert s_step["tokens_out"] == 15
    assert s_step["ms"] == 42.0
    assert s_step["cost"] > 0.0
    assert s_step["cached"] is False
    # Default parallel_sample_agreement=True runs simple_fast's sample concurrently with Wave 0
    assert s_step["parallel_with_main"] is True
    assert c_step["sample_agreement"] == 1.0
    assert c_step["sample_agreement_method"] == "normalized_exact_match"
    assert c_step["sample_parallel_with_main"] is True
    assert c_step["cost"] == 0.0
    assert first.total_cost_usd > 0.0

    # Cached run must preserve original non-mock cost and latency
    second = executor.execute("What is the capital of France?", tpl, query_id="q_sample_2", use_cache=True)
    cached_sample = [s for s in second.steps if s["name"] == "sample_agreement_generation"][0]
    assert cached_sample["cached"] is True
    assert cached_sample["cost"] == s_step["cost"]
    assert cached_sample["ms"] == 42.0
    assert second.total_cost_usd == first.total_cost_usd


def test_executor_skips_second_sample_when_strong_evidence_passes_and_compares_flag(
    tmp_path: Path,
    clean_neuroroute_env: None,
) -> None:
    from dataclasses import replace

    base_cfg = load_config("config.yaml", load_env=False)

    class _MathGroqClient(BaseLLMClient):
        provider = "groq"

        def __init__(self, answer_text: str) -> None:
            self.calls = 0
            self.answer_text = answer_text

        def generate(self, model: str, prompt: str, *, temperature: float = 0.0, **kwargs) -> LLMResponse:
            self.calls += 1
            return LLMResponse(
                text=self.answer_text,
                tokens_in=60,
                tokens_out=15,
                latency_ms=40.0,
                provider="groq",
                model=model,
            )

    tpl = build_template_catalog()["math_standard"]

    # 1. Conditional sampling ON + strong math recompute match -> second sample skipped (1 LLM call)
    cond_cfg = replace(
        base_cfg,
        confidence=replace(
            base_cfg.confidence,
            conditional_sample_agreement=True,
            parallel_sample_agreement=True,
        ),
    )
    client_cond = _MathGroqClient("180")
    exec_cond = GraphExecutor(
        cond_cfg,
        ClientRegistry(cond_cfg, clients={"groq": client_cond, "gemini": client_cond}),
        embedder=_TopicEmbedder(),
        tracker=Tracker(tmp_path / "cond.db", config=cond_cfg),
    )
    res_cond = exec_cond.execute("Calculate 15 * 12", tpl, query_id="q_cond_skip")
    assert client_cond.calls == 1
    assert [s for s in res_cond.steps if s["name"] == "sample_agreement_generation"] == []
    conf_cond = [s for s in res_cond.steps if s["name"] == "confidence_check"][0]
    assert conf_cond["sample_agreement"] is None
    assert conf_cond["sample_agreement_skipped"] is True
    assert "math_recompute_check" in str(conf_cond["sample_skipped_reason"])

    # 2. Conditional sampling ON + failed math recompute -> fallback sample runs sequentially
    client_fail = _MathGroqClient("170")
    exec_fail = GraphExecutor(
        cond_cfg,
        ClientRegistry(cond_cfg, clients={"groq": client_fail, "gemini": client_fail}),
        embedder=_TopicEmbedder(),
    )
    res_fail = exec_fail.execute("Calculate 15 * 12", tpl, query_id="q_cond_fallback")
    assert client_fail.calls == 2
    seq_sample = [s for s in res_fail.steps if s["name"] == "sample_agreement_generation"][0]
    assert seq_sample["parallel_with_main"] is False

    # 3. Conditional sampling OFF + parallel ON -> runs second sample concurrently with main call
    uncond_cfg = replace(
        base_cfg,
        confidence=replace(
            base_cfg.confidence,
            conditional_sample_agreement=False,
            parallel_sample_agreement=True,
        ),
    )
    client_uncond = _MathGroqClient("180")
    exec_uncond = GraphExecutor(
        uncond_cfg,
        ClientRegistry(uncond_cfg, clients={"groq": client_uncond, "gemini": client_uncond}),
        embedder=_TopicEmbedder(),
    )
    res_uncond = exec_uncond.execute("Calculate 15 * 12", tpl, query_id="q_uncond_par")
    assert client_uncond.calls == 2
    par_sample = [s for s in res_uncond.steps if s["name"] == "sample_agreement_generation"][0]
    conf_uncond = [s for s in res_uncond.steps if s["name"] == "confidence_check"][0]
    assert par_sample["parallel_with_main"] is True
    assert conf_uncond["sample_parallel_with_main"] is True
    assert res_uncond.total_cost_usd > res_cond.total_cost_usd
