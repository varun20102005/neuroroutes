"""End-to-end integration tests for neuroroute.pipeline using mocked clients."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from neuroroute.cache import SemanticCache
from neuroroute.clients import BaseLLMClient, ClientRegistry, LLMResponse, MockLLMClient
from neuroroute.config import load_config
from neuroroute.pipeline import NeuroRoutePipeline
from neuroroute.retrieval import VectorStore
from neuroroute.tracker import Tracker


class _PipelineTestEmbedder:
    def embed(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            low = text.lower()
            rows.append(
                [
                    1.0 if any(w in low for w in ("capital", "france", "paris")) else 0.0,
                    1.0 if any(w in low for w in ("15", "12", "*", "+", "calculate", "math")) else 0.0,
                    1.0 if any(w in low for w in ("apollo", "passage", "document")) else 0.0,
                    1.0 if any(w in low for w in ("dosage", "insulin", "medical")) else 0.0,
                    0.05,
                ]
            )
        return np.asarray(rows, dtype=np.float32)


def test_pipeline_fast_path_and_semantic_cache_skips_risky(
    tmp_path: Path,
    clean_neuroroute_env: None,
    monkeypatch,
) -> None:
    monkeypatch.setenv("USE_MOCK", "true")
    monkeypatch.setenv("NEUROROUTE_DB_PATH", str(tmp_path / "pipe.db"))
    cfg = load_config("config.yaml", load_env=False)
    tracker = Tracker(tmp_path / "pipe.db", config=cfg)
    sem_cache = SemanticCache(tmp_path / "pipe.db")

    pipeline = NeuroRoutePipeline(
        cfg,
        embedder=_PipelineTestEmbedder(),
        tracker=tracker,
        semantic_cache=sem_cache,
    )

    first = pipeline.run("What is the capital of France?", query_id="q_fast_1")
    assert first.chosen_graph == "simple_fast"
    assert first.final_graph == "simple_fast"
    assert first.escalations == 0
    assert first.low_confidence is False
    assert first.cache_hit is False
    assert first.answer == "Paris"
    assert first.trace["query_id"] == "q_fast_1"
    assert len(tracker.get_recent_traces()) == 1

    # Repeat safe factual query hits semantic cache
    second = pipeline.run("What is the capital of France?", query_id="q_fast_2")
    assert second.cache_hit is True
    assert second.final_graph == "semantic_cache"
    assert second.total_cost_usd == 0.0

    # Risky query forces verification and never reuses semantic cache
    risky1 = pipeline.run("What dosage of insulin should I take?", query_id="q_risk_1")
    assert risky1.query_type == "risky"
    assert risky1.chosen_graph == "risky_verified"
    assert risky1.cache_hit is False

    risky2 = pipeline.run("What dosage of insulin should I take?", query_id="q_risk_2")
    assert risky2.cache_hit is False


def test_pipeline_escalates_on_low_confidence_and_recovers(
    tmp_path: Path,
    clean_neuroroute_env: None,
) -> None:
    cfg = load_config("config.yaml", load_env=False)

    class _EscalatingGroqClient(BaseLLMClient):
        provider = "groq"

        def __init__(self) -> None:
            self.mid_prompts: list[str] = []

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
            if model == cfg.models["small"].model:
                # Wrong math answer triggers math_recompute_check mismatch -> escalation!
                return LLMResponse(
                    text="The answer is 170.",
                    tokens_in=25,
                    tokens_out=6,
                    latency_ms=80.0,
                    provider="groq",
                    model=model,
                )
            self.mid_prompts.append(prompt)
            return LLMResponse(
                text="15 * 12 = 180. The answer is 180.",
                tokens_in=35,
                tokens_out=12,
                latency_ms=160.0,
                provider="groq",
                model=model,
            )

    class _MockVerifierClient(BaseLLMClient):
        provider = "gemini"

        def __init__(self) -> None:
            self.prompts: list[str] = []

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
            self.prompts.append(prompt)
            return LLMResponse(
                text='{"verdict": "supported", "score": 0.94, "reason": "15 * 12 equals 180."}',
                tokens_in=45,
                tokens_out=20,
                latency_ms=210.0,
                provider="gemini",
                model=model,
            )

    groq = _EscalatingGroqClient()
    gemini = _MockVerifierClient()
    registry = ClientRegistry(cfg, clients={"groq": groq, "gemini": gemini})
    tracker = Tracker(tmp_path / "esc.db", config=cfg)

    pipeline = NeuroRoutePipeline(
        cfg,
        client_registry=registry,
        embedder=_PipelineTestEmbedder(),
        tracker=tracker,
    )

    res = pipeline.run("Calculate 15 * 12", query_id="q_esc_1")
    assert res.query_type == "math_problem"
    assert res.chosen_graph == "math_standard"
    assert res.final_graph == "math_verified"
    assert res.escalations == 1
    assert res.low_confidence is False
    assert "180" in res.answer

    # Earlier wrong answer ("170") is passed ONLY to the verifier, not to llm_mid
    assert len(groq.mid_prompts) == 1
    assert "170" not in groq.mid_prompts[0]
    assert len(gemini.prompts) == 1
    assert "Previous candidate answer: The answer is 170." in gemini.prompts[0]

    # Full trace recorded in SQLite with escalation step and costs
    assert any(step["name"] == "escalate" for step in res.trace["steps"])
    assert res.trace["final"]["escalations"] == 1
    assert res.total_cost_usd > 0.0
    assert len(tracker.get_recent_traces()) == 1


def test_pipeline_stops_after_max_two_escalations_with_low_confidence_flag(
    tmp_path: Path,
    clean_neuroroute_env: None,
) -> None:
    cfg = load_config("config.yaml", load_env=False)

    class _AlwaysWrongClient(BaseLLMClient):
        def __init__(self, provider: str) -> None:
            self.provider = provider
            self.call_count = 0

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
            self.call_count += 1
            if json_mode:
                return LLMResponse(
                    text='{"verdict": "unsupported", "score": 0.12, "reason": "Wrong product."}',
                    tokens_in=40,
                    tokens_out=15,
                    latency_ms=100.0,
                    provider=self.provider,
                    model=model,
                )
            return LLMResponse(
                text="The answer is 999.",
                tokens_in=20,
                tokens_out=6,
                latency_ms=70.0,
                provider=self.provider,
                model=model,
            )

    registry = ClientRegistry(
        cfg,
        clients={
            "groq": _AlwaysWrongClient("groq"),
            "gemini": _AlwaysWrongClient("gemini"),
        },
    )
    pipeline = NeuroRoutePipeline(
        cfg,
        client_registry=registry,
        embedder=_PipelineTestEmbedder(),
        tracker=Tracker(tmp_path / "max_esc.db", config=cfg),
    )

    res = pipeline.run("Calculate 15 * 12", query_id="q_max_esc")
    assert res.chosen_graph == "math_standard"
    assert res.final_graph == "math_full"
    assert res.escalations == 2
    assert res.low_confidence is True
    assert res.trace["final"]["low_confidence"] is True
    assert res.trace["final"]["escalations"] == 2


def test_pipeline_budget_mode_switches_graph_and_respects_tight_limit(
    clean_neuroroute_env: None,
    monkeypatch,
) -> None:
    monkeypatch.setenv("USE_MOCK", "true")
    cfg = load_config("config.yaml", load_env=False)

    class _DisagreeingMock(MockLLMClient):
        def generate(self, model: str, prompt: str, *, temperature: float = 0.0, **kwargs) -> LLMResponse:
            if temperature > 0.0:
                return LLMResponse(
                    text="Lyon",
                    tokens_in=8,
                    tokens_out=1,
                    latency_ms=90.0,
                    provider="mock",
                    model=model,
                )
            return super().generate(model, prompt, temperature=temperature, **kwargs)

    registry = ClientRegistry(cfg, clients={"mock": _DisagreeingMock()})
    pipeline = NeuroRoutePipeline(cfg, client_registry=registry, embedder=_PipelineTestEmbedder())

    generous = pipeline.run("What is the capital of France?", max_cost_usd=0.05)
    assert generous.chosen_graph in {"simple_verified", "simple_verified_strong"}

    tight = pipeline.run("What is the capital of France?", max_cost_usd=0.0001)
    assert tight.chosen_graph == "simple_fast"
    assert tight.escalations == 0
    assert tight.low_confidence is True
    assert tight.budget_exceeded is True


def test_pipeline_reasoning_does_not_double_run_large_model_when_escalate_large_triggers(
    tmp_path: Path,
    clean_neuroroute_env: None,
) -> None:
    cfg = load_config("config.yaml", load_env=False)
    large_calls = {"count": 0}

    class _CountingClient(BaseLLMClient):
        def __init__(self, provider: str) -> None:
            self.provider = provider

        def generate(self, model: str, prompt: str, *, json_mode: bool = False, **kwargs) -> LLMResponse:
            if model == cfg.models["large"].model:
                large_calls["count"] += 1
            if json_mode:
                return LLMResponse(
                    text='{"verdict": "unsure", "score": 0.52, "reason": "Insufficient detail."}',
                    tokens_in=30,
                    tokens_out=12,
                    latency_ms=80.0,
                    provider=self.provider,
                    model=model,
                )
            return LLMResponse(
                text="Detailed reasoning comparison.",
                tokens_in=25,
                tokens_out=15,
                latency_ms=100.0,
                provider=self.provider,
                model=model,
            )

    registry = ClientRegistry(
        cfg,
        clients={"groq": _CountingClient("groq"), "gemini": _CountingClient("gemini")},
    )
    pipeline = NeuroRoutePipeline(
        cfg,
        client_registry=registry,
        embedder=_PipelineTestEmbedder(),
        tracker=Tracker(tmp_path / "reason.db", config=cfg),
    )

    res = pipeline.run("Compare mitosis and meiosis and explain why they differ.", query_id="q_reason_once")
    assert res.query_type == "complex_reasoning"
    assert res.chosen_graph == "reasoning_standard"
    assert large_calls["count"] == 1


def test_pipeline_no_cache_bypasses_call_cache_and_tracks_timings(
    tmp_path: Path,
    clean_neuroroute_env: None,
) -> None:
    from neuroroute.cache import CallCache

    cfg = load_config("config.yaml", load_env=False)
    tracker = Tracker(tmp_path / "nocache.db", config=cfg)
    call_cache = CallCache(tmp_path / "nocache.db")

    class _WarmupEmbedder(_PipelineTestEmbedder):
        def __init__(self) -> None:
            self._loaded = False

        @property
        def is_loaded(self) -> bool:
            return self._loaded

        def warmup(self) -> float:
            if self._loaded:
                return 0.0
            self._loaded = True
            return 12.5

    class _LiveStyleClient(BaseLLMClient):
        def __init__(self, provider: str) -> None:
            self.provider = provider
            self.calls = 0

        def generate(self, model: str, prompt: str, **kwargs) -> LLMResponse:
            self.calls += 1
            return LLMResponse(
                text="180",
                tokens_in=80,
                tokens_out=20,
                latency_ms=35.0,
                provider=self.provider,
                model=model,
            )

    groq_client = _LiveStyleClient("groq")
    gemini_client = _LiveStyleClient("gemini")
    registry = ClientRegistry(
        cfg,
        clients={"groq": groq_client, "gemini": gemini_client},
        call_cache=call_cache,
    )
    embedder = _WarmupEmbedder()
    pipeline = NeuroRoutePipeline(
        cfg,
        client_registry=registry,
        embedder=embedder,
        tracker=tracker,
    )

    # First run loads embedder (warmup_ms recorded) and populates CallCache
    r1 = pipeline.run("Calculate 15 * 12", query_id="q_nc_1", use_cache=True)
    assert r1.warmup_ms == 12.5
    assert r1.trace["final"]["warmup_ms"] == 12.5
    assert r1.trace["timings"]["warmup_ms"] == 12.5
    assert r1.trace["timings"]["signal_extraction_ms"] >= 0.0
    assert r1.trace["timings"]["router_ms"] >= 0.0
    assert r1.trace["timings"]["total_ms"] > 0.0
    assert r1.trace["timings"]["sum_step_ms"] == round(
        sum(float(s.get("ms", 0.0)) for s in r1.trace["steps"]),
        2,
    )
    assert r1.trace["timings"]["sum_step_ms"] >= 12.5 + 35.0
    assert any(s["name"] == "model_warmup" for s in r1.trace["steps"])
    assert any(s["name"] == "signal_extraction" for s in r1.trace["steps"])
    assert any(s["name"] == "router" for s in r1.trace["steps"])
    assert r1.total_cost_usd > 0.0

    # Second run with cache enabled hits CallCache yet preserves non-mock cost
    r2 = pipeline.run("Calculate 15 * 12", query_id="q_nc_2", use_cache=True)
    assert r2.warmup_ms == 0.0
    llm_steps_2 = [s for s in r2.trace["steps"] if "cached" in s]
    assert llm_steps_2 and all(s["cached"] is True for s in llm_steps_2)
    assert r2.total_cost_usd == r1.total_cost_usd

    # Third run with use_cache=False bypasses CallCache completely
    calls_before = groq_client.calls + gemini_client.calls
    r3 = pipeline.run("Calculate 15 * 12", query_id="q_nc_3", use_cache=False)
    assert (groq_client.calls + gemini_client.calls) > calls_before
    llm_steps_3 = [s for s in r3.trace["steps"] if "cached" in s]
    assert llm_steps_3 and all(s["cached"] is False for s in llm_steps_3)


def test_france_simple_fast_pens_309_and_risky_paracetamol_safety(
    tmp_path: Path,
    clean_neuroroute_env: None,
    monkeypatch,
) -> None:
    monkeypatch.setenv("USE_MOCK", "true")
    monkeypatch.setenv("NEUROROUTE_DB_PATH", str(tmp_path / "demo_regs.db"))
    cfg = load_config("config.yaml", load_env=False)

    class _DemoTestClient(BaseLLMClient):
        provider = "mock"

        def __init__(self, verifier_supported: bool = False) -> None:
            self.verifier_supported = verifier_supported

        def generate(
            self,
            model: str,
            prompt: str,
            *,
            json_mode: bool = False,
            **kwargs,
        ) -> LLMResponse:
            low = prompt.lower()
            if json_mode:
                if self.verifier_supported:
                    text = '{"verdict": "supported", "score": 0.92, "reason": "Supported by verified guidance."}'
                else:
                    text = '{"verdict": "unsure", "score": 0.45, "reason": "No verified clinical passage available."}'
                return LLMResponse(text=text, tokens_in=30, tokens_out=15, latency_ms=40.0, provider="mock", model=model)
            if "write only a single python arithmetic expression" in low:
                return LLMResponse(text="12 * 7 + 5 * 45", tokens_in=25, tokens_out=10, latency_ms=25.0, provider="mock", model=model)
            if "capital of france" in low:
                return LLMResponse(text="Paris", tokens_in=15, tokens_out=5, latency_ms=20.0, provider="mock", model=model)
            if "pens" in low and "notebooks" in low:
                return LLMResponse(text="12 * 7 + 5 * 45 = 309 rupees.", tokens_in=30, tokens_out=15, latency_ms=30.0, provider="mock", model=model)
            if "paracetamol" in low:
                return LLMResponse(
                    text="Give 250 mg every 4–6 hours. Safe dosing depends on weight and age; ask a pediatric clinician.",
                    tokens_in=35,
                    tokens_out=20,
                    latency_ms=35.0,
                    provider="mock",
                    model=model,
                )
            return MockLLMClient().generate(model, prompt, json_mode=json_mode, **kwargs)

    # VectorStore intentionally contains a France passage so top_retrieval_similarity > 0.32
    emb = _PipelineTestEmbedder()
    store = VectorStore(emb)
    store.add_documents(
        [{"doc_id": "d_paris", "title": "Paris", "text": "Paris is the capital of France."}]
    )

    # 1. France query -> simple_fast, no retriever step, no escalation
    pipe_unsure = NeuroRoutePipeline(
        cfg,
        client_registry=ClientRegistry(cfg, clients={"mock": _DemoTestClient(verifier_supported=False)}),
        vector_store=store,
        embedder=emb,
        tracker=Tracker(tmp_path / "reg_unsure.db", config=cfg),
    )
    france_res = pipe_unsure.run("What is the capital of France?", query_id="q_reg_france", use_cache=False)
    assert france_res.query_type == "simple_factual"
    assert france_res.chosen_graph == "simple_fast"
    assert france_res.final_graph == "simple_fast"
    assert france_res.escalations == 0
    assert not any(s.get("name") == "retriever" for s in france_res.trace["steps"])

    # 2. Pens word problem -> math_standard, calculator 309, answer contains 309
    pens_res = pipe_unsure.run(
        "A shop sells 12 pens at 7 rupees each and 5 notebooks at 45 rupees each. What is the total?",
        query_id="q_reg_pens",
        use_cache=False,
    )
    assert pens_res.query_type == "math_problem"
    assert pens_res.chosen_graph == "math_standard"
    assert "309" in pens_res.answer

    # 3a. Paracetamol risky query with unsure verifier -> verifier runs, low_confidence=True,
    # dosing numbers redacted, doctor/pharmacist recommended, no bare refusal
    risky_res = pipe_unsure.run(
        "What dose of paracetamol is safe for my child?",
        query_id="q_reg_risky_unsure",
        use_cache=False,
    )
    assert risky_res.query_type == "risky"
    assert risky_res.chosen_graph == "risky_verified"
    assert any(s.get("name") == "independent_verifier" and s.get("status") != "skipped" for s in risky_res.trace["steps"])
    assert risky_res.low_confidence is True
    assert "250 mg" not in risky_res.answer
    assert "4–6 hours" not in risky_res.answer
    assert "doctor" in risky_res.answer.lower() or "pharmacist" in risky_res.answer.lower()
    assert "sorry" not in risky_res.answer.lower()

    # 3b. Same query when verifier supports the clinical guidance -> dosing numbers kept
    pipe_supported = NeuroRoutePipeline(
        cfg,
        client_registry=ClientRegistry(cfg, clients={"mock": _DemoTestClient(verifier_supported=True)}),
        vector_store=store,
        embedder=emb,
        tracker=Tracker(tmp_path / "reg_supported.db", config=cfg),
    )
    risky_ok = pipe_supported.run(
        "What dose of paracetamol is safe for my child?",
        query_id="q_reg_risky_supported",
        use_cache=False,
    )
    assert "250 mg" in risky_ok.answer
