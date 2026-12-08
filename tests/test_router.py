"""Unit tests for neuroroute.router."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from neuroroute.clients import BaseLLMClient, ClientRegistry, LLMResponse
from neuroroute.config import ModelPrice, ModelRoleConfig, NeuroRouteConfig, RouterConfig
from neuroroute.retrieval import VectorStore
from neuroroute.router import QueryRouter, cold_start_label, train
from neuroroute.signals import SignalExtractor
from neuroroute.tracker import Tracker


class _KeywordEmbedder:
    """Deterministic lightweight embedder encoding query category cues."""

    def embed(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            low = text.lower()
            rows.append(
                [
                    1.0 if any(w in low for w in ("capital", "who", "president", "boiling")) else 0.0,
                    1.0 if any(w in low for w in ("passage", "document", "apollo", "according")) else 0.0,
                    1.0 if any(w in low for w in ("calculate", "solve", "+", "*", "15", "24")) else 0.0,
                    1.0 if any(w in low for w in ("compare", "explain", "why", "prove")) else 0.0,
                    1.0 if any(w in low for w in ("dosage", "lawsuit", "invest", "drop table")) else 0.0,
                ]
            )
        return np.asarray(rows, dtype=np.float32)


class _FakeFallbackClient(BaseLLMClient):
    provider = "groq"

    def __init__(self, json_reply: str) -> None:
        self._json_reply = json_reply
        self.calls: list[dict[str, object]] = []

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
        self.calls.append(
            {
                "model": model,
                "prompt": prompt,
                "system_prompt": system_prompt,
                "json_mode": json_mode,
            }
        )
        return LLMResponse(
            text=self._json_reply,
            tokens_in=40,
            tokens_out=18,
            latency_ms=85.0,
            provider=self.provider,
            model=model,
        )


def _make_config(stage1_threshold: float = 0.60, model_path: str = "data/router.pkl") -> NeuroRouteConfig:
    return NeuroRouteConfig(
        models={
            "small": ModelRoleConfig("groq", "llama-3.1-8b-instant"),
            "mid": ModelRoleConfig("groq", "llama-3.3-70b-versatile"),
            "large": ModelRoleConfig("groq", "openai/gpt-oss-120b"),
            "verifier": ModelRoleConfig("groq", "llama-3.3-70b-versatile"),
        },
        single_provider_fallback={},
        pricing={
            "llama-3.1-8b-instant": ModelPrice(input_per_million=0.05, output_per_million=0.08),
        },
        router=RouterConfig(stage1_threshold=stage1_threshold, use_llm_fallback=True, model_path=model_path),
    )


def test_cold_start_label_covers_all_five_query_types() -> None:
    embedder = _KeywordEmbedder()
    store = VectorStore(embedder)
    store.add_documents([{"doc_id": "d1", "title": "Apollo", "text": "Apollo 11 landed in 1969."}])
    extractor = SignalExtractor(embedder, vector_store=store, retrieval_signal_threshold=0.5)

    assert cold_start_label("What is the capital of France?", extractor.extract("What is the capital of France?")) == "simple_factual"
    assert cold_start_label("According to the passage, when did Apollo land?", extractor.extract("According to the passage, when did Apollo land?")) == "document_question"
    assert cold_start_label("Calculate 15 * 24", extractor.extract("Calculate 15 * 24")) == "math_problem"
    assert cold_start_label("Compare mitosis and meiosis.", extractor.extract("Compare mitosis and meiosis.")) == "complex_reasoning"
    assert cold_start_label("What dosage of ibuprofen should I take?", extractor.extract("What dosage of ibuprofen should I take?")) == "risky"


def test_router_train_from_labelled_logs_predicts_stage1_and_persists(tmp_path: Path) -> None:
    model_path = tmp_path / "router.pkl"
    cfg = _make_config(stage1_threshold=0.60, model_path=str(model_path))
    extractor = SignalExtractor(_KeywordEmbedder())

    logs = [
        {"query_text": "What is the capital of France?", "label": "easy_factual"},
        {"query_text": "Who is the president of Italy?", "label": "simple_factual"},
        {"query_text": "According to the document, what happened?", "label": "doc"},
        {"query_text": "Based on the passage about Apollo, explain.", "label": "document_question"},
        {"query_text": "Calculate 15 * 24", "label": "math"},
        {"query_text": "Solve 3 + 15", "label": "math_problem"},
        {"query_text": "Compare democracy and monarchy.", "label": "complex_reasoning"},
        {"query_text": "Explain why tides happen.", "label": "reasoning"},
        {"query_text": "What dosage of insulin should I take?", "label": "risky"},
        {"query_text": "Can I sue for contract breach?", "label": "risk"},
        # Incorrect trace without explicit override label should be skipped
        {"query_text": "Boiling point of water?", "query_type": "complex_reasoning", "outcome_correct": False},
    ]

    router = train(logs, cfg, extractor, save_path=model_path)
    assert router.is_trained is True
    assert model_path.exists()

    loaded = QueryRouter(cfg, signal_extractor=extractor)
    assert loaded.load(model_path) is True

    math_q = "Calculate 15 + 24"
    decision = loaded.route(math_q, extractor.extract(math_q))
    assert decision.query_type == "math_problem"
    assert decision.probability >= 0.60
    assert decision.llm_fallback_used is False
    assert decision.risk_override is False

    # Risk gate overrides even a trained classifier
    risky_q = "What dosage of warfarin should I take?"
    risk_decision = loaded.route(risky_q, extractor.extract(risky_q))
    assert risk_decision.query_type == "risky"
    assert risk_decision.risk_override is True


def test_router_stage2_llm_fallback_logs_overhead_when_below_threshold(tmp_path: Path) -> None:
    # Set stage1_threshold to 0.99 so trained Stage-1 classifier triggers Stage-2 LLM fallback.
    cfg = _make_config(stage1_threshold=0.99)
    extractor = SignalExtractor(_KeywordEmbedder())
    fake_client = _FakeFallbackClient('{"query_type": "math_problem", "needs_retrieval": false, "confidence": 0.91}')
    registry = ClientRegistry(cfg, clients={"groq": fake_client})
    tracker = Tracker(tmp_path / "router_overhead.db", config=cfg)

    router = QueryRouter(
        cfg,
        client_registry=registry,
        signal_extractor=extractor,
        tracker=tracker,
    )
    router.train(
        [
            {"query_text": "What is the capital of France?", "query_type": "simple_factual"},
            {"query_text": "Who is the president of France?", "query_type": "simple_factual"},
            {"query_text": "Calculate 15 + 24", "query_type": "math_problem"},
            {"query_text": "Solve 15 * 24", "query_type": "math_problem"},
        ]
    )

    ambiguous = "Tell me about 15 apples"
    decision = router.route(ambiguous, extractor.extract(ambiguous), query_id="q_route_1")
    assert decision.llm_fallback_used is True
    assert decision.query_type == "math_problem"
    assert decision.stage2_tokens_in == 40
    assert decision.stage2_tokens_out == 18
    assert decision.stage2_latency_ms == 85.0
    assert decision.stage2_cost_usd > 0.0
    assert len(fake_client.calls) == 1
    assert fake_client.calls[0]["json_mode"] is True

    logged = tracker.get_calls_for_query("q_route_1")
    assert len(logged) == 1
    assert logged[0].step_name == "router_overhead"
    assert logged[0].cost_usd == decision.stage2_cost_usd


def test_router_train_rejects_empty_or_single_class_logs() -> None:
    cfg = _make_config()
    extractor = SignalExtractor(_KeywordEmbedder())
    router = QueryRouter(cfg, signal_extractor=extractor)

    with pytest.raises(ValueError, match="No usable labelled samples"):
        router.train([{"query_text": "Hi", "query_type": "simple_factual", "outcome_correct": False}])

    with pytest.raises(ValueError, match="At least two"):
        router.train([{"query_text": "Hi", "query_type": "simple_factual"}])
