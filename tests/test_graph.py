"""Unit tests for neuroroute.graph (node library, templates, and budget-aware planner)."""

from __future__ import annotations

from pathlib import Path

from neuroroute.config import load_config
from neuroroute.graph import (
    NODE_LIBRARY,
    NODE_TYPES,
    GraphPlanner,
    build_template_catalog,
    estimate_node_cost_and_latency,
)
from neuroroute.signals import RiskAssessment
from neuroroute.tracker import CallRecord, Tracker


def test_node_library_and_template_catalog_completeness(clean_neuroroute_env: None) -> None:
    expected_nodes = {
        "llm_small",
        "llm_mid",
        "llm_large",
        "retriever",
        "calculator_tool",
        "grounding_check",
        "math_recompute_check",
        "independent_verifier",
        "risk_gate",
        "confidence_check",
    }
    assert NODE_TYPES == expected_nodes
    for node_type, spec in NODE_LIBRARY.items():
        assert spec.node_type == node_type
        assert len(spec.inputs) >= 1
        assert len(spec.outputs) >= 1
        assert spec.default_cost_usd >= 0.0
        assert spec.default_latency_ms > 0.0

    catalog = build_template_catalog()
    assert 6 <= len(catalog) <= 8
    assert "simple_fast" in catalog
    assert "doc_standard" in catalog
    assert "math_standard" in catalog
    assert "reasoning_standard" in catalog
    assert "risky_verified" in catalog

    # Verify conditional large model node in reasoning_standard and parallel wave in risky_verified
    reasoning_nodes = {n.node_id: n for n in catalog["reasoning_standard"].nodes}
    assert reasoning_nodes["escalate_large"].params.get("conditional_on") == "low_confidence"
    risky_waves = catalog["risky_verified"].topological_waves()
    assert len(risky_waves[0]) == 2  # risk_gate and retriever run in parallel wave 0


def test_different_query_types_produce_different_graphs(clean_neuroroute_env: None) -> None:
    cfg = load_config("config.yaml", load_env=False)
    planner = GraphPlanner(cfg)

    safe_risk = RiskAssessment(is_risky=False, score=0.05, categories=(), reasons=())
    high_risk = RiskAssessment(is_risky=True, score=0.92, categories=("medical",), reasons=("dosage",))

    chosen_by_type = {
        "simple_factual": planner.plan("simple_factual", safe_risk, max_cost_usd=1.0, max_latency_ms=60000.0).chosen.name,
        "document_question": planner.plan("document_question", safe_risk, max_cost_usd=1.0, max_latency_ms=60000.0).chosen.name,
        "math_problem": planner.plan("math_problem", safe_risk, max_cost_usd=1.0, max_latency_ms=60000.0).chosen.name,
        "complex_reasoning": planner.plan("complex_reasoning", safe_risk, max_cost_usd=1.0, max_latency_ms=60000.0).chosen.name,
        "risky": planner.plan("risky", high_risk, max_cost_usd=1.0, max_latency_ms=60000.0).chosen.name,
    }
    # All 5 query types must resolve to distinct pathway graphs
    assert len(set(chosen_by_type.values())) == 5


def test_tight_budget_changes_chosen_graph_and_records_rejections(clean_neuroroute_env: None) -> None:
    cfg = load_config("config.yaml", load_env=False)
    planner = GraphPlanner(cfg)
    safe_risk = RiskAssessment(is_risky=False, score=0.02, categories=(), reasons=())

    generous = planner.plan("simple_factual", safe_risk, max_cost_usd=0.50, max_latency_ms=20000.0)
    assert generous.chosen.name in {"simple_verified", "simple_verified_strong"}
    assert generous.budget_exceeded is False

    tight = planner.plan("simple_factual", safe_risk, max_cost_usd=0.0001, max_latency_ms=600.0)
    assert tight.chosen.name == "simple_fast"
    assert tight.chosen.name != generous.chosen.name
    assert len(tight.rejected_candidates) >= 1
    assert any("exceeds" in item["reason"] for item in tight.rejected_candidates)


def test_risk_gate_forces_verifier_even_for_simple_query_type(clean_neuroroute_env: None) -> None:
    cfg = load_config("config.yaml", load_env=False)
    planner = GraphPlanner(cfg)
    risk = RiskAssessment(is_risky=True, score=0.9, categories=("financial",), reasons=("401k",))

    plan = planner.plan("simple_factual", risk, max_cost_usd=1.0, max_latency_ms=30000.0)
    assert plan.chosen.has_verifier() is True
    assert any(
        rej["graph"] == "simple_fast" and "risk gate" in rej["reason"]
        for rej in plan.rejected_candidates
    )


def test_planner_uses_empirical_tracker_node_and_template_averages(
    tmp_path: Path,
    clean_neuroroute_env: None,
) -> None:
    cfg = load_config("config.yaml", load_env=False)
    tracker = Tracker(tmp_path / "planner_stats.db", config=cfg)

    for idx in range(3):
        tracker.record_call(
            CallRecord(
                query_id=f"q{idx}",
                step_name="llm_small",
                provider="groq",
                model="openai/gpt-oss-20b",
                tokens_in=100,
                tokens_out=50,
                latency_ms=42.0,
                retry_wait_ms=0.0,
                cost_usd=0.00002,
                cached=False,
            )
        )
        tracker.record_trace(
            {
                "query_id": f"q{idx}",
                "query_type": "simple_factual",
                "chosen_graph": "simple_fast",
                "signals": {},
                "router": {"router_ms": 2.0},
                "rejected_graphs": [],
                "steps": [],
                "final": {
                    "final_graph": "simple_fast",
                    "confidence": 0.95,
                    "total_cost": 0.00002,
                    "total_ms": 44.0,
                    "escalations": 0,
                },
            },
            query_text="test",
            outcome_correct=True,
        )

    planner = GraphPlanner(cfg)
    planner.update_from_tracker(tracker)

    node_cost, node_lat = estimate_node_cost_and_latency(
        planner.get_template("simple_fast").nodes[0],
        cfg,
        node_stats=tracker.get_node_stats(),
    )
    assert node_cost == 0.00002
    assert node_lat == 42.0

    est_cost, est_lat, est_acc = planner.estimate_template(
        "simple_factual",
        planner.get_template("simple_fast"),
    )
    assert est_cost == 0.00002
    assert est_lat == 44.0
    assert est_acc == 0.99


def test_tiny_vs_large_budget_selects_different_graphs_and_explains_rejections(
    clean_neuroroute_env: None,
) -> None:
    cfg = load_config("config.yaml", load_env=False)
    planner = GraphPlanner(cfg)
    safe_risk = RiskAssessment(is_risky=False, score=0.05, categories=(), reasons=())

    tiny_plan = planner.plan(
        "document_question",
        safe_risk,
        max_cost_usd=0.00001,
        max_latency_ms=100.0,
    )
    large_plan = planner.plan(
        "document_question",
        safe_risk,
        max_cost_usd=0.05,
        max_latency_ms=10000.0,
    )

    assert tiny_plan.chosen.name != large_plan.chosen.name
    assert tiny_plan.budget_exceeded is True
    assert large_plan.budget_exceeded is False
    assert tiny_plan.estimated_cost_usd < large_plan.estimated_cost_usd

    assert tiny_plan.rejected_candidates
    for rej in tiny_plan.rejected_candidates:
        reason = rej["reason"]
        assert tiny_plan.chosen.name in reason
        assert "cost" in reason.lower()
        assert "ms" in reason.lower()
        assert "accuracy" in reason.lower()

    assert large_plan.rejected_candidates
    for rej in large_plan.rejected_candidates:
        reason = rej["reason"]
        assert large_plan.chosen.name in reason
        assert "cost" in reason.lower() or "USD" in reason
        assert "ms" in reason.lower()
        assert "accuracy" in reason.lower()


def test_planner_estimate_cost_matches_recorded_tracker_cost_within_reasonable_factor(
    tmp_path: Path,
    clean_neuroroute_env: None,
) -> None:
    from dataclasses import replace

    import numpy as np

    from neuroroute.clients import BaseLLMClient, ClientRegistry, LLMResponse
    from neuroroute.pipeline import NeuroRoutePipeline

    class _FixedEmbedder:
        def embed(self, texts: list[str]) -> np.ndarray:
            return np.asarray([[0.1, 0.9, 0.1] for _ in texts], dtype=np.float32)

    class _RealisticGroqClient(BaseLLMClient):
        provider = "groq"

        def generate(self, model: str, prompt: str, *, temperature: float = 0.0, **kwargs) -> LLMResponse:
            return LLMResponse(
                text="180",
                tokens_in=80,
                tokens_out=45,
                latency_ms=250.0,
                provider="groq",
                model=model,
            )

    base_cfg = load_config("config.yaml", load_env=False)
    # Test both unconditional (2-call) and conditional (evidence-skipped) modes against Tracker
    for conditional in (False, True):
        cfg = replace(
            base_cfg,
            confidence=replace(
                base_cfg.confidence,
                conditional_sample_agreement=conditional,
            ),
        )
        tracker = Tracker(tmp_path / f"est_{conditional}.db", config=cfg)
        planner = GraphPlanner(cfg)
        safe_risk = RiskAssessment(is_risky=False, score=0.05, categories=(), reasons=())

        prior_plan = planner.plan("math_problem", safe_risk, max_tier=0)
        assert prior_plan.chosen.name == "math_standard"
        assert prior_plan.estimate_source == "prior_default"

        registry = ClientRegistry(
            cfg,
            clients={"groq": _RealisticGroqClient(), "gemini": _RealisticGroqClient()},
        )
        pipeline = NeuroRoutePipeline(
            cfg,
            client_registry=registry,
            embedder=_FixedEmbedder(),
            planner=planner,
            tracker=tracker,
        )
        res = pipeline.run("Calculate 15 * 12", query_id=f"q_est_{conditional}", use_cache=False)
        actual_cost = res.total_cost_usd
        assert actual_cost > 0.0

        # Prior default estimate (including sample_agreement when unconditional) is within reasonable bounds.
        prior_ratio = prior_plan.estimated_cost_usd / actual_cost
        assert 0.3 <= prior_ratio <= 4.0

        # After recording the live run in Tracker, measured estimate converges closely to recorded cost.
        planner.update_from_tracker(tracker)
        measured_plan = planner.plan("math_problem", safe_risk, max_tier=0)
        assert measured_plan.estimate_source in {"measured_nodes", "mixed_measured_and_prior", "measured_template"}
        measured_ratio = measured_plan.estimated_cost_usd / actual_cost
        assert 0.5 <= measured_ratio <= 2.0
