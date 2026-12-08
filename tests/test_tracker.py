"""Unit tests for neuroroute.tracker."""

from __future__ import annotations

from pathlib import Path

from neuroroute.clients import LLMResponse
from neuroroute.config import ModelPrice
from neuroroute.tracker import CallRecord, Tracker, build_trace


def test_tracker_records_calls_traces_and_stats(tmp_path: Path) -> None:
    tracker = Tracker(tmp_path / "tracker.db")
    tracker.record_call(
        CallRecord(
            query_id="q1",
            step_name="llm_small",
            provider="groq",
            model="openai/gpt-oss-20b",
            tokens_in=100,
            tokens_out=50,
            latency_ms=120.0,
            retry_wait_ms=0.0,
            cost_usd=0.0000225,
            cached=False,
        )
    )
    tracker.record_trace(
        {
            "query_id": "q1",
            "query_type": "simple_factual",
            "chosen_graph": "simple_fast",
            "signals": {"difficulty": 0.1},
            "router": {"prob": 0.9, "router_ms": 4.0},
            "rejected_graphs": [],
            "steps": [{"name": "llm_small", "cost": 0.0000225}],
            "final": {
                "final_graph": "simple_fast",
                "confidence": 0.91,
                "total_cost": 0.0000225,
                "total_ms": 124.0,
                "escalations": 0,
                "retry_wait_ms": 0.0,
                "low_confidence": False,
            },
        },
        query_text="What is the boiling point of water?",
        outcome_correct=True,
    )

    stats = tracker.get_template_stats()
    key = ("simple_factual", "simple_fast")
    assert key in stats
    assert stats[key].count == 1
    assert stats[key].accuracy == 1.0

    summary = tracker.get_summary_metrics()
    assert summary["total_queries"] == 1
    assert summary["escalation_rate"] == 0.0
    assert len(tracker.get_recent_traces()) == 1


def test_tracker_computes_cost_from_price_table_and_logs_trd_trace(tmp_path: Path) -> None:
    pricing = {
        "llama-3.1-8b-instant": ModelPrice(input_per_million=0.05, output_per_million=0.08),
        "gemini-3.8-flash": ModelPrice(input_per_million=0.75, output_per_million=3.75),
    }
    tracker = Tracker(tmp_path / "cost_tracker.db", pricing=pricing)

    fresh_resp = LLMResponse(
        text="42",
        tokens_in=200,
        tokens_out=50,
        latency_ms=110.0,
        provider="groq",
        model="llama-3.1-8b-instant",
        cached=False,
    )
    cached_resp = LLMResponse(
        text='{"verdict": "supported"}',
        tokens_in=150,
        tokens_out=20,
        latency_ms=85.0,
        provider="gemini",
        model="gemini-3.8-flash",
        cached=True,
    )
    mock_resp = LLMResponse(
        text="mocked",
        tokens_in=500,
        tokens_out=100,
        latency_ms=12.0,
        provider="mock",
        model="llama-3.1-8b-instant",
        cached=False,
    )

    logged_fresh = tracker.log_call("q_0042", "generate", fresh_resp)
    logged_cached = tracker.log_call("q_0042", "verify", cached_resp)
    logged_mock = tracker.log_call("q_0042", "mock_node", mock_resp)

    expected_cost = round((200 / 1_000_000) * 0.05 + (50 / 1_000_000) * 0.08, 8)
    expected_cached_cost = round((150 / 1_000_000) * 0.75 + (20 / 1_000_000) * 3.75, 8)
    assert logged_fresh.cost_usd == expected_cost
    assert logged_cached.cost_usd == expected_cached_cost
    assert logged_cached.latency_ms == 85.0
    assert logged_cached.cached is True
    assert logged_mock.cost_usd == 0.0

    calls = tracker.get_calls_for_query("q_0042")
    assert len(calls) == 3
    assert calls[0].step_name == "generate"
    assert calls[1].cached is True

    trace = build_trace(
        query_id="q_0042",
        query_type="math_problem",
        chosen_graph="math_calc_then_verify",
        rejected_graphs=[{"graph": "large_full", "reason": "exceeds latency budget"}],
        signals={"difficulty": 0.81, "needs_retrieval": False, "risk": 0.05},
        router={"tier": "math_problem", "prob": 0.74, "llm_fallback_used": False, "router_ms": 6.0},
        steps=[
            {
                "name": "generate",
                "model": "llama-3.1-8b-instant",
                "tokens_in": 200,
                "tokens_out": 50,
                "ms": 110.0,
                "cost": logged_fresh.cost_usd,
            },
            {"name": "verify", "model": "gemini-3.8-flash", "verdict": "supported", "ms": 5.0, "cost": 0.0},
        ],
        confidence=0.92,
        escalations=1,
    )
    tracker.record_trace(trace, query_text="What is 6 * 7?", outcome_correct=True)

    recent = tracker.get_recent_traces(limit=5)
    assert len(recent) == 1
    assert recent[0]["query_id"] == "q_0042"
    assert recent[0]["final"]["total_cost"] == expected_cost
    assert recent[0]["final"]["total_ms"] == 121.0
    assert recent[0]["rejected_graphs"][0]["reason"] == "exceeds latency budget"


def test_tracker_stats_exclude_mock_warmup_and_cached_zero(tmp_path: Path) -> None:
    pricing = {
        "openai/gpt-oss-20b": ModelPrice(input_per_million=0.075, output_per_million=0.30),
    }
    tracker = Tracker(tmp_path / "clean_stats.db", pricing=pricing)

    # 1. Mock call & legacy cached-zero call (must be excluded from node & template stats)
    tracker.log_call(
        "q_mock",
        "llm_small",
        LLMResponse(
            text="180",
            tokens_in=80,
            tokens_out=40,
            latency_ms=100.0,
            provider="mock",
            model="openai/gpt-oss-20b",
        ),
    )
    tracker.record_call(
        CallRecord(
            query_id="q_cached_zero",
            step_name="llm_small",
            provider="groq",
            model="openai/gpt-oss-20b",
            tokens_in=80,
            tokens_out=40,
            latency_ms=50.0,
            retry_wait_ms=0.0,
            cost_usd=0.0,
            cached=True,
        )
    )
    tracker.record_trace(
        {
            "query_id": "q_mock",
            "mode": "mock",
            "query_type": "math_problem",
            "chosen_graph": "math_standard",
            "signals": {},
            "router": {"router_ms": 1.0},
            "rejected_graphs": [],
            "steps": [{"name": "llm_small", "provider": "mock", "ms": 100.0, "cost": 0.0}],
            "final": {"final_graph": "math_standard", "confidence": 0.9, "total_cost": 0.0, "total_ms": 101.0},
        },
        query_text="Calculate 15 * 12",
    )
    tracker.record_trace(
        {
            "query_id": "q_legacy_warmup",
            "query_type": "math_problem",
            "chosen_graph": "math_standard",
            "signals": {},
            "router": {"router_ms": 1.0},
            "rejected_graphs": [],
            "steps": [{"name": "llm_small", "provider": "groq", "ms": 400.0, "cost": 0.00002}],
            "final": {"final_graph": "math_standard", "confidence": 0.9, "total_cost": 0.00002, "total_ms": 12000.0},
        },
        query_text="Calculate 15 * 12",
    )

    # 2. Valid non-mock calls + instrumented trace with separate warmup_ms
    r1 = tracker.log_call(
        "q_live",
        "llm_small",
        LLMResponse(
            text="180",
            tokens_in=80,
            tokens_out=40,
            latency_ms=300.0,
            provider="groq",
            model="openai/gpt-oss-20b",
            cached=False,
        ),
    )
    r2 = tracker.log_call(
        "q_live",
        "confidence_check_sample",
        LLMResponse(
            text="180",
            tokens_in=80,
            tokens_out=40,
            latency_ms=200.0,
            provider="groq",
            model="openai/gpt-oss-20b",
            cached=True,
        ),
    )
    live_cost = round((r1.cost_usd or 0.0) + (r2.cost_usd or 0.0), 8)
    tracker.record_trace(
        {
            "query_id": "q_live",
            "mode": "live",
            "query_type": "math_problem",
            "chosen_graph": "math_standard",
            "signals": {"warmup_ms": 9000.0},
            "router": {"router_ms": 1.0},
            "rejected_graphs": [],
            "steps": [
                {"name": "model_warmup", "ms": 9000.0, "cost": 0.0},
                {"name": "llm_small", "provider": "groq", "cached": False, "ms": 300.0, "cost": r1.cost_usd},
                {
                    "name": "sample_agreement_generation",
                    "provider": "groq",
                    "cached": True,
                    "ms": 200.0,
                    "cost": r2.cost_usd,
                },
            ],
            "final": {
                "final_graph": "math_standard",
                "confidence": 0.95,
                "total_cost": live_cost,
                "total_ms": 9520.0,
                "warmup_ms": 9000.0,
            },
            "timings": {"warmup_ms": 9000.0, "total_ms": 9520.0},
        },
        query_text="Calculate 15 * 12",
        outcome_correct=True,
    )

    node_stats = tracker.get_node_stats()
    assert node_stats["llm_small"] == (r1.cost_usd, 300.0)
    assert node_stats["confidence_check_sample"] == (r2.cost_usd, 200.0)
    assert node_stats["confidence_check_sample::openai/gpt-oss-20b"] == (r2.cost_usd, 200.0)

    tpl_stats = tracker.get_template_stats()
    stat = tpl_stats[("math_problem", "math_standard")]
    assert stat.count == 1
    assert stat.avg_cost_usd == live_cost
    assert stat.avg_latency_ms == 520.0  # 9520.0 - 9000.0 warmup_ms
    assert stat.accuracy == 1.0
