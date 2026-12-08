"""Unit tests for app.dashboard helper functions and view logic."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from app.dashboard import (
    build_execution_graph_figure,
    check_api_key_status,
    compute_route_distribution,
    enforce_session_limit,
    format_budget_tradeoff_message,
    load_benchmark_artifacts,
    plot_route_distribution,
)
from neuroroute.config import load_config
from neuroroute.graph import build_template_catalog
from neuroroute.pipeline import PipelineResult
from neuroroute.signals import QuerySignals, RiskAssessment


def test_check_api_key_status_and_session_limit(clean_neuroroute_env: None) -> None:
    cfg = load_config("config.yaml", load_env=False)

    # Missing both keys when not in mock mode
    can_run, msg, level = check_api_key_status(cfg)
    assert can_run is False
    assert level == "error"
    assert "GROQ_API_KEY" in (msg or "")

    # Mock mode enabled works without keys
    mock_cfg = replace(cfg, use_mock=True)
    can_run_mock, msg_mock, level_mock = check_api_key_status(mock_cfg)
    assert can_run_mock is True
    assert level_mock == "info"
    assert "USE_MOCK" in (msg_mock or "")

    # Single-provider warning when only Groq key exists
    groq_only = replace(cfg, groq_api_key="g-key", gemini_api_key="")
    can_run_single, msg_single, level_single = check_api_key_status(groq_only)
    assert can_run_single is True
    assert level_single == "warning"
    assert "Single-provider" in (msg_single or "")

    # Dual-provider ready
    dual = replace(cfg, groq_api_key="g-key", gemini_api_key="gem-key")
    can_run_dual, _, level_dual = check_api_key_status(dual)
    assert can_run_dual is True
    assert level_dual == "success"

    # Session query limit enforcement
    assert enforce_session_limit(0, 25) == (True, 25)
    assert enforce_session_limit(24, 25) == (True, 1)
    assert enforce_session_limit(25, 25) == (False, 0)


def test_execution_graph_figure_and_budget_message(tmp_path: Path) -> None:
    tpl = build_template_catalog()["reasoning_standard"]
    steps = [
        {"node_id": "gen", "name": "llm_mid", "ms": 420.0, "cost": 0.0002},
        {"node_id": "verify", "name": "independent_verifier", "ms": 310.0, "cost": 0.0005},
        {"node_id": "conf", "name": "confidence_check", "ms": 4.0, "cost": 0.0},
        {"node_id": "escalate_large", "name": "llm_large", "status": "skipped", "ms": 0.0, "cost": 0.0},
    ]
    fig = build_execution_graph_figure(tpl, steps)
    out = tmp_path / "dag.png"
    fig.savefig(out)
    plt.close(fig)
    assert out.exists() and out.stat().st_size > 1000

    dummy_sig = QuerySignals(
        token_count=4,
        char_count=20,
        has_numbers=False,
        has_math_operators=False,
        reasoning_keyword_hits=0,
        doc_ref_hits=0,
        top_retrieval_similarity=0.0,
        needs_retrieval=False,
        difficulty=0.1,
        risk=RiskAssessment(False, 0.05, (), ()),
        feature_vector=[0.0] * 8,
        embedding=np.zeros(3, dtype=np.float32),
    )
    res = PipelineResult(
        query_id="q1",
        query_text="hi",
        answer="Paris",
        query_type="simple_factual",
        chosen_graph="simple_fast",
        final_graph="simple_fast",
        confidence=0.9,
        low_confidence=False,
        escalations=0,
        total_cost_usd=0.00005,
        total_latency_ms=100.0,
        router_ms=2.0,
        retry_wait_ms=0.0,
        budget_exceeded=False,
        budget_warning=None,
        cache_hit=False,
        trace={
            "rejected_graphs": [
                {"graph": "simple_verified", "reason": "exceeds cost budget ($0.0008 > $0.0001)"}
            ]
        },
        signals=dummy_sig,
    )
    msg = format_budget_tradeoff_message(res, 0.0001, 1000.0)
    assert "simple_fast" in msg
    assert "simple_verified" in msg


def test_load_benchmark_artifacts_and_route_distribution(tmp_path: Path) -> None:
    missing = load_benchmark_artifacts(tmp_path / "empty")
    assert missing["available"] is False

    res_dir = tmp_path / "results"
    res_dir.mkdir()
    (res_dir / "summary.json").write_text(
        json.dumps({"mode": "mock", "seed": 42, "results": [{"system": "neuroroute", "accuracy": 0.9}]}),
        encoding="utf-8",
    )
    (res_dir / "ablations.json").write_text(
        json.dumps({"ablations": [{"system": "ablation_no_calibration", "accuracy": 0.8}]}),
        encoding="utf-8",
    )
    (res_dir / "per_query_results.csv").write_text(
        "system,chosen_graph,final_graph,cost_usd,latency_ms,escalations\n"
        "neuroroute,simple_fast,simple_fast,0.00005,120.0,0\n",
        encoding="utf-8",
    )
    (res_dir / "pareto_cost_vs_accuracy.png").write_bytes(b"png")

    loaded = load_benchmark_artifacts(res_dir)
    assert loaded["available"] is True
    assert loaded["summary"]["mode"] == "mock"
    assert len(loaded["ablations"]) == 1
    assert "pareto" in loaded["plots"]

    dist = compute_route_distribution(
        [
            {"chosen_graph": "simple_fast", "final": {"final_graph": "simple_fast", "total_cost": 0.0001, "total_ms": 100.0, "escalations": 0}},
            {"chosen_graph": "math_standard", "final": {"final_graph": "math_verified", "total_cost": 0.0008, "total_ms": 400.0, "escalations": 1}},
            {"chosen_graph": "simple_fast", "final": {"final_graph": "simple_fast", "total_cost": 0.0001, "total_ms": 120.0, "escalations": 0}},
        ]
    )
    assert dist[0]["pathway"] == "simple_fast"
    assert dist[0]["count"] == 2
    assert dist[0]["share_pct"] == 66.7
    assert dist[1]["escalated_queries"] == 1

    fig = plot_route_distribution(dist)
    out_png = tmp_path / "dist.png"
    fig.savefig(out_png)
    plt.close(fig)
    assert out_png.exists() and out_png.stat().st_size > 1000
