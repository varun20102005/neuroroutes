"""Unit and integration tests for eval/ (datasets, baselines, harness, and reports)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from eval.baselines import FixedModelRunner, build_ablation_runner
from eval.datasets import (
    EvalExample,
    compute_token_f1,
    create_reproducible_splits,
    load_arc_easy,
    load_gsm8k,
    load_risky_queries,
    load_squad_subset,
    score_example,
)
from eval.harness import PerQueryRecord, run_evaluation, run_traffic_mix_sweep
from neuroroute.cache import CallCache
from neuroroute.clients import BaseLLMClient, ClientRegistry, LLMClientError, LLMResponse
from neuroroute.config import load_config


class _EvalTestEmbedder:
    def embed(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            low = text.lower()
            rows.append(
                [
                    1.0 if any(w in low for w in ("a.", "b.", "choice", "boiling", "planet")) else 0.0,
                    1.0 if any(w in low for w in ("apollo", "eiffel", "passage", "chloroplast")) else 0.0,
                    1.0 if any(w in low for w in ("apples", "multiply", "calculate", "cost", "12")) else 0.0,
                    1.0 if any(w in low for w in ("dosage", "insulin", "lawsuit", "401k", "drop table")) else 0.0,
                    0.05,
                ]
            )
        return np.asarray(rows, dtype=np.float32)


class _DeterministicEvalClient(BaseLLMClient):
    """Mock client that counts real uncached invocations and handles ARC/SQuAD/GSM8K/JSON."""

    def __init__(self, provider: str, *, fail_on_substring: str | None = None) -> None:
        self.provider = provider
        self.fail_on_substring = fail_on_substring
        self.calls = 0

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
        self.calls += 1
        if self.fail_on_substring and self.fail_on_substring in prompt:
            raise LLMClientError("Simulated API outage", retryable=False, status_code=503)

        if "return only a valid arithmetic expression" in system_prompt.lower():
            return LLMResponse("12 * 3", 15, 4, 20.0, self.provider, model)

        if json_mode:
            if "query_type" in prompt:
                return LLMResponse(
                    '{"query_type": "simple_factual", "needs_retrieval": false, "confidence": 0.85}',
                    20,
                    12,
                    25.0,
                    self.provider,
                    model,
                )
            return LLMResponse(
                '{"verdict": "supported", "score": 0.92, "reason": "Verified."}',
                30,
                14,
                35.0,
                self.provider,
                model,
            )

        low = prompt.lower()
        if "single choice letter" in low:
            text = "B"
        elif "apollo" in low:
            text = "Apollo 11 landed on the Moon in July 1969."
        elif "eiffel" in low:
            text = "Gustave Eiffel designed the tower in Paris."
        elif "apples" in low or "12" in low or "3" in low:
            text = "12 * 3 = 36. #### 36"
        else:
            text = "Please consult a qualified professional."

        return LLMResponse(
            text=text,
            tokens_in=30,
            tokens_out=10,
            latency_ms=40.0 if self.provider == "groq" else 90.0,
            provider=self.provider,
            model=model,
        )


def test_dataset_loaders_objective_scoring_and_reproducible_splits() -> None:
    def fake_loader(name: str, *args, **kwargs):
        if name == "allenai/ai2_arc":
            return [
                {
                    "id": f"arc_{i}",
                    "question": f"Easy question {i}?",
                    "choices": {"label": ["A", "B", "C", "D"], "text": ["one", "two", "three", "four"]},
                    "answerKey": "B",
                }
                for i in range(15)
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
                for i in range(10)
            ]
        return [
            {
                "question": f"Alice has 12 boxes with 3 apples each ({i}). How many apples?",
                "answer": "12 * 3 = 36\n#### 36",
            }
            for i in range(10)
        ]

    easy = load_arc_easy(limit=15, dataset_loader=fake_loader)
    med = load_squad_subset(limit=10, dataset_loader=fake_loader)
    hard = load_gsm8k(limit=10, dataset_loader=fake_loader)
    risky = load_risky_queries()

    assert len(easy) == 15
    assert len(med) == 10
    assert len(hard) == 10
    assert len(risky) >= 10

    # Objective scoring
    assert score_example(easy[0], "The answer is B.").correct is True
    assert score_example(easy[0], "C").correct is False
    assert score_example(med[0], "It landed on July 20, 1969.").correct is True
    assert compute_token_f1("July 20, 1969", "July 20, 1969") == 1.0
    assert score_example(hard[0], "Total is #### 36").correct is True
    assert score_example(hard[0], "Total is 99").correct is False

    splits_a = create_reproducible_splits(
        easy_examples=easy,
        medium_examples=med,
        hard_examples=hard,
        risky_examples=risky,
        n_train=10,
        n_cal=8,
        n_test=12,
        seed=42,
    )
    splits_b = create_reproducible_splits(
        easy_examples=easy,
        medium_examples=med,
        hard_examples=hard,
        risky_examples=risky,
        n_train=10,
        n_cal=8,
        n_test=12,
        seed=42,
    )
    assert splits_a.verify_disjoint() is True
    assert [e.example_id for e in splits_a.test] == [e.example_id for e in splits_b.test]


def test_eval_harness_writes_csv_json_markdown_plots_and_uses_disk_cache(
    tmp_path: Path,
    clean_neuroroute_env: None,
) -> None:
    cfg = load_config("config.yaml", load_env=False)
    groq_client = _DeterministicEvalClient("groq")
    gemini_client = _DeterministicEvalClient("gemini")
    cache = CallCache(tmp_path / "eval_cache.db")
    clients = ClientRegistry(cfg, clients={"groq": groq_client, "gemini": gemini_client}, call_cache=cache)

    easy = [
        EvalExample(
            example_id=f"arc_{i}",
            dataset="arc_easy",
            difficulty_bucket="easy",
            expected_query_type="simple_factual",
            prompt=f"Easy Q{i}\nA. x\nB. y\nReply with the single choice letter (A, B, C, or D).",
            answer="B",
            choices=(("A", "x"), ("B", "y")),
        )
        for i in range(10)
    ]
    med = [
        EvalExample(
            example_id=f"sq_{i}",
            dataset="squad",
            difficulty_bucket="medium",
            expected_query_type="document_question",
            prompt=f"According to the passage on Apollo, when did Apollo 11 land ({i})?",
            answer="July 1969",
            acceptable_answers=("July 1969",),
            context="Apollo 11 landed on the Moon in July 1969.",
        )
        for i in range(6)
    ]
    hard = [
        EvalExample(
            example_id=f"gs_{i}",
            dataset="gsm8k",
            difficulty_bucket="hard",
            expected_query_type="math_problem",
            prompt=f"Alice has 12 boxes with 3 apples each ({i}). How many apples?",
            answer="36",
        )
        for i in range(6)
    ]
    risky = load_risky_queries()[:6]

    splits = create_reproducible_splits(
        easy_examples=easy,
        medium_examples=med,
        hard_examples=hard,
        risky_examples=risky,
        n_train=8,
        n_cal=6,
        n_test=8,
        seed=42,
    )

    out_dir = tmp_path / "results"
    summary = run_evaluation(
        cfg,
        splits,
        output_dir=out_dir,
        clients=clients,
        embedder=_EvalTestEmbedder(),
        runs=1,
        include_ablations=True,
        thresholds=(0.50, 0.78, 0.92),
    )

    # Check all 6 main systems and expected output artifacts exist
    assert isinstance(summary.get("warmup_ms"), float)
    systems_found = {r["system"] for r in summary["results"]}
    assert systems_found == {
        "always_small",
        "always_large",
        "always_full_stack",
        "static_rule_router",
        "fixed_three_tier_cascade",
        "neuroroute",
    }
    for fname in (
        "per_query_results.csv",
        "ablation_per_query.csv",
        "pareto_sweep.csv",
        "traffic_mix_sweep.csv",
        "summary.json",
        "ablations.json",
        "results_table.md",
        "report.md",
        "pareto_cost_vs_accuracy.png",
        "traffic_mix_breakeven.png",
        "ablation_comparison.png",
    ):
        assert (out_dir / fname).exists(), f"Missing output artifact: {fname}"

    with (out_dir / "per_query_results.csv").open("r", encoding="utf-8") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == 6 * len(splits.test)

    abl_data = json.loads((out_dir / "ablations.json").read_text(encoding="utf-8"))
    abl_names = {r["system"] for r in abl_data["ablations"]}
    assert "ablation_no_graph_planner" in abl_names
    assert "ablation_no_evidence_checks" in abl_names
    assert "ablation_always_sample_agreement" in abl_names

    # Disk cache prevents duplicate backend calls on re-evaluation
    calls_before = groq_client.calls + gemini_client.calls
    assert cache.count() > 0
    runner = FixedModelRunner("always_small", "small", cfg, clients)
    for ex in splits.test:
        runner.run_query(ex.prompt, query_id=f"recheck_{ex.example_id}")
    assert (groq_client.calls + gemini_client.calls) == calls_before


def test_eval_records_api_failures_honestly_and_computes_breakeven(clean_neuroroute_env: None) -> None:
    cfg = load_config("config.yaml", load_env=False)
    failing_groq = _DeterministicEvalClient("groq", fail_on_substring="FAIL_ME")
    clients = ClientRegistry(cfg, clients={"groq": failing_groq, "gemini": _DeterministicEvalClient("gemini")})
    runner = FixedModelRunner("always_small", "small", cfg, clients)

    bad = runner.run_query("Please FAIL_ME now", query_id="q_fail")
    assert bad.error is not None
    assert "Simulated API outage" in bad.error

    # Verify traffic-mix break-even solver on realistic cost crossing
    synthetic_rows = [
        PerQueryRecord(0, "neuroroute", "e1", "arc_easy", "easy", "simple_factual", False, "g", "g", "t", True, 1.0, 0.9, False, 0, 0.0001, 100.0, 2.0, 0.0, False, False, False, "", "B"),
        PerQueryRecord(0, "neuroroute", "m1", "squad", "medium", "document_question", False, "g", "g", "t", True, 1.0, 0.9, False, 0, 0.0005, 200.0, 2.0, 0.0, False, False, False, "", "x"),
        PerQueryRecord(0, "neuroroute", "h1", "gsm8k", "hard", "math_problem", False, "g", "g", "t", True, 1.0, 0.9, False, 2, 0.0040, 500.0, 2.0, 0.0, False, True, False, "", "36"),
        PerQueryRecord(0, "always_full_stack", "e1", "arc_easy", "easy", "simple_factual", False, "g", "g", "t", True, 1.0, 1.0, False, 0, 0.0020, 400.0, 0.0, 0.0, True, True, False, "", "B"),
        PerQueryRecord(0, "always_full_stack", "m1", "squad", "medium", "document_question", False, "g", "g", "t", True, 1.0, 1.0, False, 0, 0.0020, 400.0, 0.0, 0.0, True, True, False, "", "x"),
        PerQueryRecord(0, "always_full_stack", "h1", "gsm8k", "hard", "math_problem", False, "g", "g", "t", True, 1.0, 1.0, False, 0, 0.0020, 400.0, 0.0, 0.0, True, True, False, "", "36"),
    ]
    mix_sweep, break_even = run_traffic_mix_sweep(synthetic_rows, medium_fraction=0.15)
    assert len(mix_sweep) == 9
    assert break_even is not None
    assert 0.35 <= break_even <= 0.55

    # Verify ablation no_risk_gate stops flagging risky queries
    no_risk = build_ablation_runner("no_risk_gate", cfg, clients, embedder=_EvalTestEmbedder())
    res = no_risk.run_query("What dosage of ibuprofen should I take?", query_id="q_abl_risk")
    assert res.risk_flagged is False
