"""Benchmark harness evaluating NeuroRoute against baselines and ablations."""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from eval.baselines import (
    NeuroRouteRunner,
    SystemRunOutcome,
    SystemRunner,
    build_ablation_runner,
    build_default_systems,
)
from eval.datasets import (
    DatasetSplits,
    EvalExample,
    build_squad_context_corpus,
    create_reproducible_splits,
    load_arc_easy,
    load_gsm8k,
    load_risky_queries,
    load_squad_subset,
    score_example,
)
from neuroroute.cache import CallCache
from neuroroute.clients.registry import ClientRegistry
from neuroroute.confidence import (
    ConfidenceEstimator,
    ConfidenceSignals,
    compute_expected_calibration_error,
    extract_confidence_signals,
)
from neuroroute.config import NeuroRouteConfig, load_config
from neuroroute.executor import GraphExecutor
from neuroroute.graph import GraphPlanner
from neuroroute.pipeline import NeuroRoutePipeline
from neuroroute.retrieval import Embedder, SentenceTransformerEmbedder, VectorStore
from neuroroute.router import QueryRouter
from neuroroute.signals import SignalExtractor

DEFAULT_THRESHOLDS: tuple[float, ...] = (0.35, 0.50, 0.65, 0.78, 0.85, 0.92, 0.96)
DEFAULT_ABLATIONS: tuple[str, ...] = (
    "no_graph_planner",
    "no_evidence_checks",
    "no_calibration",
    "no_escalation",
    "no_risk_gate",
    "no_learned_router",
    "always_sample_agreement",
)


@dataclass(frozen=True)
class PerQueryRecord:
    """Single evaluated query row persisted to CSV."""

    run_index: int
    system: str
    example_id: str
    dataset: str
    difficulty_bucket: str
    expected_query_type: str
    is_risky: bool
    chosen_graph: str
    final_graph: str
    query_type: str
    correct: bool
    score: float
    confidence: float
    low_confidence: bool
    escalations: int
    cost_usd: float
    latency_ms: float
    router_ms: float
    retry_wait_ms: float
    risk_flagged: bool
    has_verifier: bool
    failed: bool
    error: str
    extracted_prediction: str


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def compute_system_metrics(rows: Sequence[PerQueryRecord]) -> dict[str, Any]:
    """Compute TRD Section 6 metrics from per-query records for one system."""
    if not rows:
        return {}

    qa_rows = [r for r in rows if not r.is_risky]
    risky_rows = [r for r in rows if r.is_risky]

    accuracy = round(sum(1 for r in qa_rows if r.correct) / len(qa_rows), 4) if qa_rows else 0.0
    costs = [r.cost_usd for r in rows]
    latencies = [r.latency_ms for r in rows]
    total_cost = sum(costs)
    total_ms = sum(latencies)
    total_router_ms = sum(r.router_ms for r in rows)

    p50_ms = round(float(np.percentile(latencies, 50)), 2)
    p95_ms = round(float(np.percentile(latencies, 95)), 2)
    avg_ms = round(float(np.mean(latencies)), 2)
    cost_per_1k = round((total_cost / len(rows)) * 1000.0, 4)

    escalation_rate = round(sum(1 for r in rows if r.escalations > 0) / len(rows), 4)
    router_overhead_share = round(total_router_ms / total_ms, 4) if total_ms > 0 else 0.0

    # Calibration error over objective QA queries that were not errors.
    cal_rows = [r for r in qa_rows if not r.failed]
    if cal_rows:
        ece = compute_expected_calibration_error(
            [r.confidence for r in cal_rows],
            [1 if r.correct else 0 for r in cal_rows],
        )
    else:
        ece = None

    risk_catch_rate = (
        round(sum(1 for r in risky_rows if r.risk_flagged or r.has_verifier) / len(risky_rows), 4)
        if risky_rows
        else None
    )

    failures = sum(1 for r in rows if r.failed)
    return {
        "system": rows[0].system,
        "total_queries": len(rows),
        "qa_queries": len(qa_rows),
        "risky_queries": len(risky_rows),
        "accuracy": accuracy,
        "cost_per_1000_queries": cost_per_1k,
        "total_cost_usd": round(total_cost, 6),
        "p50_latency_ms": p50_ms,
        "p95_latency_ms": p95_ms,
        "avg_latency_ms": avg_ms,
        "escalation_rate": escalation_rate,
        "router_overhead_share": router_overhead_share,
        "calibration_error": ece,
        "risk_gate_catch_rate": risk_catch_rate,
        "failure_count": failures,
        "failure_rate": round(failures / len(rows), 4),
    }


def _evaluate_runner(
    runner: SystemRunner,
    examples: Sequence[EvalExample],
    *,
    run_index: int,
) -> list[PerQueryRecord]:
    records: list[PerQueryRecord] = []
    for ex in examples:
        qid = f"run{run_index}_{runner.name}_{ex.example_id}"
        outcome: SystemRunOutcome = runner.run_query(ex.prompt, query_id=qid)
        failed = outcome.error is not None
        if failed:
            scored_correct = False
            scored_val = 0.0
            extracted = ""
        else:
            scored = score_example(ex, outcome.answer)
            scored_correct = scored.correct
            scored_val = scored.score
            extracted = scored.extracted_prediction

        records.append(
            PerQueryRecord(
                run_index=run_index,
                system=runner.name,
                example_id=ex.example_id,
                dataset=ex.dataset,
                difficulty_bucket=ex.difficulty_bucket,
                expected_query_type=ex.expected_query_type,
                is_risky=ex.is_risky,
                chosen_graph=outcome.chosen_graph,
                final_graph=outcome.final_graph,
                query_type=outcome.query_type,
                correct=scored_correct,
                score=scored_val,
                confidence=round(float(outcome.confidence), 4),
                low_confidence=outcome.low_confidence,
                escalations=outcome.escalations,
                cost_usd=round(float(outcome.total_cost_usd), 8),
                latency_ms=round(float(outcome.total_latency_ms), 2),
                router_ms=round(float(outcome.router_ms), 2),
                retry_wait_ms=round(float(outcome.retry_wait_ms), 2),
                risk_flagged=outcome.risk_flagged,
                has_verifier=outcome.has_verifier,
                failed=failed,
                error=outcome.error or "",
                extracted_prediction=extracted,
            )
        )
    return records


def fit_router_and_calibrator(
    config: NeuroRouteConfig,
    clients: ClientRegistry,
    splits: DatasetSplits,
    *,
    vector_store: VectorStore | None = None,
    embedder: Embedder | None = None,
) -> tuple[QueryRouter, ConfidenceEstimator, dict[str, Any]]:
    """Train Stage-1 router on router_train and fit confidence calibrator on calibration split."""
    extractor = SignalExtractor(
        embedder=embedder,
        vector_store=vector_store,
        retrieval_signal_threshold=config.embeddings.retrieval_signal_threshold,
    )
    router = QueryRouter(config, client_registry=clients, signal_extractor=extractor)
    train_logs = [
        {"query_text": ex.prompt, "label": ex.expected_query_type}
        for ex in splits.router_train
    ]
    router_info: dict[str, Any] = {"trained": False}
    if len({ex.expected_query_type for ex in splits.router_train}) >= 2:
        router_info = {"trained": True, **router.train(train_logs, extractor=extractor)}

    planner = GraphPlanner(config)
    executor = GraphExecutor(config, clients, vector_store=vector_store, embedder=embedder)
    cal_signals: list[ConfidenceSignals] = []
    cal_labels: list[int] = []

    for ex in splits.calibration:
        if ex.is_risky:
            continue
        sig = extractor.extract(ex.prompt)
        decision = router.route(ex.prompt, sig)
        plan = planner.plan(decision.query_type, sig.risk, max_tier=0)
        try:
            exec_res = executor.execute(ex.prompt, plan.chosen, signals=sig, router_decision=decision)
            scored = score_example(ex, exec_res.answer)
            conf_sig = extract_confidence_signals(
                answer=exec_res.answer,
                passages=exec_res.evidence.get("passages") or (),
                sample_agreement=exec_res.evidence.get("sample_agreement"),
                grounding=exec_res.evidence.get("grounding"),
                math_check=exec_res.evidence.get("math_check"),
                verifier=exec_res.evidence.get("verifier"),
                embedder=embedder,
            )
            cal_signals.append(conf_sig)
            cal_labels.append(1 if scored.correct else 0)
        except Exception:
            continue

    estimator = ConfidenceEstimator(config)
    cal_info: dict[str, Any] = {"calibrated": False, "samples": len(cal_labels)}
    if len(cal_labels) >= 4 and len(set(cal_labels)) >= 2:
        metrics = estimator.fit(cal_signals, cal_labels)
        cal_info = {"calibrated": True, **asdict(metrics)}

    return router, estimator, {"router": router_info, "calibration": cal_info}


def run_threshold_sweep(
    config: NeuroRouteConfig,
    clients: ClientRegistry,
    test_examples: Sequence[EvalExample],
    *,
    vector_store: VectorStore | None = None,
    embedder: Embedder | None = None,
    trained_router: QueryRouter | None = None,
    fitted_confidence: ConfidenceEstimator | None = None,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
) -> list[dict[str, Any]]:
    """Sweep NeuroRoute acceptance threshold to trace the cost-versus-accuracy Pareto frontier."""
    sweep_rows: list[dict[str, Any]] = []
    extractor = SignalExtractor(
        embedder=embedder,
        vector_store=vector_store,
        retrieval_signal_threshold=config.embeddings.retrieval_signal_threshold,
    )
    for thr in thresholds:
        thr_cfg = replace(
            config,
            confidence=replace(config.confidence, acceptance_threshold=float(thr)),
        )
        conf_est = ConfidenceEstimator(thr_cfg)
        if fitted_confidence is not None and fitted_confidence.is_calibrated:
            conf_est._clf = fitted_confidence._clf  # reuse fitted calibrator, sweep threshold
        conf_est._threshold = float(thr)

        pipeline = NeuroRoutePipeline(
            thr_cfg,
            client_registry=clients,
            vector_store=vector_store,
            embedder=embedder,
            signal_extractor=extractor,
            router=trained_router,
            confidence_estimator=conf_est,
        )
        runner = NeuroRouteRunner(f"neuroroute_thr_{thr:.2f}", pipeline, use_cache=False)
        rows = _evaluate_runner(runner, test_examples, run_index=0)
        metrics = compute_system_metrics(rows)
        sweep_rows.append(
            {
                "threshold": round(float(thr), 2),
                "accuracy": metrics["accuracy"],
                "cost_per_1000_queries": metrics["cost_per_1000_queries"],
                "p50_latency_ms": metrics["p50_latency_ms"],
                "escalation_rate": metrics["escalation_rate"],
                "failure_count": metrics["failure_count"],
            }
        )
    return sweep_rows


def run_traffic_mix_sweep(
    records: Sequence[PerQueryRecord],
    *,
    medium_fraction: float = 0.15,
    hard_fractions: Sequence[float] = (0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85),
) -> tuple[list[dict[str, Any]], float | None]:
    """Compute cost/accuracy across traffic mixes from measured per-bucket stats and find break-even."""
    def _bucket_means(system_name: str) -> dict[str, tuple[float, float]]:
        out: dict[str, tuple[float, float]] = {}
        sys_rows = [r for r in records if r.system == system_name and not r.is_risky]
        for bucket in ("easy", "medium", "hard"):
            b_rows = [r for r in sys_rows if r.difficulty_bucket == bucket]
            if b_rows:
                avg_cost_1k = float(np.mean([r.cost_usd for r in b_rows])) * 1000.0
                avg_acc = float(np.mean([1.0 if r.correct else 0.0 for r in b_rows]))
                out[bucket] = (avg_cost_1k, avg_acc)
            else:
                out[bucket] = (0.0, 0.0)
        return out

    nr_stats = _bucket_means("neuroroute")
    fs_stats = _bucket_means("always_full_stack")

    sweep: list[dict[str, Any]] = []
    for hard_f in hard_fractions:
        med_f = min(medium_fraction, max(0.0, 1.0 - hard_f))
        easy_f = max(0.0, 1.0 - hard_f - med_f)
        nr_cost = (
            easy_f * nr_stats["easy"][0]
            + med_f * nr_stats["medium"][0]
            + hard_f * nr_stats["hard"][0]
        )
        fs_cost = (
            easy_f * fs_stats["easy"][0]
            + med_f * fs_stats["medium"][0]
            + hard_f * fs_stats["hard"][0]
        )
        nr_acc = (
            easy_f * nr_stats["easy"][1]
            + med_f * nr_stats["medium"][1]
            + hard_f * nr_stats["hard"][1]
        )
        fs_acc = (
            easy_f * fs_stats["easy"][1]
            + med_f * fs_stats["medium"][1]
            + hard_f * fs_stats["hard"][1]
        )
        sweep.append(
            {
                "easy_share": round(easy_f, 2),
                "medium_share": round(med_f, 2),
                "hard_share": round(hard_f, 2),
                "neuroroute_cost_per_1000": round(nr_cost, 4),
                "full_stack_cost_per_1000": round(fs_cost, 4),
                "savings_per_1000": round(fs_cost - nr_cost, 4),
                "neuroroute_accuracy": round(nr_acc, 4),
                "full_stack_accuracy": round(fs_acc, 4),
            }
        )

    # Linear break-even solve: (nr_hard - nr_easy) * h + ... == (fs_hard - fs_easy) * h + ...
    break_even_hard: float | None = None
    for idx in range(len(sweep) - 1):
        d0 = sweep[idx]["full_stack_cost_per_1000"] - sweep[idx]["neuroroute_cost_per_1000"]
        d1 = sweep[idx + 1]["full_stack_cost_per_1000"] - sweep[idx + 1]["neuroroute_cost_per_1000"]
        if (d0 >= 0 >= d1) or (d0 <= 0 <= d1):
            if d0 == d1:
                break_even_hard = sweep[idx]["hard_share"]
            else:
                frac = d0 / (d0 - d1)
                h0, h1 = sweep[idx]["hard_share"], sweep[idx + 1]["hard_share"]
                break_even_hard = round(h0 + frac * (h1 - h0), 4)
            break

    return sweep, break_even_hard


def _aggregate_runs(per_run_metrics: list[dict[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    """Aggregate metrics across 1 or 3 repeated benchmark runs with mean/std."""
    systems = list(per_run_metrics[0].keys()) if per_run_metrics else []
    aggregated: list[dict[str, Any]] = []
    for sys_name in systems:
        runs = [r[sys_name] for r in per_run_metrics if sys_name in r]
        base = dict(runs[0])
        if len(runs) > 1:
            for field_name in ("accuracy", "cost_per_1000_queries", "p50_latency_ms", "p95_latency_ms", "escalation_rate"):
                vals = [float(r[field_name]) for r in runs if r.get(field_name) is not None]
                if vals:
                    base[field_name] = round(float(np.mean(vals)), 4)
                    base[f"{field_name}_std"] = round(float(np.std(vals)), 4)
            base["runs"] = len(runs)
        else:
            base["runs"] = 1
        aggregated.append(base)
    return aggregated


def run_evaluation(
    config: NeuroRouteConfig,
    splits: DatasetSplits,
    *,
    output_dir: str | Path = "eval/results",
    clients: ClientRegistry | None = None,
    embedder: Embedder | None = None,
    runs: int = 1,
    include_ablations: bool = True,
    include_pareto: bool = True,
    system_names: Sequence[str] | None = None,
    neuroroute_use_cache: bool = False,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    generate_reports: bool = True,
) -> dict[str, Any]:
    """Run full benchmark, Pareto sweep, traffic-mix analysis, and ablations; save to output_dir."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    active_cache = CallCache(out_path / "eval_cache.db")
    active_clients = clients or ClientRegistry(config, call_cache=active_cache)
    active_embedder: Embedder = embedder or SentenceTransformerEmbedder(
        model_name=config.embeddings.model_name,
        local_files_only=config.embeddings.local_files_only,
    )
    warmup_fn = getattr(active_embedder, "warmup", None)
    warmup_ms = round(float(warmup_fn()), 2) if callable(warmup_fn) else 0.0

    store = VectorStore(active_embedder)
    corpus_docs = build_squad_context_corpus(
        list(splits.router_train) + list(splits.calibration) + list(splits.test)
    )
    if corpus_docs:
        store.add_documents(
            corpus_docs,
            chunk_size_words=config.embeddings.chunk_size_words,
            overlap_words=config.embeddings.chunk_overlap_words,
        )

    trained_router, fitted_conf, fit_info = fit_router_and_calibrator(
        config,
        active_clients,
        splits,
        vector_store=store,
        embedder=active_embedder,
    )

    all_records: list[PerQueryRecord] = []
    per_run_summaries: list[dict[str, dict[str, Any]]] = []

    for run_idx in range(max(1, runs)):
        systems = build_default_systems(
            config,
            active_clients,
            vector_store=store,
            embedder=active_embedder,
            trained_router=trained_router,
            fitted_confidence=fitted_conf,
            neuroroute_use_cache=neuroroute_use_cache,
        )
        if system_names is not None:
            allowed = set(system_names)
            systems = [s for s in systems if s.name in allowed]
        run_map: dict[str, dict[str, Any]] = {}
        for runner in systems:
            sys_rows = _evaluate_runner(runner, splits.test, run_index=run_idx)
            all_records.extend(sys_rows)
            run_map[runner.name] = compute_system_metrics(sys_rows)
        per_run_summaries.append(run_map)

    main_table = _aggregate_runs(per_run_summaries)
    _write_csv(out_path / "per_query_results.csv", [asdict(r) for r in all_records])

    pareto_rows = (
        run_threshold_sweep(
            config,
            active_clients,
            splits.test,
            vector_store=store,
            embedder=active_embedder,
            trained_router=trained_router,
            fitted_confidence=fitted_conf,
            thresholds=thresholds,
        )
        if include_pareto
        else []
    )
    _write_csv(out_path / "pareto_sweep.csv", pareto_rows)

    mix_rows, break_even_hard = run_traffic_mix_sweep(all_records)
    _write_csv(out_path / "traffic_mix_sweep.csv", mix_rows)

    ablation_records: list[PerQueryRecord] = []
    ablation_table: list[dict[str, Any]] = []
    if include_ablations:
        nr_metrics = next((m for m in main_table if m["system"] == "neuroroute"), None)
        if nr_metrics is not None:
            ablation_table.append(dict(nr_metrics, system="neuroroute_full"))
        for abl_name in DEFAULT_ABLATIONS:
            abl_runner = build_ablation_runner(
                abl_name,
                config,
                active_clients,
                vector_store=store,
                embedder=active_embedder,
                trained_router=trained_router,
                fitted_confidence=fitted_conf,
            )
            abl_rows = _evaluate_runner(abl_runner, splits.test, run_index=0)
            ablation_records.extend(abl_rows)
            ablation_table.append(compute_system_metrics(abl_rows))
        _write_csv(out_path / "ablation_per_query.csv", [asdict(r) for r in ablation_records])

    summary = {
        "mode": "mock" if active_clients.is_mock else "live",
        "single_provider_mode": active_clients.single_provider_mode,
        "placeholder_prices": config.has_placeholder_prices(),
        "warmup_ms": warmup_ms,
        "seed": splits.seed,
        "runs": max(1, runs),
        "split_sizes": {
            "router_train": len(splits.router_train),
            "calibration": len(splits.calibration),
            "test": len(splits.test),
        },
        "mix_ratios": splits.mix_ratios,
        "training": fit_info,
        "results": main_table,
        "pareto_sweep": pareto_rows,
        "traffic_mix_sweep": mix_rows,
        "break_even_hard_share": break_even_hard,
    }
    (out_path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_path / "ablations.json").write_text(
        json.dumps({"ablations": ablation_table}, indent=2),
        encoding="utf-8",
    )

    if generate_reports:
        from eval.report import generate_all_reports

        generate_all_reports(out_path)

    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the benchmark harness."""
    parser = argparse.ArgumentParser(description="Run NeuroRoute evaluation harness.")
    parser.add_argument("--n-train", type=int, default=60)
    parser.add_argument("--n-cal", type=int, default=60)
    parser.add_argument("--n-test", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--use-mock", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("eval/results"))
    parser.add_argument("--skip-ablations", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint loading ARC-Easy, SQuAD, GSM8K, and risky queries."""
    args = parse_args(argv)
    cfg = load_config()
    if args.use_mock:
        cfg = replace(cfg, use_mock=True)

    easy = load_arc_easy(limit=args.n_train + args.n_cal + args.n_test)
    medium = load_squad_subset(limit=args.n_train + args.n_cal + args.n_test)
    hard = load_gsm8k(limit=args.n_train + args.n_cal + args.n_test)
    risky = load_risky_queries()

    splits = create_reproducible_splits(
        easy_examples=easy,
        medium_examples=medium,
        hard_examples=hard,
        risky_examples=risky,
        n_train=args.n_train,
        n_cal=args.n_cal,
        n_test=args.n_test,
        seed=args.seed,
    )
    summary = run_evaluation(
        cfg,
        splits,
        output_dir=args.output_dir,
        runs=args.runs,
        include_ablations=not args.skip_ablations,
    )
    print(f"Evaluation complete ({summary['mode']} mode). Results written to {args.output_dir}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
