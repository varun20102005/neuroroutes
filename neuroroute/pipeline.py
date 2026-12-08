"""End-to-end NeuroRoute adaptive inference pipeline with escalation and tracing."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from typing import Any

from neuroroute.cache import SemanticCache
from neuroroute.clients.registry import ClientRegistry
from neuroroute.confidence import ConfidenceEstimator
from neuroroute.config import NeuroRouteConfig
from neuroroute.executor import ExecutionResult, GraphExecutor
from neuroroute.graph import GraphPlanner
from neuroroute.retrieval import Embedder, SentenceTransformerEmbedder, VectorStore
from neuroroute.router import QueryRouter, RouteDecision
from neuroroute.signals import QuerySignals, RiskGate, SignalExtractor
from neuroroute.tracker import Tracker, build_trace


@dataclass(frozen=True)
class PipelineResult:
    """Final answer, reliability verdict, cost/latency metrics, and TRD Section 5 trace."""

    query_id: str
    query_text: str
    answer: str
    query_type: str
    chosen_graph: str
    final_graph: str
    confidence: float
    low_confidence: bool
    escalations: int
    total_cost_usd: float
    total_latency_ms: float
    router_ms: float
    retry_wait_ms: float
    budget_exceeded: bool
    budget_warning: str | None
    cache_hit: bool
    trace: dict[str, Any]
    signals: QuerySignals
    warmup_ms: float = 0.0


class NeuroRoutePipeline:
    """Orchestrates signals, semantic cache, routing, planning, execution, and escalation."""

    def __init__(
        self,
        config: NeuroRouteConfig,
        *,
        client_registry: ClientRegistry | None = None,
        vector_store: VectorStore | None = None,
        embedder: Embedder | None = None,
        risk_gate: RiskGate | None = None,
        signal_extractor: SignalExtractor | None = None,
        router: QueryRouter | None = None,
        planner: GraphPlanner | None = None,
        confidence_estimator: ConfidenceEstimator | None = None,
        executor: GraphExecutor | None = None,
        tracker: Tracker | None = None,
        semantic_cache: SemanticCache | None = None,
    ) -> None:
        self._config = config
        self._embedder: Embedder = embedder or SentenceTransformerEmbedder(
            model_name=config.embeddings.model_name,
            local_files_only=config.embeddings.local_files_only,
        )
        self._clients = client_registry or ClientRegistry.from_config(config)
        self._tracker = tracker
        self._risk_gate = risk_gate or RiskGate()
        self._extractor = signal_extractor or SignalExtractor(
            embedder=self._embedder,
            vector_store=vector_store,
            risk_gate=self._risk_gate,
            retrieval_signal_threshold=config.embeddings.retrieval_signal_threshold,
        )
        self._router = router or QueryRouter(
            config,
            client_registry=self._clients,
            signal_extractor=self._extractor,
            tracker=self._tracker,
        )
        self._planner = planner or GraphPlanner(config)
        self._confidence = confidence_estimator or ConfidenceEstimator(config)
        self._executor = executor or GraphExecutor(
            config,
            self._clients,
            vector_store=vector_store,
            risk_gate=self._risk_gate,
            embedder=self._embedder,
            tracker=self._tracker,
            confidence_estimator=self._confidence,
        )
        self._semantic_cache = semantic_cache

    @classmethod
    def from_config(
        cls,
        config: NeuroRouteConfig,
        *,
        vector_store: VectorStore | None = None,
        embedder: Embedder | None = None,
    ) -> NeuroRoutePipeline:
        """Instantiate a full pipeline wired with SQLite tracker, caches, and saved artifacts."""
        tracker = Tracker(config.storage.db_path, config=config)
        clients = ClientRegistry.from_config(config)
        sem_cache = (
            SemanticCache(
                config.storage.db_path,
                similarity_threshold=config.cache.semantic_similarity_threshold,
                ttl_seconds=config.cache.semantic_ttl_seconds,
            )
            if config.cache.semantic_enabled
            else None
        )
        router = QueryRouter(config, client_registry=clients, tracker=tracker)
        router.load()
        confidence = ConfidenceEstimator(config)
        confidence.load()
        planner = GraphPlanner(config)
        planner.update_from_tracker(tracker)

        return cls(
            config,
            client_registry=clients,
            vector_store=vector_store,
            embedder=embedder,
            router=router,
            planner=planner,
            confidence_estimator=confidence,
            tracker=tracker,
            semantic_cache=sem_cache,
        )

    def warmup(self) -> float:
        """Warm up local embedding model before timed query or benchmark execution."""
        return self._extractor.warmup()

    def _build_cache_hit_result(
        self,
        *,
        query_id: str,
        query: str,
        signals: QuerySignals,
        hit_answer: str,
        hit_query_type: str,
        hit_confidence: float,
        hit_similarity: float,
        hit_trace: dict[str, Any],
        elapsed_ms: float,
    ) -> PipelineResult:
        chosen = str(hit_trace.get("chosen_graph", "semantic_cache"))
        trace = build_trace(
            query_id=query_id,
            query_type=hit_query_type,
            chosen_graph=chosen,
            final_graph="semantic_cache",
            rejected_graphs=[],
            signals={
                "difficulty": signals.difficulty,
                "needs_retrieval": signals.needs_retrieval,
                "risk": signals.risk.score,
            },
            router={"tier": hit_query_type, "prob": 1.0, "llm_fallback_used": False, "router_ms": 0.0},
            steps=[
                {
                    "name": "semantic_cache",
                    "similarity": hit_similarity,
                    "ms": elapsed_ms,
                    "cost": 0.0,
                }
            ],
            confidence=hit_confidence,
            escalations=0,
            total_cost=0.0,
            total_ms=elapsed_ms,
            low_confidence=False,
        )
        trace["cache_hit"] = True
        if self._tracker is not None:
            self._tracker.record_trace(trace, query_text=query)
        return PipelineResult(
            query_id=query_id,
            query_text=query,
            answer=hit_answer,
            query_type=hit_query_type,
            chosen_graph=chosen,
            final_graph="semantic_cache",
            confidence=hit_confidence,
            low_confidence=False,
            escalations=0,
            total_cost_usd=0.0,
            total_latency_ms=elapsed_ms,
            router_ms=0.0,
            retry_wait_ms=0.0,
            budget_exceeded=False,
            budget_warning=None,
            cache_hit=True,
            trace=trace,
            signals=signals,
        )

    def _serialize_signals(self, signals: QuerySignals) -> dict[str, Any]:
        return {
            "difficulty": signals.difficulty,
            "needs_retrieval": signals.needs_retrieval,
            "risk": signals.risk.score,
            "risk_categories": list(signals.risk.categories),
            "token_count": signals.token_count,
            "has_numbers": signals.has_numbers,
            "has_math_operators": signals.has_math_operators,
            "top_retrieval_similarity": signals.top_retrieval_similarity,
            "warmup_ms": signals.warmup_ms,
            "embedding_ms": signals.embedding_ms,
            "retrieval_ms": signals.retrieval_ms,
            "signal_extraction_ms": signals.signal_extraction_ms,
        }

    def _serialize_router(self, decision: RouteDecision) -> dict[str, Any]:
        return {
            "tier": decision.query_type,
            "prob": decision.probability,
            "llm_fallback_used": decision.llm_fallback_used,
            "risk_override": decision.risk_override,
            "router_ms": decision.router_ms,
            "stage2_cost_usd": decision.stage2_cost_usd,
            "stage2_latency_ms": decision.stage2_latency_ms,
            "reason": decision.reason,
        }

    def run(
        self,
        query: str,
        *,
        max_cost_usd: float | None = None,
        max_latency_ms: float | None = None,
        use_cache: bool = True,
        query_id: str | None = None,
    ) -> PipelineResult:
        """Execute the complete adaptive inference loop with up to max_escalations upgrades."""
        resolved_qid = query_id or f"q_{uuid.uuid4().hex[:8]}"
        started = time.perf_counter()

        signals = self._extractor.extract(query)

        if (
            use_cache
            and self._config.cache.semantic_enabled
            and self._semantic_cache is not None
        ):
            hit = self._semantic_cache.lookup(signals.embedding, is_risky=signals.risk.is_risky)
            if hit is not None:
                elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
                return self._build_cache_hit_result(
                    query_id=resolved_qid,
                    query=query,
                    signals=signals,
                    hit_answer=hit.answer,
                    hit_query_type=hit.query_type,
                    hit_confidence=hit.confidence,
                    hit_similarity=hit.similarity,
                    hit_trace=hit.trace,
                    elapsed_ms=elapsed_ms,
                )

        route_decision = self._router.route(
            query,
            signals,
            query_id=resolved_qid,
            use_cache=use_cache,
        )
        max_escalations = min(2, max(0, self._config.router.max_escalations))

        executed_templates: set[str] = set()
        min_tier = 0
        prior_answer: str | None = None
        merged_steps: list[dict[str, Any]] = []
        if signals.warmup_ms > 0.0:
            merged_steps.append(
                {
                    "node_id": "warmup",
                    "name": "model_warmup",
                    "ms": signals.warmup_ms,
                    "cost": 0.0,
                    "attempt": 0,
                }
            )
        merged_steps.append(
            {
                "node_id": "signals",
                "name": "signal_extraction",
                "ms": signals.signal_extraction_ms,
                "embedding_ms": signals.embedding_ms,
                "retrieval_ms": signals.retrieval_ms,
                "cost": 0.0,
                "attempt": 0,
            }
        )
        merged_steps.append(
            {
                "node_id": "router",
                "name": "router",
                "ms": route_decision.router_ms,
                "cost": route_decision.stage2_cost_usd,
                "llm_fallback_used": route_decision.llm_fallback_used,
                "attempt": 0,
            }
        )
        all_rejected: list[dict[str, Any]] = []
        accumulated_cost = float(route_decision.stage2_cost_usd)
        accumulated_retry_wait = 0.0

        budget_mode = max_cost_usd is not None or max_latency_ms is not None
        chosen_graph = ""
        final_graph = ""
        chosen_plan_meta: dict[str, Any] = {}
        last_exec: ExecutionResult | None = None
        budget_exceeded = False
        budget_warning: str | None = None
        attempts_run = 0

        for attempt in range(max_escalations + 1):
            tier_cap = None if budget_mode else attempt
            if not self._planner.has_candidate(
                route_decision.query_type,
                signals.risk,
                excluded_templates=executed_templates,
                min_tier=min_tier,
                max_tier=tier_cap,
            ):
                # In adaptive mode, if no exact tier==attempt template exists, allow next higher tier.
                if tier_cap is not None and self._planner.has_candidate(
                    route_decision.query_type,
                    signals.risk,
                    excluded_templates=executed_templates,
                    min_tier=min_tier,
                ):
                    tier_cap = None
                else:
                    break

            elapsed_so_far = (time.perf_counter() - started) * 1000.0
            rem_cost = (
                None
                if max_cost_usd is None
                else max(0.0, max_cost_usd - accumulated_cost)
            )
            rem_lat = (
                None
                if max_latency_ms is None
                else max(0.0, max_latency_ms - elapsed_so_far)
            )
            plan = self._planner.plan(
                route_decision.query_type,
                signals.risk,
                max_cost_usd=rem_cost,
                max_latency_ms=rem_lat,
                excluded_templates=executed_templates,
                min_tier=min_tier,
                max_tier=tier_cap,
            )

            # On escalation, respect explicit strict user budget instead of forcing over-budget tier.
            if attempt > 0 and plan.budget_exceeded and budget_mode:
                budget_exceeded = True
                budget_warning = (
                    f"Escalation stopped after attempt {attempt}: {plan.budget_warning}"
                )
                all_rejected.extend(plan.rejected_candidates)
                break

            if plan.budget_exceeded:
                budget_exceeded = True
                budget_warning = plan.budget_warning

            if attempt == 0:
                chosen_graph = plan.chosen.name
                chosen_plan_meta = {
                    "chosen_graph": plan.chosen.name,
                    "estimated_cost_usd": plan.estimated_cost_usd,
                    "estimated_latency_ms": plan.estimated_latency_ms,
                    "expected_accuracy": plan.expected_accuracy,
                    "estimate_source": plan.estimate_source,
                }
            final_graph = plan.chosen.name
            all_rejected.extend(plan.rejected_candidates)

            exec_res = self._executor.execute(
                query,
                plan.chosen,
                query_id=resolved_qid,
                signals=signals,
                router_decision=route_decision,
                rejected_candidates=plan.rejected_candidates,
                prior_answer=prior_answer,
                escalations=attempt,
                use_cache=use_cache,
            )
            attempts_run += 1
            last_exec = exec_res
            accumulated_cost += exec_res.total_cost_usd
            accumulated_retry_wait += exec_res.retry_wait_ms
            for step in exec_res.steps:
                annotated = dict(step)
                annotated["attempt"] = attempt
                annotated["graph"] = plan.chosen.name
                merged_steps.append(annotated)

            executed_templates.add(plan.chosen.name)
            if any(
                s.get("node_id") == "escalate_large" and s.get("status") != "skipped"
                for s in exec_res.steps
            ):
                # In-graph conditional llm_large already ran; skip redundant reasoning_verified tier.
                executed_templates.add("reasoning_verified")
            min_tier = plan.chosen.tier + 1
            prior_answer = exec_res.answer

            if not exec_res.low_confidence:
                break

            if attempt < max_escalations and self._planner.has_candidate(
                route_decision.query_type,
                signals.risk,
                excluded_templates=executed_templates,
                min_tier=min_tier,
            ):
                merged_steps.append(
                    {
                        "name": "escalate",
                        "attempt": attempt,
                        "from_graph": plan.chosen.name,
                        "confidence": exec_res.confidence,
                        "threshold": self._confidence.threshold,
                        "reason": (
                            f"confidence {exec_res.confidence:.2f} < "
                            f"threshold {self._confidence.threshold:.2f}"
                        ),
                        "ms": 0.0,
                        "cost": 0.0,
                    }
                )

        assert last_exec is not None
        escalations = max(0, attempts_run - 1)
        total_latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        total_cost = round(accumulated_cost, 8)
        final_low_conf = bool(last_exec.low_confidence)
        for step in merged_steps:
            if "graph" not in step:
                step["graph"] = chosen_graph

        sum_step_ms = round(sum(float(s.get("ms", 0.0)) for s in merged_steps), 2)
        execution_ms = round(
            sum(
                float(s.get("ms", 0.0))
                for s in merged_steps
                if s.get("name") not in {"model_warmup", "signal_extraction", "router"}
            ),
            2,
        )

        trace = build_trace(
            query_id=resolved_qid,
            query_type=route_decision.query_type,
            chosen_graph=chosen_graph,
            final_graph=final_graph,
            rejected_graphs=all_rejected,
            signals=self._serialize_signals(signals),
            router=self._serialize_router(route_decision),
            steps=merged_steps,
            confidence=last_exec.confidence,
            escalations=escalations,
            total_cost=total_cost,
            total_ms=total_latency_ms,
            retry_wait_ms=round(accumulated_retry_wait, 2),
            low_confidence=final_low_conf,
        )
        trace["mode"] = "mock" if self._clients.is_mock else "live"
        if chosen_plan_meta:
            trace["plan"] = chosen_plan_meta
        trace["timings"] = {
            "warmup_ms": signals.warmup_ms,
            "signal_extraction_ms": signals.signal_extraction_ms,
            "embedding_ms": signals.embedding_ms,
            "retrieval_ms": signals.retrieval_ms,
            "router_ms": route_decision.router_ms,
            "execution_ms": execution_ms,
            "sum_step_ms": sum_step_ms,
            "total_ms": total_latency_ms,
        }
        trace["final"]["warmup_ms"] = signals.warmup_ms
        if budget_warning:
            trace["budget_warning"] = budget_warning

        if self._tracker is not None:
            self._tracker.record_trace(trace, query_text=query)

        if (
            use_cache
            and self._config.cache.semantic_enabled
            and self._semantic_cache is not None
            and not final_low_conf
            and not signals.risk.is_risky
        ):
            self._semantic_cache.put(
                query,
                signals.embedding,
                route_decision.query_type,
                last_exec.answer,
                last_exec.confidence,
                trace,
                is_risky=False,
            )

        return PipelineResult(
            query_id=resolved_qid,
            query_text=query,
            answer=last_exec.answer,
            query_type=route_decision.query_type,
            chosen_graph=chosen_graph,
            final_graph=final_graph,
            confidence=last_exec.confidence,
            low_confidence=final_low_conf,
            escalations=escalations,
            total_cost_usd=total_cost,
            total_latency_ms=total_latency_ms,
            router_ms=route_decision.router_ms,
            retry_wait_ms=round(accumulated_retry_wait, 2),
            budget_exceeded=budget_exceeded,
            budget_warning=budget_warning,
            cache_hit=False,
            trace=trace,
            signals=signals,
            warmup_ms=signals.warmup_ms,
        )
