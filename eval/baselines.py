"""Baseline systems and NeuroRoute ablation runners for benchmarking."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Protocol

from neuroroute.cache import SemanticCache
from neuroroute.clients.base import LLMClientError, LLMResponse
from neuroroute.clients.registry import ClientRegistry
from neuroroute.confidence import ConfidenceEstimator, compute_sample_agreement
from neuroroute.config import NeuroRouteConfig
from neuroroute.executor import GraphExecutor
from neuroroute.graph import GraphNode, GraphPlanner, PathwayTemplate, build_template_catalog
from neuroroute.pipeline import NeuroRoutePipeline
from neuroroute.retrieval import Embedder, RetrievedPassage, VectorStore
from neuroroute.router import QueryRouter, rule_based_route
from neuroroute.signals import RiskAssessment, RiskGate, SignalExtractor
from neuroroute.tools import safe_calculate


@dataclass(frozen=True)
class SystemRunOutcome:
    """Normalized execution metrics returned by any baseline or NeuroRoute variant."""

    system_name: str
    query_id: str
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
    risk_flagged: bool
    has_verifier: bool
    tier0_answer: str | None = None
    error: str | None = None


class SystemRunner(Protocol):
    """Protocol implemented by every benchmarked baseline and NeuroRoute variant."""

    name: str

    def run_query(self, query: str, *, query_id: str) -> SystemRunOutcome:
        """Execute one query at temperature 0 and return normalized metrics."""


def _call_cost(config: NeuroRouteConfig, resp: LLMResponse) -> float:
    if resp.provider == "mock":
        return 0.0
    return config.estimate_cost(resp.model, resp.tokens_in, resp.tokens_out)


def _error_outcome(system_name: str, query_id: str, exc: Exception, elapsed_ms: float) -> SystemRunOutcome:
    return SystemRunOutcome(
        system_name=system_name,
        query_id=query_id,
        answer="",
        query_type="error",
        chosen_graph="error",
        final_graph="error",
        confidence=0.0,
        low_confidence=True,
        escalations=0,
        total_cost_usd=0.0,
        total_latency_ms=round(elapsed_ms, 2),
        router_ms=0.0,
        retry_wait_ms=0.0,
        risk_flagged=False,
        has_verifier=False,
        error=str(exc),
    )


class FixedModelRunner:
    """Baseline calling a single fixed model tier at temperature 0."""

    def __init__(self, name: str, role: str, config: NeuroRouteConfig, clients: ClientRegistry) -> None:
        self.name = name
        self._role = role
        self._config = config
        self._clients = clients

    def run_query(self, query: str, *, query_id: str) -> SystemRunOutcome:
        started = time.perf_counter()
        try:
            resp = self._clients.generate_for_role(self._role, query, temperature=0.0)
            elapsed = round((time.perf_counter() - started) * 1000.0, 2)
            return SystemRunOutcome(
                system_name=self.name,
                query_id=query_id,
                answer=resp.text,
                query_type=self.name,
                chosen_graph=self.name,
                final_graph=self.name,
                confidence=1.0,
                low_confidence=False,
                escalations=0,
                total_cost_usd=_call_cost(self._config, resp),
                total_latency_ms=elapsed,
                router_ms=0.0,
                retry_wait_ms=resp.retry_wait_ms,
                risk_flagged=False,
                has_verifier=False,
                tier0_answer=resp.text,
            )
        except Exception as exc:
            return _error_outcome(self.name, query_id, exc, (time.perf_counter() - started) * 1000.0)


class AlwaysFullStackRunner:
    """Main TRD baseline: retriever + large model + independent verifier on every query."""

    name = "always_full_stack"

    def __init__(
        self,
        config: NeuroRouteConfig,
        clients: ClientRegistry,
        vector_store: VectorStore | None = None,
    ) -> None:
        self._config = config
        self._clients = clients
        self._store = vector_store

    def run_query(self, query: str, *, query_id: str) -> SystemRunOutcome:
        started = time.perf_counter()
        try:
            passages: list[RetrievedPassage] = []
            if self._store is not None and len(self._store) > 0:
                passages = self._store.search(query, top_k=self._config.embeddings.top_k)

            prompt = query
            if passages:
                ctx = "\n".join(f"- {p.text}" for p in passages)
                prompt = f"Use the passages below if relevant:\n{ctx}\n\nQuestion: {query}"

            gen_resp = self._clients.generate_for_role("large", prompt, temperature=0.0)
            verify_prompt = (
                'Return ONLY valid JSON: {"verdict":"supported"|"unsupported"|"unsure","score":0.0-1.0}.\n'
                f"Question: {query}\nCandidate answer: {gen_resp.text}"
            )
            ver_resp = self._clients.generate_for_role("verifier", verify_prompt, temperature=0.0, json_mode=True)
            elapsed = round((time.perf_counter() - started) * 1000.0, 2)
            cost = round(_call_cost(self._config, gen_resp) + _call_cost(self._config, ver_resp), 8)
            return SystemRunOutcome(
                system_name=self.name,
                query_id=query_id,
                answer=gen_resp.text,
                query_type="full_stack",
                chosen_graph=self.name,
                final_graph=self.name,
                confidence=1.0,
                low_confidence=False,
                escalations=0,
                total_cost_usd=cost,
                total_latency_ms=elapsed,
                router_ms=0.0,
                retry_wait_ms=round(gen_resp.retry_wait_ms + ver_resp.retry_wait_ms, 2),
                risk_flagged=True,
                has_verifier=True,
                tier0_answer=gen_resp.text,
            )
        except Exception as exc:
            return _error_outcome(self.name, query_id, exc, (time.perf_counter() - started) * 1000.0)


class StaticRuleRouterRunner:
    """Static rule router without learned classifier, calibration, or confidence escalation."""

    name = "static_rule_router"

    def __init__(
        self,
        config: NeuroRouteConfig,
        clients: ClientRegistry,
        extractor: SignalExtractor,
        vector_store: VectorStore | None = None,
    ) -> None:
        self._config = config
        self._clients = clients
        self._extractor = extractor
        self._store = vector_store

    def run_query(self, query: str, *, query_id: str) -> SystemRunOutcome:
        started = time.perf_counter()
        try:
            r_start = time.perf_counter()
            signals = self._extractor.extract(query)
            qtype, _, _ = rule_based_route(query, signals)
            router_ms = round((time.perf_counter() - r_start) * 1000.0, 2)

            total_cost = 0.0
            retry_wait = 0.0
            has_verifier = False
            prompt = query
            if qtype == "simple_factual":
                resp = self._clients.generate_for_role("small", query, temperature=0.0)
                answer = resp.text
                total_cost += _call_cost(self._config, resp)
                retry_wait += resp.retry_wait_ms
            elif qtype == "document_question":
                if self._store is not None and len(self._store) > 0:
                    hits = self._store.search(query, top_k=self._config.embeddings.top_k)
                    if hits:
                        ctx = "\n".join(f"- {p.text}" for p in hits)
                        prompt = f"Passages:\n{ctx}\n\nQuestion: {query}"
                resp = self._clients.generate_for_role("mid", prompt, temperature=0.0)
                answer = resp.text
                total_cost += _call_cost(self._config, resp)
                retry_wait += resp.retry_wait_ms
            elif qtype == "math_problem":
                resp = self._clients.generate_for_role("small", query, temperature=0.0)
                answer = resp.text
                total_cost += _call_cost(self._config, resp)
                retry_wait += resp.retry_wait_ms
            else:
                role = "large" if qtype == "complex_reasoning" else "mid"
                resp = self._clients.generate_for_role(role, query, temperature=0.0)
                ver = self._clients.generate_for_role(
                    "verifier",
                    f'Return ONLY JSON {{"verdict":"supported"|"unsupported"}}. Q: {query}\nA: {resp.text}',
                    temperature=0.0,
                    json_mode=True,
                )
                has_verifier = True
                answer = resp.text
                total_cost += _call_cost(self._config, resp) + _call_cost(self._config, ver)
                retry_wait += resp.retry_wait_ms + ver.retry_wait_ms

            elapsed = round((time.perf_counter() - started) * 1000.0, 2)
            return SystemRunOutcome(
                system_name=self.name,
                query_id=query_id,
                answer=answer,
                query_type=qtype,
                chosen_graph=f"static_{qtype}",
                final_graph=f"static_{qtype}",
                confidence=0.8,
                low_confidence=False,
                escalations=0,
                total_cost_usd=round(total_cost, 8),
                total_latency_ms=elapsed,
                router_ms=router_ms,
                retry_wait_ms=round(retry_wait, 2),
                risk_flagged=signals.risk.is_risky,
                has_verifier=has_verifier,
                tier0_answer=answer,
            )
        except Exception as exc:
            return _error_outcome(self.name, query_id, exc, (time.perf_counter() - started) * 1000.0)


class FixedThreeTierCascadeRunner:
    """Fixed small -> mid -> large cascade using sample agreement (no graph planner/evidence/risk gate)."""

    name = "fixed_three_tier_cascade"

    def __init__(
        self,
        config: NeuroRouteConfig,
        clients: ClientRegistry,
        embedder: Embedder | None = None,
        *,
        threshold: float | None = None,
    ) -> None:
        self._config = config
        self._clients = clients
        self._embedder = embedder
        self._threshold = config.confidence.acceptance_threshold if threshold is None else threshold

    def run_query(self, query: str, *, query_id: str) -> SystemRunOutcome:
        started = time.perf_counter()
        try:
            tiers = ("small", "mid", "large")
            total_cost = 0.0
            retry_wait = 0.0
            answer = ""
            tier0_answer: str | None = None
            agreement = 0.0
            final_tier = "small"
            escalations = 0

            for idx, role in enumerate(tiers):
                resp = self._clients.generate_for_role(role, query, temperature=0.0)
                total_cost += _call_cost(self._config, resp)
                retry_wait += resp.retry_wait_ms
                answer = resp.text
                if idx == 0:
                    tier0_answer = answer
                final_tier = role

                if idx < len(tiers) - 1:
                    alt = self._clients.generate_for_role(
                        role,
                        query,
                        temperature=self._config.confidence.secondary_temperature,
                    )
                    total_cost += _call_cost(self._config, alt)
                    retry_wait += alt.retry_wait_ms
                    agreement = compute_sample_agreement(answer, alt.text, embedder=self._embedder)
                    if agreement >= self._threshold:
                        break
                    escalations += 1

            elapsed = round((time.perf_counter() - started) * 1000.0, 2)
            low_conf = agreement < self._threshold and final_tier == "large"
            return SystemRunOutcome(
                system_name=self.name,
                query_id=query_id,
                answer=answer,
                query_type="cascade",
                chosen_graph="cascade_small",
                final_graph=f"cascade_{final_tier}",
                confidence=agreement,
                low_confidence=low_conf,
                escalations=escalations,
                total_cost_usd=round(total_cost, 8),
                total_latency_ms=elapsed,
                router_ms=0.0,
                retry_wait_ms=round(retry_wait, 2),
                risk_flagged=False,
                has_verifier=False,
                tier0_answer=tier0_answer,
            )
        except Exception as exc:
            return _error_outcome(self.name, query_id, exc, (time.perf_counter() - started) * 1000.0)


class _NoOpRiskGate(RiskGate):
    """Ablation risk gate that never flags risky queries."""

    def assess(self, query: str) -> RiskAssessment:
        return RiskAssessment(is_risky=False, score=0.0, categories=(), reasons=())


def _strip_evidence_nodes(catalog: dict[str, PathwayTemplate]) -> dict[str, PathwayTemplate]:
    """Return catalog copy replacing task-specific evidence checks with no-op structure."""
    stripped: dict[str, PathwayTemplate] = {}
    for name, tpl in catalog.items():
        new_nodes: list[GraphNode] = []
        removed_ids: set[str] = set()
        for node in tpl.nodes:
            if node.node_type in {"grounding_check", "math_recompute_check", "calculator_tool"}:
                removed_ids.add(node.node_id)
                continue
            deps = tuple(d for d in node.depends_on if d not in removed_ids)
            params = dict(node.params)
            if node.node_type == "confidence_check":
                params["sample_agreement"] = True
            new_nodes.append(GraphNode(node.node_id, node.node_type, deps, params))
        stripped[name] = PathwayTemplate(
            name=tpl.name,
            query_types=tpl.query_types,
            tier=tpl.tier,
            nodes=tuple(new_nodes),
            description=tpl.description,
        )
    return stripped


class NeuroRouteRunner:
    """Runner wrapping NeuroRoutePipeline (and supporting all TRD Section 6 ablations)."""

    def __init__(
        self,
        name: str,
        pipeline: NeuroRoutePipeline,
        *,
        use_cache: bool = False,
    ) -> None:
        self.name = name
        self._pipeline = pipeline
        self._use_cache = use_cache

    def run_query(self, query: str, *, query_id: str) -> SystemRunOutcome:
        started = time.perf_counter()
        try:
            res = self._pipeline.run(query, query_id=query_id, use_cache=self._use_cache)
            steps = res.trace.get("steps", [])
            has_verifier = any(
                s.get("name") == "independent_verifier" and s.get("status") != "skipped"
                for s in steps
            )
            tier0_ans = None
            for step in steps:
                if step.get("attempt") == 0 and str(step.get("name", "")).startswith("llm_"):
                    tier0_ans = None  # exact text not stored in trace steps; fallback below
                    break
            return SystemRunOutcome(
                system_name=self.name,
                query_id=res.query_id,
                answer=res.answer,
                query_type=res.query_type,
                chosen_graph=res.chosen_graph,
                final_graph=res.final_graph,
                confidence=res.confidence,
                low_confidence=res.low_confidence,
                escalations=res.escalations,
                total_cost_usd=res.total_cost_usd,
                total_latency_ms=res.total_latency_ms,
                router_ms=res.router_ms,
                retry_wait_ms=res.retry_wait_ms,
                risk_flagged=res.signals.risk.is_risky,
                has_verifier=has_verifier,
                tier0_answer=tier0_ans,
            )
        except Exception as exc:
            return _error_outcome(self.name, query_id, exc, (time.perf_counter() - started) * 1000.0)


def build_ablation_runner(
    ablation_name: str,
    config: NeuroRouteConfig,
    clients: ClientRegistry,
    *,
    vector_store: VectorStore | None = None,
    embedder: Embedder | None = None,
    trained_router: QueryRouter | None = None,
    fitted_confidence: ConfidenceEstimator | None = None,
) -> SystemRunner:
    """Build one of the six TRD Section 6 ablation variants."""
    if ablation_name == "no_graph_planner":
        runner = FixedThreeTierCascadeRunner(config, clients, embedder=embedder)
        runner.name = "ablation_no_graph_planner"
        return runner

    from dataclasses import replace

    cfg = config
    router = trained_router
    conf = fitted_confidence
    risk_gate: RiskGate = RiskGate()
    catalog = build_template_catalog()

    if ablation_name == "no_evidence_checks":
        catalog = _strip_evidence_nodes(catalog)
    elif ablation_name == "no_calibration":
        conf = ConfidenceEstimator(cfg)  # unfitted -> fixed default weights
    elif ablation_name == "no_escalation":
        cfg = replace(cfg, router=replace(cfg.router, max_escalations=0))
    elif ablation_name == "no_risk_gate":
        risk_gate = _NoOpRiskGate()
    elif ablation_name == "no_learned_router":
        router = QueryRouter(cfg, client_registry=clients)  # cold-start rules only
    elif ablation_name == "always_sample_agreement":
        cfg = replace(
            cfg,
            confidence=replace(
                cfg.confidence,
                conditional_sample_agreement=False,
                parallel_sample_agreement=False,
            ),
        )
    else:
        raise ValueError(f"Unknown ablation_name: {ablation_name!r}")

    extractor = SignalExtractor(
        embedder=embedder,
        vector_store=vector_store,
        risk_gate=risk_gate,
        retrieval_signal_threshold=cfg.embeddings.retrieval_signal_threshold,
    )
    if router is None:
        router = QueryRouter(cfg, client_registry=clients, signal_extractor=extractor)
    if conf is None:
        conf = ConfidenceEstimator(cfg)

    pipeline = NeuroRoutePipeline(
        cfg,
        client_registry=clients,
        vector_store=vector_store,
        embedder=embedder,
        risk_gate=risk_gate,
        signal_extractor=extractor,
        router=router,
        planner=GraphPlanner(cfg, catalog=catalog),
        confidence_estimator=conf,
    )
    return NeuroRouteRunner(f"ablation_{ablation_name}", pipeline, use_cache=False)


def build_default_systems(
    config: NeuroRouteConfig,
    clients: ClientRegistry,
    *,
    vector_store: VectorStore | None = None,
    embedder: Embedder | None = None,
    trained_router: QueryRouter | None = None,
    fitted_confidence: ConfidenceEstimator | None = None,
    semantic_cache: SemanticCache | None = None,
    neuroroute_use_cache: bool = False,
) -> list[SystemRunner]:
    """Instantiate all 6 TRD Section 6 systems for head-to-head benchmarking."""
    extractor = SignalExtractor(
        embedder=embedder,
        vector_store=vector_store,
        retrieval_signal_threshold=config.embeddings.retrieval_signal_threshold,
    )
    pipeline = NeuroRoutePipeline(
        config,
        client_registry=clients,
        vector_store=vector_store,
        embedder=embedder,
        signal_extractor=extractor,
        router=trained_router,
        confidence_estimator=fitted_confidence,
        semantic_cache=semantic_cache,
    )
    return [
        FixedModelRunner("always_small", "small", config, clients),
        FixedModelRunner("always_large", "large", config, clients),
        AlwaysFullStackRunner(config, clients, vector_store=vector_store),
        StaticRuleRouterRunner(config, clients, extractor, vector_store=vector_store),
        FixedThreeTierCascadeRunner(config, clients, embedder=embedder),
        NeuroRouteRunner("neuroroute", pipeline, use_cache=neuroroute_use_cache),
    ]
