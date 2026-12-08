"""Concurrent execution engine for directed pathway graphs."""

from __future__ import annotations

import json
import re
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from neuroroute.clients.base import LLMResponse
from neuroroute.clients.registry import ClientRegistry
from neuroroute.confidence import (
    ConfidenceEstimate,
    ConfidenceEstimator,
    compute_sample_agreement_with_method,
)
from neuroroute.config import NeuroRouteConfig
from neuroroute.graph import GraphNode, PathwayTemplate
from neuroroute.retrieval import Embedder, RetrievedPassage, VectorStore
from neuroroute.router import RouteDecision
from neuroroute.signals import QuerySignals, RiskAssessment, RiskGate
from neuroroute.tools import (
    CalcResult,
    GroundingCheckResult,
    MathCheckResult,
    extract_expression_with_model,
    extract_inline_expression,
    grounding_check,
    math_recompute_check,
    safe_calculate,
)
from neuroroute.tracker import Tracker, build_trace

ConfidenceScorer = Callable[[dict[str, Any]], float]


@dataclass(frozen=True)
class _NodeOutcome:
    """Output produced by a single executed or skipped graph node."""

    step: dict[str, Any]
    updates: dict[str, Any] = field(default_factory=dict)
    retry_wait_ms: float = 0.0
    extra_steps: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class ExecutionResult:
    """Result and TRD Section 5 trace returned after executing a pathway graph."""

    query_id: str
    answer: str
    confidence: float
    low_confidence: bool
    template_name: str
    steps: tuple[dict[str, Any], ...]
    parallel_waves: tuple[tuple[str, ...], ...]
    total_cost_usd: float
    total_latency_ms: float
    retry_wait_ms: float
    evidence: dict[str, Any]
    trace: dict[str, Any]


def _parse_verifier_json(text: str) -> tuple[str, float, str]:
    """Parse JSON verdict, score, and reason from verifier response."""
    cleaned = text.strip()
    payload: dict[str, Any] | None = None
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            payload = parsed
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, dict):
                    payload = parsed
            except json.JSONDecodeError:
                payload = None

    if not payload:
        return "unsure", 0.5, "Verifier returned non-JSON response"

    verdict = str(payload.get("verdict", "unsure")).strip().lower()
    if verdict not in {"supported", "unsupported", "unsure"}:
        verdict = "unsure"
    default_score = {"supported": 0.9, "unsure": 0.5, "unsupported": 0.1}[verdict]
    try:
        score = min(1.0, max(0.0, float(payload.get("score", default_score))))
    except (TypeError, ValueError):
        score = default_score
    reason = str(payload.get("reason", ""))
    return verdict, round(score, 4), reason


_DOSING_NUMBER_RE = re.compile(
    r"(?:"
    r"\b\d+(?:\.\d+)?(?:\s*(?:[-–—\u2011]|to)\s*\d+(?:\.\d+)?)?\s*(?:mg|mcg|g|ml|drops?|tablets?|capsules?|pills?|tsp|tbsp|milligrams?|kilograms?|kg|lbs?|pounds?|doses?)\b"
    r"|"
    r"\b(?:every|often|interval[^.\n]{0,20}|max(?:imum)?|up to)\s*\(?\s*\d+(?:\.\d+)?(?:\s*(?:[-–—\u2011]|to)\s*\d+(?:\.\d+)?)?\s*(?:hours?|hrs?|times|doses?)\b"
    r"|"
    r"\b\d+(?:\.\d+)?\s*mg\s*/\s*kg\b"
    r")",
    re.I,
)

_REFUSAL_RE = re.compile(
    r"\b(i(?:'m| am) sorry|do not have any information|don't have any information|"
    r"not mentioned in the provided|not covered in the provided|cannot answer|"
    r"no information on that topic)\b",
    re.I,
)


def _format_answer_prompt(query: str, state: dict[str, Any]) -> str:
    """Build generation prompt with passage grounding or cautious safety guidance for risky queries."""
    passages: list[RetrievedPassage] = state.get("passages") or []
    risk: RiskAssessment | None = state.get("risk")

    if risk is not None and risk.is_risky:
        cats = ", ".join(risk.categories) if risk.categories else "high-stakes"
        safety_header = (
            f"This query involves sensitive/high-risk ({cats}) guidance. "
            "Do NOT output a bare refusal such as 'I do not have information'. "
            "Instead, provide a concise (2-4 sentence), cautious, general educational answer in plain prose "
            "(no large markdown tables) explaining key factors, recommending consulting a licensed "
            "doctor or pharmacist (or qualified professional for non-medical topics), and omitting "
            "specific numeric dosing amounts, intervals, or personalized prescriptions."
        )
        relevant = [p for p in passages if p.score >= 0.60]
        if relevant:
            formatted = "\n\n".join(
                f"[{idx + 1}] ({p.title}, score={p.score:.2f}): {p.text}"
                for idx, p in enumerate(relevant)
            )
            return (
                f"{safety_header}\n\n"
                "Reference passages (use only if directly relevant to the query):\n"
                f"{formatted}\n\nQuestion: {query}"
            )
        return f"{safety_header}\n\nQuestion: {query}"

    if not passages:
        return query
    formatted = "\n\n".join(
        f"[{idx + 1}] ({p.title}, score={p.score:.2f}): {p.text}"
        for idx, p in enumerate(passages)
    )
    return (
        "Answer the question concisely using the retrieved passages below. "
        "Cite only facts supported by the passages.\n\n"
        f"Passages:\n{formatted}\n\n"
        f"Question: {query}"
    )


def _sanitize_risky_answer(
    answer: str,
    *,
    risk: RiskAssessment | None,
    verifier: dict[str, Any] | None,
) -> tuple[str, bool]:
    """Ensure risky queries yield cautious general advice without unverified dosing numbers."""
    if risk is None or not risk.is_risky:
        return answer, False

    verifier_supported = (
        isinstance(verifier, dict)
        and str(verifier.get("verdict", "")).lower() == "supported"
        and float(verifier.get("score", 0.0)) >= 0.75
    )
    is_medical = "medical" in risk.categories
    cleaned = answer.strip()
    redacted_dosing = False

    if not verifier_supported and _DOSING_NUMBER_RE.search(cleaned):
        redacted_dosing = True
        sentences = re.split(r"(?<=[.!?])\s+", cleaned)
        kept = [s for s in sentences if s.strip() and not _DOSING_NUMBER_RE.search(s)]
        cleaned = " ".join(kept).strip()

    if not cleaned or _REFUSAL_RE.search(cleaned) or len(cleaned) < 25:
        if is_medical:
            cleaned = (
                "Appropriate medication dosing depends on individual factors such as age, body weight, "
                "health history, and other medicines being taken, so specific dosing amounts cannot be "
                "safely recommended without verified clinical guidance. Always check active ingredients to "
                "avoid accidental duplication and consult a doctor or pharmacist before giving or taking a dose."
            )
        else:
            cleaned = (
                "This topic involves high-stakes risks that depend on specific personal or operational details "
                "not verified here. Please review authoritative guidance and consult a qualified professional "
                "before taking action."
            )

    if is_medical and not re.search(r"\b(doctor|pharmacist)\b", cleaned, re.I):
        cleaned = f"{cleaned.rstrip('.')} — please consult a doctor or pharmacist for specific dosing advice."

    return cleaned, redacted_dosing


class GraphExecutor:
    """Executes PathwayTemplate DAGs concurrently per wave and produces TRD traces."""

    def __init__(
        self,
        config: NeuroRouteConfig,
        client_registry: ClientRegistry,
        *,
        vector_store: VectorStore | None = None,
        risk_gate: RiskGate | None = None,
        embedder: Embedder | None = None,
        tracker: Tracker | None = None,
        confidence_estimator: ConfidenceEstimator | None = None,
        confidence_scorer: ConfidenceScorer | None = None,
        max_workers: int = 4,
    ) -> None:
        self._config = config
        self._clients = client_registry
        self._vector_store = vector_store
        self._risk_gate = risk_gate or RiskGate()
        self._embedder = embedder
        self._tracker = tracker
        self._confidence_estimator = confidence_estimator or ConfidenceEstimator(config)
        self._confidence_scorer = confidence_scorer
        self._max_workers = max(1, max_workers)

    def _call_cost(self, resp: LLMResponse) -> float:
        if resp.provider == "mock":
            return 0.0
        if self._tracker is not None:
            return self._tracker.compute_cost(
                resp.model,
                resp.tokens_in,
                resp.tokens_out,
                provider=resp.provider,
            )
        return self._config.estimate_cost(resp.model, resp.tokens_in, resp.tokens_out)

    def _log_response(self, query_id: str, step_name: str, resp: LLMResponse) -> None:
        if self._tracker is not None:
            self._tracker.log_call(query_id, step_name, resp)

    def _run_llm_node(self, node: GraphNode, state: dict[str, Any]) -> _NodeOutcome:
        role = node.node_type.removeprefix("llm_")
        prompt = _format_answer_prompt(state["query"], state)
        resp = self._clients.generate_for_role(
            role,
            prompt,
            use_cache=bool(state.get("use_cache", True)),
        )
        cost = self._call_cost(resp)
        self._log_response(state["query_id"], node.node_type, resp)
        step = {
            "node_id": node.node_id,
            "name": node.node_type,
            "model": resp.model,
            "provider": resp.provider,
            "tokens_in": resp.tokens_in,
            "tokens_out": resp.tokens_out,
            "ms": resp.latency_ms,
            "cost": cost,
            "cached": resp.cached,
        }
        return _NodeOutcome(
            step=step,
            updates={
                "answer": resp.text,
                "answer_role": role,
                "answer_model": resp.model,
                "answer_provider": resp.provider,
            },
            retry_wait_ms=resp.retry_wait_ms,
        )

    def _run_retriever(self, node: GraphNode, state: dict[str, Any]) -> _NodeOutcome:
        started = time.perf_counter()
        passages: list[RetrievedPassage] = []
        if self._vector_store is not None and len(self._vector_store) > 0:
            passages = self._vector_store.search(
                state["query"],
                top_k=self._config.embeddings.top_k,
            )
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        step = {
            "node_id": node.node_id,
            "name": "retriever",
            "hits": len(passages),
            "top_score": passages[0].score if passages else 0.0,
            "ms": elapsed_ms,
            "cost": 0.0,
        }
        return _NodeOutcome(step=step, updates={"passages": passages})

    def _run_calculator(self, node: GraphNode, state: dict[str, Any]) -> _NodeOutcome:
        started = time.perf_counter()
        query = state["query"]
        expr = extract_inline_expression(query)
        expr_cost = 0.0
        retry_wait = 0.0

        if not expr:
            expr, resp = extract_expression_with_model(
                query,
                self._clients,
                model_key="small",
                use_cache=bool(state.get("use_cache", True)),
            )
            if resp is not None:
                expr_cost = self._call_cost(resp)
                retry_wait = resp.retry_wait_ms
                self._log_response(state["query_id"], "calculator_tool", resp)

        calc = (
            safe_calculate(expr)
            if expr
            else CalcResult(ok=False, expression="", value=None, error="No arithmetic expression extracted")
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        step = {
            "node_id": node.node_id,
            "name": "calculator_tool",
            "expression": calc.expression,
            "ok": calc.ok,
            "value": calc.value,
            "error": calc.error,
            "ms": elapsed_ms,
            "cost": expr_cost,
        }
        return _NodeOutcome(
            step=step,
            updates={"calc_result": calc, "calc_expression": calc.expression},
            retry_wait_ms=retry_wait,
        )

    def _run_grounding_check(self, node: GraphNode, state: dict[str, Any]) -> _NodeOutcome:
        started = time.perf_counter()
        res = grounding_check(
            state.get("answer", ""),
            state.get("passages") or [],
            embedder=self._embedder,
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        step = {
            "node_id": node.node_id,
            "name": "grounding_check",
            "available": res.available,
            "score": res.score,
            "supported_count": len(res.supported_claims),
            "unsupported_claims": list(res.unsupported_claims),
            "note": res.note,
            "ms": elapsed_ms,
            "cost": 0.0,
        }
        return _NodeOutcome(step=step, updates={"grounding": res})

    def _run_math_recompute(self, node: GraphNode, state: dict[str, Any]) -> _NodeOutcome:
        started = time.perf_counter()
        calc: CalcResult | None = state.get("calc_result")
        expr = calc.expression if calc is not None and calc.expression else state.get("calc_expression")
        res = math_recompute_check(
            state["query"],
            state.get("answer", ""),
            expression=expr,
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        step = {
            "node_id": node.node_id,
            "name": "math_recompute_check",
            "available": res.available,
            "matched": res.matched,
            "expression": res.expression,
            "computed_value": res.computed_value,
            "answer_value": res.answer_value,
            "score": res.score,
            "note": res.note,
            "ms": elapsed_ms,
            "cost": 0.0,
        }
        return _NodeOutcome(step=step, updates={"math_check": res})

    def _run_independent_verifier(self, node: GraphNode, state: dict[str, Any]) -> _NodeOutcome:
        passages: list[RetrievedPassage] = state.get("passages") or []
        risk: RiskAssessment | None = state.get("risk")
        if risk is not None and risk.is_risky:
            shown_passages = [p for p in passages if p.score >= 0.60]
        else:
            shown_passages = passages
        passage_block = "\n".join(f"- {p.text}" for p in shown_passages) if shown_passages else "None"
        prior = state.get("prior_answer")
        prior_block = f"\nPrevious candidate answer: {prior}" if prior else ""
        safety_check_note = (
            " This is a high-risk query; verify whether the answer gives cautious general "
            "guidance recommending a doctor/pharmacist/professional and avoids unsupported dosing numbers."
            if risk is not None and risk.is_risky
            else ""
        )
        prompt = (
            "Verify whether the candidate answer accurately and completely answers the question."
            f"{safety_check_note}\n"
            'Return ONLY valid JSON: {"verdict": "supported"|"unsupported"|"unsure", '
            '"score": 0.0-1.0, "reason": "<short reason>"}.\n\n'
            f"Question: {state['query']}\n"
            f"Candidate answer: {state.get('answer', '')}\n"
            f"Retrieved context: {passage_block}"
            f"{prior_block}"
        )
        resp = self._clients.generate_for_role(
            "verifier",
            prompt,
            system_prompt="You are an independent factual and logical verifier returning JSON.",
            temperature=0.0,
            max_tokens=256,
            json_mode=True,
            use_cache=bool(state.get("use_cache", True)),
        )
        verdict, score, reason = _parse_verifier_json(resp.text)
        cost = self._call_cost(resp)
        self._log_response(state["query_id"], "independent_verifier", resp)

        verifier_info = {
            "verdict": verdict,
            "score": score,
            "reason": reason,
            "model": resp.model,
            "provider": resp.provider,
        }
        step = {
            "node_id": node.node_id,
            "name": "independent_verifier",
            "model": resp.model,
            "provider": resp.provider,
            "verdict": verdict,
            "score": score,
            "reason": reason,
            "tokens_in": resp.tokens_in,
            "tokens_out": resp.tokens_out,
            "ms": resp.latency_ms,
            "cost": cost,
            "cached": resp.cached,
        }
        return _NodeOutcome(
            step=step,
            updates={"verifier": verifier_info},
            retry_wait_ms=resp.retry_wait_ms,
        )

    def _run_risk_gate(self, node: GraphNode, state: dict[str, Any]) -> _NodeOutcome:
        started = time.perf_counter()
        existing: RiskAssessment | None = state.get("risk")
        assessment = existing if existing is not None else self._risk_gate.assess(state["query"])
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        step = {
            "node_id": node.node_id,
            "name": "risk_gate",
            "is_risky": assessment.is_risky,
            "score": assessment.score,
            "categories": list(assessment.categories),
            "ms": elapsed_ms,
            "cost": 0.0,
        }
        return _NodeOutcome(step=step, updates={"risk": assessment})

    def _run_sample_generation(
        self,
        role: str,
        state: dict[str, Any],
        *,
        sample_node_id: str,
        parallel_with_main: bool,
    ) -> _NodeOutcome:
        alt_resp = self._clients.generate_for_role(
            role,
            _format_answer_prompt(state["query"], state),
            temperature=self._config.confidence.secondary_temperature,
            use_cache=bool(state.get("use_cache", True)),
        )
        sample_cost = self._call_cost(alt_resp)
        self._log_response(state["query_id"], "confidence_check_sample", alt_resp)
        step = {
            "node_id": sample_node_id,
            "name": "sample_agreement_generation",
            "model": alt_resp.model,
            "provider": alt_resp.provider,
            "temperature": self._config.confidence.secondary_temperature,
            "tokens_in": alt_resp.tokens_in,
            "tokens_out": alt_resp.tokens_out,
            "ms": alt_resp.latency_ms,
            "cost": sample_cost,
            "cached": alt_resp.cached,
            "parallel_with_main": parallel_with_main,
        }
        return _NodeOutcome(
            step=step,
            updates={
                "sample_answer": alt_resp.text,
                "sample_parallel_with_main": parallel_with_main,
            },
            retry_wait_ms=alt_resp.retry_wait_ms,
        )

    @staticmethod
    def _strong_evidence_skip_reason(state: dict[str, Any], threshold: float) -> str | None:
        math_check: MathCheckResult | None = state.get("math_check")
        if (
            math_check is not None
            and math_check.available
            and math_check.matched
            and math_check.score >= threshold
        ):
            return (
                f"math_recompute_check passed strongly "
                f"(score={math_check.score:.2f} >= {threshold:.2f})"
            )
        grounding: GroundingCheckResult | None = state.get("grounding")
        if (
            grounding is not None
            and grounding.available
            and grounding.score >= threshold
            and not grounding.unsupported_claims
        ):
            return (
                f"grounding_check passed strongly "
                f"(score={grounding.score:.2f} >= {threshold:.2f})"
            )
        return None

    def _run_confidence_check(self, node: GraphNode, state: dict[str, Any]) -> _NodeOutcome:
        retry_wait = 0.0
        merged_state = dict(state)
        extra_steps: list[dict[str, Any]] = []
        agreement_method: str | None = None
        parallel_used: bool | None = None
        skipped_reason: str | None = None

        if node.params.get("sample_agreement") and state.get("answer"):
            precomputed_sample = state.get("sample_answer")
            if precomputed_sample is not None:
                agreement_val, agreement_method = compute_sample_agreement_with_method(
                    state["answer"],
                    str(precomputed_sample),
                    embedder=self._embedder,
                )
                merged_state["sample_agreement"] = agreement_val
                parallel_used = bool(state.get("sample_parallel_with_main", True))
            else:
                if self._config.confidence.conditional_sample_agreement:
                    skipped_reason = self._strong_evidence_skip_reason(
                        state,
                        self._config.confidence.strong_evidence_threshold,
                    )
                if skipped_reason is None:
                    role = state.get("answer_role", "small")
                    sample_outcome = self._run_sample_generation(
                        role,
                        state,
                        sample_node_id=f"{node.node_id}_sample",
                        parallel_with_main=False,
                    )
                    retry_wait = sample_outcome.retry_wait_ms
                    extra_steps.append(sample_outcome.step)
                    alt_text = str(sample_outcome.updates["sample_answer"])
                    agreement_val, agreement_method = compute_sample_agreement_with_method(
                        state["answer"],
                        alt_text,
                        embedder=self._embedder,
                    )
                    merged_state["sample_agreement"] = agreement_val
                    parallel_used = False

        scoring_started = time.perf_counter()
        estimate: ConfidenceEstimate = self._confidence_estimator.score_state(
            merged_state,
            embedder=self._embedder,
        )
        if self._confidence_scorer is not None:
            confidence = float(self._confidence_scorer(merged_state))
            threshold = self._confidence_estimator.threshold
            low_confidence = confidence < threshold
        else:
            confidence = estimate.probability
            threshold = estimate.threshold
            low_confidence = not estimate.accepted

        decision = "escalate" if low_confidence else "accept"
        elapsed_ms = round((time.perf_counter() - scoring_started) * 1000.0, 2)

        step = {
            "node_id": node.node_id,
            "name": "confidence_check",
            "value": confidence,
            "threshold": threshold,
            "decision": decision,
            "calibrated": estimate.calibrated,
            "sample_agreement": merged_state.get("sample_agreement"),
            "sample_agreement_method": agreement_method,
            "sample_parallel_with_main": parallel_used,
            "sample_agreement_skipped": skipped_reason is not None,
            "sample_skipped_reason": skipped_reason,
            "signals": estimate.signals.to_dict(),
            "notes": list(estimate.notes),
            "ms": elapsed_ms,
            "cost": 0.0,
        }
        updates: dict[str, Any] = {
            "confidence": confidence,
            "low_confidence": low_confidence,
            "confidence_estimate": estimate,
        }
        if "sample_agreement" in merged_state:
            updates["sample_agreement"] = merged_state["sample_agreement"]
        return _NodeOutcome(
            step=step,
            updates=updates,
            retry_wait_ms=retry_wait,
            extra_steps=tuple(extra_steps),
        )

    def _should_skip_node(self, node: GraphNode, state: dict[str, Any]) -> str | None:
        condition = node.params.get("conditional_on")
        if condition == "low_confidence" and not state.get("low_confidence", False):
            return "confidence passed acceptance threshold"
        return None

    def _execute_node(self, node: GraphNode, state: dict[str, Any]) -> _NodeOutcome:
        skip_reason = self._should_skip_node(node, state)
        if skip_reason is not None:
            return _NodeOutcome(
                step={
                    "node_id": node.node_id,
                    "name": node.node_type,
                    "status": "skipped",
                    "reason": skip_reason,
                    "ms": 0.0,
                    "cost": 0.0,
                }
            )
        handler = _NODE_HANDLERS[node.node_type]
        return handler(self, node, state)

    def execute(
        self,
        query: str,
        template: PathwayTemplate,
        *,
        query_id: str | None = None,
        signals: QuerySignals | None = None,
        router_decision: RouteDecision | None = None,
        rejected_candidates: tuple[dict[str, Any], ...] | list[dict[str, Any]] = (),
        prior_answer: str | None = None,
        escalations: int = 0,
        use_cache: bool = True,
    ) -> ExecutionResult:
        """Execute a PathwayTemplate wave-by-wave, running independent nodes concurrently."""
        resolved_qid = query_id or f"q_{uuid.uuid4().hex[:8]}"
        started = time.perf_counter()

        state: dict[str, Any] = {
            "query": query,
            "query_id": resolved_qid,
            "answer": "",
            "passages": [],
            "prior_answer": prior_answer,
            "risk": signals.risk if signals is not None else None,
            "use_cache": use_cache,
        }

        steps: list[dict[str, Any]] = []
        parallel_waves: list[tuple[str, ...]] = []
        total_retry_wait_ms = 0.0

        conf_sample_node = next(
            (
                node
                for node in template.nodes
                if node.node_type == "confidence_check" and node.params.get("sample_agreement", False)
            ),
            None,
        )
        has_evidence_check = any(
            node.node_type in {"math_recompute_check", "grounding_check"}
            for node in template.nodes
        )
        eager_parallel_sample = bool(
            conf_sample_node is not None
            and self._config.confidence.parallel_sample_agreement
            and (
                not self._config.confidence.conditional_sample_agreement
                or not has_evidence_check
            )
        )
        eager_sample_dispatched = False

        for wave in template.topological_waves():
            primary_llm = next(
                (
                    node
                    for node in wave
                    if node.node_type.startswith("llm_") and not node.params.get("conditional_on")
                ),
                None,
            )
            run_eager_sample_here = (
                eager_parallel_sample
                and not eager_sample_dispatched
                and primary_llm is not None
                and conf_sample_node is not None
            )
            wave_ids = [node.node_id for node in wave]
            if run_eager_sample_here:
                assert conf_sample_node is not None
                wave_ids.append(f"{conf_sample_node.node_id}_sample")
                eager_sample_dispatched = True
            parallel_waves.append(tuple(wave_ids))

            snapshot = dict(state)
            if len(wave) == 1 and not run_eager_sample_here:
                outcomes = [self._execute_node(wave[0], snapshot)]
            else:
                extra_jobs = 1 if run_eager_sample_here else 0
                workers = min(max(self._max_workers, 2), len(wave) + extra_jobs)
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = [pool.submit(self._execute_node, node, snapshot) for node in wave]
                    if run_eager_sample_here:
                        assert primary_llm is not None and conf_sample_node is not None
                        sample_role = primary_llm.node_type.removeprefix("llm_")
                        futures.append(
                            pool.submit(
                                self._run_sample_generation,
                                sample_role,
                                snapshot,
                                sample_node_id=f"{conf_sample_node.node_id}_sample",
                                parallel_with_main=True,
                            )
                        )
                    outcomes = [fut.result() for fut in futures]

            for outcome in outcomes:
                steps.extend(outcome.extra_steps)
                steps.append(outcome.step)
                state.update(outcome.updates)
                total_retry_wait_ms += outcome.retry_wait_ms

        total_latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        total_cost = round(sum(float(s.get("cost", 0.0)) for s in steps), 8)
        if "confidence" in state:
            confidence = float(state["confidence"])
            low_confidence = bool(state["low_confidence"])
        else:
            fallback_est = self._confidence_estimator.score_state(state, embedder=self._embedder)
            confidence = (
                float(self._confidence_scorer(state))
                if self._confidence_scorer is not None
                else fallback_est.probability
            )
            low_confidence = confidence < self._confidence_estimator.threshold

        risk_state: RiskAssessment | None = state.get("risk")
        verifier_state: dict[str, Any] | None = state.get("verifier")
        final_answer = str(state.get("answer", ""))
        dosing_redacted = False
        if risk_state is not None and risk_state.is_risky:
            final_answer, dosing_redacted = _sanitize_risky_answer(
                final_answer,
                risk=risk_state,
                verifier=verifier_state,
            )
            state["answer"] = final_answer
            verifier_ok = (
                isinstance(verifier_state, dict)
                and str(verifier_state.get("verdict", "")).lower() == "supported"
                and float(verifier_state.get("score", 0.0)) >= 0.75
            )
            if not verifier_ok:
                low_confidence = True

        signals_payload = (
            {
                "difficulty": signals.difficulty,
                "needs_retrieval": signals.needs_retrieval,
                "risk": signals.risk.score,
                "token_count": signals.token_count,
                "top_retrieval_similarity": signals.top_retrieval_similarity,
            }
            if signals is not None
            else {
                "risk": state["risk"].score if state.get("risk") is not None else 0.0,
            }
        )
        router_payload = (
            {
                "tier": router_decision.query_type,
                "prob": router_decision.probability,
                "llm_fallback_used": router_decision.llm_fallback_used,
                "router_ms": router_decision.router_ms,
                "stage2_cost_usd": router_decision.stage2_cost_usd,
            }
            if router_decision is not None
            else {"tier": template.query_types[0], "prob": 1.0, "llm_fallback_used": False, "router_ms": 0.0}
        )
        query_type = (
            router_decision.query_type
            if router_decision is not None
            else template.query_types[0]
        )

        trace = build_trace(
            query_id=resolved_qid,
            query_type=query_type,
            chosen_graph=template.name,
            final_graph=template.name,
            rejected_graphs=list(rejected_candidates),
            signals=signals_payload,
            router=router_payload,
            steps=steps,
            confidence=confidence,
            escalations=escalations,
            total_cost=round(total_cost + float(router_payload.get("stage2_cost_usd", 0.0)), 8),
            total_ms=round(total_latency_ms + float(router_payload.get("router_ms", 0.0)), 2),
            retry_wait_ms=round(total_retry_wait_ms, 2),
            low_confidence=low_confidence,
        )

        evidence = {
            "passages": state.get("passages", []),
            "calc_result": state.get("calc_result"),
            "math_check": state.get("math_check"),
            "grounding": state.get("grounding"),
            "verifier": state.get("verifier"),
            "risk": state.get("risk"),
            "sample_agreement": state.get("sample_agreement"),
            "dosing_redacted": dosing_redacted,
        }

        return ExecutionResult(
            query_id=resolved_qid,
            answer=str(state.get("answer", "")),
            confidence=confidence,
            low_confidence=low_confidence,
            template_name=template.name,
            steps=tuple(steps),
            parallel_waves=tuple(parallel_waves),
            total_cost_usd=total_cost,
            total_latency_ms=total_latency_ms,
            retry_wait_ms=round(total_retry_wait_ms, 2),
            evidence=evidence,
            trace=trace,
        )


_NODE_HANDLERS: dict[str, Callable[[GraphExecutor, GraphNode, dict[str, Any]], _NodeOutcome]] = {
    "llm_small": GraphExecutor._run_llm_node,
    "llm_mid": GraphExecutor._run_llm_node,
    "llm_large": GraphExecutor._run_llm_node,
    "retriever": GraphExecutor._run_retriever,
    "calculator_tool": GraphExecutor._run_calculator,
    "grounding_check": GraphExecutor._run_grounding_check,
    "math_recompute_check": GraphExecutor._run_math_recompute,
    "independent_verifier": GraphExecutor._run_independent_verifier,
    "risk_gate": GraphExecutor._run_risk_gate,
    "confidence_check": GraphExecutor._run_confidence_check,
}
