"""Two-stage query router with cold-start rules, LLM ambiguity fallback, and retraining."""

from __future__ import annotations

import json
import pickle
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from neuroroute.clients.base import LLMClientError, LLMResponse
from neuroroute.clients.registry import ClientRegistry
from neuroroute.config import NeuroRouteConfig
from neuroroute.signals import QuerySignals, SignalExtractor

if TYPE_CHECKING:
    from neuroroute.tracker import Tracker

QUERY_TYPES: tuple[str, ...] = (
    "simple_factual",
    "document_question",
    "math_problem",
    "complex_reasoning",
    "risky",
)

_QUERY_TYPE_ALIASES: dict[str, str] = {
    "easy_factual": "simple_factual",
    "easy": "simple_factual",
    "factual": "simple_factual",
    "document": "document_question",
    "doc": "document_question",
    "retrieval": "document_question",
    "math": "math_problem",
    "reasoning": "complex_reasoning",
    "hard": "complex_reasoning",
    "risk": "risky",
}


@dataclass(frozen=True)
class RouteDecision:
    """Output of the query router."""

    query_type: str
    probability: float
    llm_fallback_used: bool
    risk_override: bool
    router_ms: float
    stage2_cost_usd: float = 0.0
    stage2_latency_ms: float = 0.0
    stage2_tokens_in: int = 0
    stage2_tokens_out: int = 0
    stage2_model: str | None = None
    reason: str = ""


def normalize_query_type(raw_type: str) -> str:
    """Normalize query type labels and aliases into canonical QUERY_TYPES."""
    cleaned = raw_type.strip().lower()
    canonical = _QUERY_TYPE_ALIASES.get(cleaned, cleaned)
    if canonical not in QUERY_TYPES:
        raise ValueError(f"Unknown query_type label: {raw_type!r}")
    return canonical


def cold_start_label(query: str, signals: QuerySignals) -> str:
    """Return deterministic cold-start query_type label from extracted signals."""
    label, _, _ = rule_based_route(query, signals)
    return label


def rule_based_route(query: str, signals: QuerySignals) -> tuple[str, float, str]:
    """Cold-start rule classifier mapping QuerySignals to a query type."""
    if signals.risk.is_risky:
        cats = ", ".join(signals.risk.categories) or "risk"
        return "risky", max(0.85, signals.risk.score), f"risk gate triggered ({cats})"

    if signals.needs_retrieval and signals.doc_ref_hits > 0:
        return (
            "document_question",
            0.80,
            f"retrieval signal (doc_refs={signals.doc_ref_hits}, sim={signals.top_retrieval_similarity:.2f})",
        )

    low = query.lower()
    math_words = ("how many", "how much", "total", "calculate", "sum", "average", "percent", "solve")
    if signals.has_numbers and (
        signals.has_math_operators or any(w in low for w in math_words)
    ):
        return "math_problem", 0.82, "numeric + arithmetic/word-problem cues"

    if signals.reasoning_keyword_hits >= 1 or signals.token_count >= 22:
        return "complex_reasoning", 0.72, "reasoning keywords or multi-clause length"

    return "simple_factual", 0.78, "short factual query without math, retrieval, or risk cues"


def _build_feature_row(signals: QuerySignals) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(signals.embedding, dtype=np.float32),
            np.asarray(signals.feature_vector, dtype=np.float32),
        ]
    )


def _extract_json_block(text: str) -> dict[str, Any] | None:
    cleaned = text.strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None


class QueryRouter:
    """Stage-1 logistic classifier with Stage-2 small-LLM ambiguity fallback."""

    def __init__(
        self,
        config: NeuroRouteConfig,
        *,
        client_registry: ClientRegistry | None = None,
        signal_extractor: SignalExtractor | None = None,
        tracker: Tracker | None = None,
    ) -> None:
        self._config = config
        self._clients = client_registry
        self._extractor = signal_extractor
        self._tracker = tracker
        self._clf: LogisticRegression | None = None
        self._classes: tuple[str, ...] = ()

    @property
    def is_trained(self) -> bool:
        """Return True if a trained Stage-1 classifier is loaded."""
        return self._clf is not None

    def fit(self, signals_list: list[QuerySignals], labels: list[str]) -> dict[str, Any]:
        """Train Stage-1 logistic regression on [embedding + hand-built features]."""
        if len(signals_list) != len(labels):
            raise ValueError("signals_list and labels must have equal length")
        unique_labels = sorted(set(labels))
        if len(unique_labels) < 2:
            raise ValueError("At least two distinct query_type classes are required to train router")

        x_mat = np.vstack([_build_feature_row(sig) for sig in signals_list])
        clf = LogisticRegression(max_iter=1000, C=1.5, random_state=42)
        clf.fit(x_mat, labels)
        self._clf = clf
        self._classes = tuple(str(c) for c in clf.classes_)
        train_acc = float(clf.score(x_mat, labels))
        return {
            "samples": len(labels),
            "classes": list(self._classes),
            "train_accuracy": round(train_acc, 4),
        }

    def _extract_log_sample(
        self,
        entry: Mapping[str, Any],
        extractor: SignalExtractor | None,
    ) -> tuple[QuerySignals, str] | None:
        """Convert one labelled log dictionary into a (QuerySignals, label) pair."""
        raw_label = (
            entry.get("label")
            or entry.get("cheapest_correct_type")
            or entry.get("correct_query_type")
            or entry.get("target")
        )
        if raw_label is None:
            if entry.get("outcome_correct") is False:
                return None
            raw_label = entry.get("query_type")
        if raw_label is None:
            return None

        label = normalize_query_type(str(raw_label))
        sig = entry.get("signals")
        if isinstance(sig, QuerySignals):
            return sig, label

        query_text = str(entry.get("query_text") or entry.get("query") or "").strip()
        if not query_text:
            raise ValueError("Each training log entry must provide 'signals' or 'query_text'/'query'")
        active_extractor = extractor or self._extractor
        if active_extractor is None:
            raise ValueError("A SignalExtractor must be provided to extract features from query_text logs")
        return active_extractor.extract(query_text), label

    def train(
        self,
        labelled_logs: Sequence[Mapping[str, Any]],
        *,
        extractor: SignalExtractor | None = None,
    ) -> dict[str, Any]:
        """Train Stage-1 logistic regression from labelled logs or tracker traces."""
        signals_list: list[QuerySignals] = []
        labels: list[str] = []
        for entry in labelled_logs:
            sample = self._extract_log_sample(entry, extractor)
            if sample is not None:
                sig, label = sample
                signals_list.append(sig)
                labels.append(label)
        if not labels:
            raise ValueError("No usable labelled samples found in training logs")
        return self.fit(signals_list, labels)

    def save(self, path: str | Path | None = None) -> Path:
        """Persist trained Stage-1 classifier to disk."""
        target = Path(path or self._config.router.model_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as handle:
            pickle.dump({"clf": self._clf, "classes": self._classes}, handle)
        return target

    def load(self, path: str | Path | None = None) -> bool:
        """Load trained Stage-1 classifier from disk if present."""
        target = Path(path or self._config.router.model_path)
        if not target.exists():
            return False
        with target.open("rb") as handle:
            payload = pickle.load(handle)
        self._clf = payload.get("clf")
        self._classes = tuple(payload.get("classes", ()))
        return self._clf is not None

    def _call_small_router_model(self, prompt: str, *, use_cache: bool = True) -> LLMResponse:
        """Invoke small model via ClientRegistry using strict JSON router prompt."""
        assert self._clients is not None
        if hasattr(self._clients, "generate_for_role"):
            return self._clients.generate_for_role(
                "small",
                prompt,
                system_prompt="You are a strict JSON query router.",
                temperature=0.0,
                max_tokens=96,
                json_mode=True,
                use_cache=use_cache,
            )
        return self._clients.generate(
            prompt,
            "small",
            0.0,
            96,
            system_prompt="You are a strict JSON query router.",
            json_mode=True,
            use_cache=use_cache,
        )

    def _stage2_llm_classify(
        self,
        query: str,
        *,
        query_id: str | None = None,
        use_cache: bool = True,
    ) -> tuple[str, float, dict[str, Any]] | None:
        if self._clients is None:
            return None
        prompt = (
            "Classify the query into one query_type from: "
            "simple_factual, document_question, math_problem, complex_reasoning, risky.\n"
            "Return ONLY valid JSON: "
            '{"query_type": "<type>", "needs_retrieval": true/false, "confidence": 0.0-1.0}.\n\n'
            f"Query: {query}"
        )
        try:
            resp = self._call_small_router_model(prompt, use_cache=use_cache)
        except LLMClientError:
            return None

        if self._tracker is not None and query_id is not None:
            self._tracker.log_call(query_id, "router_overhead", resp)

        parsed = _extract_json_block(resp.text)
        cost = (
            0.0
            if resp.provider == "mock"
            else self._config.estimate_cost(resp.model, resp.tokens_in, resp.tokens_out)
        )
        meta = {
            "cost_usd": cost,
            "latency_ms": resp.latency_ms,
            "tokens_in": resp.tokens_in,
            "tokens_out": resp.tokens_out,
            "model": resp.model,
        }
        if not parsed:
            return None
        qtype = str(parsed.get("query_type", "")).strip()
        if qtype not in QUERY_TYPES:
            return None
        conf = min(1.0, max(0.0, float(parsed.get("confidence", 0.70))))
        if parsed.get("needs_retrieval") is True and qtype == "simple_factual":
            qtype = "document_question"
        return qtype, conf, meta

    def route(
        self,
        query: str,
        signals: QuerySignals,
        *,
        query_id: str | None = None,
        use_cache: bool = True,
    ) -> RouteDecision:
        """Classify query type via Stage-1 classifier, optional Stage-2 LLM, and risk gate."""
        started = time.perf_counter()

        if signals.risk.is_risky:
            elapsed = round((time.perf_counter() - started) * 1000.0, 2)
            cats = ", ".join(signals.risk.categories) or "risk"
            return RouteDecision(
                query_type="risky",
                probability=max(0.85, signals.risk.score),
                llm_fallback_used=False,
                risk_override=True,
                router_ms=elapsed,
                reason=f"risk gate override ({cats})",
            )

        if self._clf is not None:
            row = _build_feature_row(signals).reshape(1, -1)
            probs = self._clf.predict_proba(row)[0]
            best_idx = int(np.argmax(probs))
            top_prob = float(probs[best_idx])
            top_type = self._classes[best_idx]

            if top_prob >= self._config.router.stage1_threshold:
                elapsed = round((time.perf_counter() - started) * 1000.0, 2)
                return RouteDecision(
                    query_type=top_type,
                    probability=round(top_prob, 4),
                    llm_fallback_used=False,
                    risk_override=False,
                    router_ms=elapsed,
                    reason=f"stage1 logistic classifier (prob={top_prob:.2f})",
                )

            if self._config.router.use_llm_fallback and self._clients is not None:
                llm_res = self._stage2_llm_classify(query, query_id=query_id, use_cache=use_cache)
                if llm_res is not None:
                    qtype, conf, meta = llm_res
                    elapsed = round((time.perf_counter() - started) * 1000.0, 2)
                    return RouteDecision(
                        query_type=qtype,
                        probability=round(conf, 4),
                        llm_fallback_used=True,
                        risk_override=False,
                        router_ms=elapsed,
                        stage2_cost_usd=meta["cost_usd"],
                        stage2_latency_ms=meta["latency_ms"],
                        stage2_tokens_in=meta["tokens_in"],
                        stage2_tokens_out=meta["tokens_out"],
                        stage2_model=meta["model"],
                        reason=f"stage2 LLM fallback (stage1 prob={top_prob:.2f} < threshold)",
                    )

            elapsed = round((time.perf_counter() - started) * 1000.0, 2)
            return RouteDecision(
                query_type=top_type,
                probability=round(top_prob, 4),
                llm_fallback_used=False,
                risk_override=False,
                router_ms=elapsed,
                reason=f"stage1 best class below threshold (no LLM fallback used)",
            )

        # Cold-start: use deterministic rules first; only call LLM fallback if rule confidence is low.
        rule_type, rule_prob, rule_reason = rule_based_route(query, signals)
        if (
            rule_prob < self._config.router.stage1_threshold
            and self._config.router.use_llm_fallback
            and self._clients is not None
        ):
            llm_res = self._stage2_llm_classify(query, query_id=query_id, use_cache=use_cache)
            if llm_res is not None:
                qtype, conf, meta = llm_res
                elapsed = round((time.perf_counter() - started) * 1000.0, 2)
                return RouteDecision(
                    query_type=qtype,
                    probability=round(conf, 4),
                    llm_fallback_used=True,
                    risk_override=False,
                    router_ms=elapsed,
                    stage2_cost_usd=meta["cost_usd"],
                    stage2_latency_ms=meta["latency_ms"],
                    stage2_tokens_in=meta["tokens_in"],
                    stage2_tokens_out=meta["tokens_out"],
                    stage2_model=meta["model"],
                    reason="cold-start stage2 LLM fallback",
                )

        elapsed = round((time.perf_counter() - started) * 1000.0, 2)
        return RouteDecision(
            query_type=rule_type,
            probability=round(rule_prob, 4),
            llm_fallback_used=False,
            risk_override=False,
            router_ms=elapsed,
            reason=f"cold-start rule: {rule_reason}",
        )


def train(
    labelled_logs: Sequence[Mapping[str, Any]],
    config: NeuroRouteConfig,
    extractor: SignalExtractor,
    *,
    save_path: str | Path | None = None,
) -> QueryRouter:
    """Convenience function to instantiate and train a QueryRouter from labelled logs."""
    router = QueryRouter(config, signal_extractor=extractor)
    router.train(labelled_logs, extractor=extractor)
    if save_path is not None:
        router.save(save_path)
    return router
