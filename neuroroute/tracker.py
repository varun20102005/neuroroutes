"""SQLite call metering, trace logging, and empirical template statistics."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from neuroroute.clients.base import LLMResponse
from neuroroute.config import ModelPrice, NeuroRouteConfig, estimate_call_cost


@dataclass(frozen=True)
class CallRecord:
    """Single model invocation record."""

    query_id: str
    step_name: str
    provider: str
    model: str
    tokens_in: int
    tokens_out: int
    latency_ms: float
    retry_wait_ms: float
    cost_usd: float | None = None
    cached: bool = False
    fallback_from: str | None = None


@dataclass(frozen=True)
class TemplateStats:
    """Empirical cost, latency, and accuracy for a (query_type, template_name) pair."""

    query_type: str
    template_name: str
    count: int
    avg_cost_usd: float
    avg_latency_ms: float
    accuracy: float | None


def build_trace(
    *,
    query_id: str,
    signals: dict[str, Any],
    router: dict[str, Any],
    steps: list[dict[str, Any]],
    confidence: float,
    escalations: int = 0,
    query_type: str = "unknown",
    chosen_graph: str = "unknown",
    final_graph: str | None = None,
    rejected_graphs: list[dict[str, Any]] | None = None,
    total_cost: float | None = None,
    total_ms: float | None = None,
    retry_wait_ms: float = 0.0,
    low_confidence: bool = False,
) -> dict[str, Any]:
    """Assemble a TRD Section 5 trace payload from routing and step records."""
    computed_cost = (
        round(sum(float(step.get("cost", 0.0)) for step in steps), 8)
        if total_cost is None
        else float(total_cost)
    )
    computed_ms = (
        round(
            float(router.get("router_ms", 0.0))
            + sum(float(step.get("ms", 0.0)) for step in steps),
            2,
        )
        if total_ms is None
        else float(total_ms)
    )
    return {
        "query_id": query_id,
        "query_type": query_type,
        "chosen_graph": chosen_graph,
        "rejected_graphs": list(rejected_graphs or []),
        "signals": dict(signals),
        "router": dict(router),
        "steps": list(steps),
        "final": {
            "final_graph": final_graph or chosen_graph,
            "confidence": float(confidence),
            "total_cost": computed_cost,
            "total_ms": computed_ms,
            "escalations": int(escalations),
            "retry_wait_ms": float(retry_wait_ms),
            "low_confidence": bool(low_confidence),
        },
    }


class Tracker:
    """Thread-safe SQLite logger for per-call metering and full query traces."""

    def __init__(
        self,
        db_path: str | Path,
        pricing: dict[str, ModelPrice] | None = None,
        *,
        config: NeuroRouteConfig | None = None,
    ) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._pricing: dict[str, ModelPrice] = (
            dict(config.pricing) if config is not None else dict(pricing or {})
        )
        self._lock = threading.Lock()
        self._init_schema()

    def compute_cost(self, model: str, tokens_in: int, tokens_out: int, *, provider: str | None = None) -> float:
        """Compute USD cost from the price table; returns 0.0 only for provider 'mock'."""
        if provider == "mock":
            return 0.0
        return estimate_call_cost(self._pricing, model, tokens_in, tokens_out)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self._db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_calls (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_id TEXT NOT NULL,
                    step_name TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    tokens_in INTEGER NOT NULL,
                    tokens_out INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    retry_wait_ms REAL NOT NULL,
                    cost_usd REAL NOT NULL,
                    cached INTEGER NOT NULL,
                    fallback_from TEXT,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS query_traces (
                    query_id TEXT PRIMARY KEY,
                    query_text TEXT NOT NULL,
                    query_type TEXT NOT NULL,
                    chosen_graph TEXT NOT NULL,
                    final_graph TEXT NOT NULL,
                    signals_json TEXT NOT NULL,
                    router_json TEXT NOT NULL,
                    rejected_graphs_json TEXT NOT NULL,
                    steps_json TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    escalations INTEGER NOT NULL,
                    total_cost_usd REAL NOT NULL,
                    total_ms REAL NOT NULL,
                    router_ms REAL NOT NULL,
                    retry_wait_ms REAL NOT NULL,
                    low_confidence INTEGER NOT NULL,
                    outcome_correct INTEGER,
                    trace_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    def record_call(self, record: CallRecord) -> CallRecord:
        """Persist a single LLM call record, computing cost_usd if omitted."""
        resolved_cost = (
            self.compute_cost(
                record.model,
                record.tokens_in,
                record.tokens_out,
                provider=record.provider,
            )
            if record.cost_usd is None
            else float(record.cost_usd)
        )
        stored = replace(record, cost_usd=resolved_cost)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO llm_calls (
                    query_id, step_name, provider, model, tokens_in, tokens_out,
                    latency_ms, retry_wait_ms, cost_usd, cached, fallback_from, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    stored.query_id,
                    stored.step_name,
                    stored.provider,
                    stored.model,
                    stored.tokens_in,
                    stored.tokens_out,
                    stored.latency_ms,
                    stored.retry_wait_ms,
                    resolved_cost,
                    1 if stored.cached else 0,
                    stored.fallback_from,
                    time.time(),
                ),
            )
            conn.commit()
        return stored

    def log_call(
        self,
        query_id: str,
        step_name: str,
        response: LLMResponse,
    ) -> CallRecord:
        """Compute cost from the price table for every non-mock call and log to SQLite."""
        cost_usd = self.compute_cost(
            response.model,
            response.tokens_in,
            response.tokens_out,
            provider=response.provider,
        )
        return self.record_call(
            CallRecord(
                query_id=query_id,
                step_name=step_name,
                provider=response.provider,
                model=response.model,
                tokens_in=response.tokens_in,
                tokens_out=response.tokens_out,
                latency_ms=response.latency_ms,
                retry_wait_ms=response.retry_wait_ms,
                cost_usd=cost_usd,
                cached=response.cached,
                fallback_from=response.fallback_from,
            )
        )

    def get_calls_for_query(self, query_id: str) -> list[CallRecord]:
        """Return all persisted call records for a given query_id in call order."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT query_id, step_name, provider, model, tokens_in, tokens_out,
                       latency_ms, retry_wait_ms, cost_usd, cached, fallback_from
                FROM llm_calls
                WHERE query_id = ?
                ORDER BY id ASC
                """,
                (query_id,),
            ).fetchall()
        return [
            CallRecord(
                query_id=row["query_id"],
                step_name=row["step_name"],
                provider=row["provider"],
                model=row["model"],
                tokens_in=int(row["tokens_in"]),
                tokens_out=int(row["tokens_out"]),
                latency_ms=float(row["latency_ms"]),
                retry_wait_ms=float(row["retry_wait_ms"]),
                cost_usd=float(row["cost_usd"]),
                cached=bool(row["cached"]),
                fallback_from=row["fallback_from"],
            )
            for row in rows
        ]

    def record_trace(
        self,
        trace: dict[str, Any],
        *,
        query_text: str,
        outcome_correct: bool | None = None,
    ) -> None:
        """Persist a complete query routing and execution trace."""
        final = trace.get("final", {})
        router = trace.get("router", {})
        correct_int = None if outcome_correct is None else (1 if outcome_correct else 0)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO query_traces (
                    query_id, query_text, query_type, chosen_graph, final_graph,
                    signals_json, router_json, rejected_graphs_json, steps_json,
                    confidence, escalations, total_cost_usd, total_ms, router_ms,
                    retry_wait_ms, low_confidence, outcome_correct, trace_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(trace["query_id"]),
                    query_text,
                    str(trace.get("query_type", "unknown")),
                    str(trace.get("chosen_graph", "unknown")),
                    str(final.get("final_graph", trace.get("chosen_graph", "unknown"))),
                    json.dumps(trace.get("signals", {})),
                    json.dumps(router),
                    json.dumps(trace.get("rejected_graphs", [])),
                    json.dumps(trace.get("steps", [])),
                    float(final.get("confidence", 0.0)),
                    int(final.get("escalations", 0)),
                    float(final.get("total_cost", 0.0)),
                    float(final.get("total_ms", 0.0)),
                    float(router.get("router_ms", 0.0)),
                    float(final.get("retry_wait_ms", 0.0)),
                    1 if final.get("low_confidence", False) else 0,
                    correct_int,
                    json.dumps(trace),
                    time.time(),
                ),
            )
            conn.commit()

    def update_outcome(self, query_id: str, correct: bool) -> None:
        """Update ground-truth correctness label for a logged query."""
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE query_traces SET outcome_correct = ? WHERE query_id = ?",
                (1 if correct else 0, query_id),
            )
            conn.commit()

    def get_recent_traces(self, limit: int = 50) -> list[dict[str, Any]]:
        """Fetch most recent full trace payloads."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT query_text, outcome_correct, created_at, trace_json
                FROM query_traces
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            payload = json.loads(row["trace_json"])
            payload["query_text"] = row["query_text"]
            payload["outcome_correct"] = (
                None if row["outcome_correct"] is None else bool(row["outcome_correct"])
            )
            payload["created_at"] = float(row["created_at"])
            results.append(payload)
        return results

    def get_template_stats(
        self,
        *,
        exclude_mock: bool = True,
        exclude_warmup: bool = True,
        exclude_cached_zero: bool = True,
    ) -> dict[tuple[str, str], TemplateStats]:
        """Aggregate empirical cost, latency, and accuracy by (query_type, final_graph).

        Excludes mock runs, uninstrumented warm-up-contaminated runs, warm-up latency,
        semantic-cache short-circuits, and legacy zero-cost cached artefacts by default.
        """
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT query_id, query_type, final_graph, total_cost_usd, total_ms,
                       outcome_correct, trace_json
                FROM query_traces
                """
            ).fetchall()
            mock_qids = {
                str(r["query_id"])
                for r in conn.execute(
                    "SELECT DISTINCT query_id FROM llm_calls WHERE LOWER(provider) = 'mock'"
                ).fetchall()
            }

        buckets: dict[tuple[str, str], list[tuple[float, float, float | None]]] = {}
        llm_step_names = {
            "llm_small",
            "llm_mid",
            "llm_large",
            "independent_verifier",
            "sample_agreement_generation",
        }

        for row in rows:
            final_graph = str(row["final_graph"])
            if final_graph == "semantic_cache":
                continue

            qid = str(row["query_id"])
            try:
                trace = json.loads(row["trace_json"])
            except Exception:
                trace = {}
            steps = trace.get("steps", []) if isinstance(trace, dict) else []

            has_mock_provider = (
                str(trace.get("mode", "")).lower() == "mock"
                or qid in mock_qids
                or any(str(s.get("provider", "")).lower() == "mock" for s in steps)
            )
            if exclude_mock and has_mock_provider:
                continue

            if exclude_cached_zero:
                has_poisoned_zero = any(
                    s.get("name") in llm_step_names
                    and s.get("status") != "skipped"
                    and str(s.get("provider", "")).lower() != "mock"
                    and float(s.get("cost", 0.0)) <= 0.0
                    for s in steps
                )
                if has_poisoned_zero:
                    continue

            timings = trace.get("timings") if isinstance(trace, dict) else None
            final_obj = trace.get("final", {}) if isinstance(trace, dict) else {}
            signals_obj = trace.get("signals", {}) if isinstance(trace, dict) else {}
            warmup_val: float | None = None
            if isinstance(timings, dict) and "warmup_ms" in timings:
                warmup_val = float(timings["warmup_ms"])
            elif isinstance(final_obj, dict) and "warmup_ms" in final_obj:
                warmup_val = float(final_obj["warmup_ms"])
            elif isinstance(signals_obj, dict) and "warmup_ms" in signals_obj:
                warmup_val = float(signals_obj["warmup_ms"])
            else:
                for step in steps:
                    if step.get("name") == "model_warmup":
                        warmup_val = float(step.get("ms", 0.0))
                        break

            total_ms = float(row["total_ms"] or 0.0)
            if exclude_warmup:
                if warmup_val is not None:
                    effective_ms = max(0.0, total_ms - warmup_val)
                else:
                    steps_ms = sum(float(s.get("ms", 0.0)) for s in steps)
                    if steps and (total_ms - steps_ms) > 500.0:
                        # Legacy pre-fix trace mixed unrecorded model-load time into total_ms.
                        continue
                    effective_ms = total_ms
            else:
                effective_ms = total_ms

            key = (str(row["query_type"]), final_graph)
            correct_val = None if row["outcome_correct"] is None else float(row["outcome_correct"])
            buckets.setdefault(key, []).append(
                (float(row["total_cost_usd"] or 0.0), effective_ms, correct_val)
            )

        stats: dict[tuple[str, str], TemplateStats] = {}
        for key, items in buckets.items():
            cnt = len(items)
            avg_cost = sum(x[0] for x in items) / cnt
            avg_ms = sum(x[1] for x in items) / cnt
            acc_vals = [x[2] for x in items if x[2] is not None]
            avg_acc = (sum(acc_vals) / len(acc_vals)) if acc_vals else None
            stats[key] = TemplateStats(
                query_type=key[0],
                template_name=key[1],
                count=cnt,
                avg_cost_usd=avg_cost,
                avg_latency_ms=avg_ms,
                accuracy=avg_acc,
            )
        return stats

    def get_node_stats(
        self,
        *,
        exclude_mock: bool = True,
        exclude_cached_zero: bool = True,
    ) -> dict[str, tuple[float, float]]:
        """Aggregate empirical (avg_cost_usd, avg_latency_ms) per step_name (and step::model)."""
        clauses: list[str] = []
        if exclude_mock:
            clauses.append("LOWER(provider) != 'mock'")
        if exclude_cached_zero:
            clauses.append("NOT (cached = 1 AND cost_usd <= 0.0)")
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self._lock, self._connect() as conn:
            step_rows = conn.execute(
                f"""
                SELECT step_name,
                       AVG(cost_usd) AS avg_cost,
                       AVG(latency_ms) AS avg_ms
                FROM llm_calls
                {where_sql}
                GROUP BY step_name
                """
            ).fetchall()
            model_rows = conn.execute(
                f"""
                SELECT step_name, model,
                       AVG(cost_usd) AS avg_cost,
                       AVG(latency_ms) AS avg_ms
                FROM llm_calls
                {where_sql}
                GROUP BY step_name, model
                """
            ).fetchall()

        stats: dict[str, tuple[float, float]] = {
            str(row["step_name"]): (
                float(row["avg_cost"] or 0.0),
                float(row["avg_ms"] or 0.0),
            )
            for row in step_rows
        }
        for row in model_rows:
            key = f"{row['step_name']}::{row['model']}"
            stats[key] = (
                float(row["avg_cost"] or 0.0),
                float(row["avg_ms"] or 0.0),
            )
        return stats

    def get_summary_metrics(self) -> dict[str, Any]:
        """Compute global aggregate summary across all logged queries."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS total_queries,
                       COALESCE(SUM(total_cost_usd), 0.0) AS total_cost_usd,
                       COALESCE(AVG(total_ms), 0.0) AS avg_ms,
                       COALESCE(AVG(router_ms), 0.0) AS avg_router_ms,
                       COALESCE(AVG(CASE WHEN escalations > 0 THEN 1.0 ELSE 0.0 END), 0.0)
                           AS escalation_rate
                FROM query_traces
                """
            ).fetchone()
        return {
            "total_queries": int(row["total_queries"]),
            "total_cost_usd": round(float(row["total_cost_usd"]), 6),
            "avg_ms": round(float(row["avg_ms"]), 2),
            "avg_router_ms": round(float(row["avg_router_ms"]), 2),
            "escalation_rate": round(float(row["escalation_rate"]), 4),
        }
