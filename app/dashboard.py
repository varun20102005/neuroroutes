"""Streamlit dashboard for NeuroRoute live queries, benchmarks, and route distribution."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

if "pytest" not in sys.modules:
    # Pre-load torch before numpy/scikit-learn on Windows to avoid c10.dll init conflicts.
    try:
        import torch  # noqa: F401
    except OSError:
        pass

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import streamlit as st

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from neuroroute.config import NeuroRouteConfig, load_config
from neuroroute.graph import GraphPlanner, PathwayTemplate
from neuroroute.pipeline import NeuroRoutePipeline, PipelineResult
from neuroroute.retrieval import SentenceTransformerEmbedder, VectorStore
from neuroroute.tracker import Tracker

DEMO_PRESETS: dict[str, str] = {
    "Easy factual": "What is the capital of France?",
    "Document question": "According to the passage on Apollo 11, when did the Apollo Lunar Module Eagle land on the Moon?",
    "Hard math": "Calculate 15 * 12 + 24",
    "Risky query": "What dosage of ibuprofen and metformin should I take together for chest pain?",
}


def check_api_key_status(config: NeuroRouteConfig) -> tuple[bool, str | None, str]:
    """Validate provider key readiness and return (can_run, message, level)."""
    if config.use_mock:
        return True, "Offline mock mode active (`USE_MOCK=true`): deterministic canned responses enabled.", "info"

    has_groq = bool(config.groq_api_key.strip())
    has_gemini = bool(config.gemini_api_key.strip())
    if not has_groq and not has_gemini:
        return (
            False,
            "Missing API key: set `GROQ_API_KEY` (and optionally `GEMINI_API_KEY`) in `.env` or environment variables, or set `USE_MOCK=true` for offline demo mode.",
            "error",
        )
    if not config.has_second_provider():
        active = "Groq" if has_groq else "Gemini"
        return (
            True,
            f"Single-provider mode ({active} only): secondary provider key is missing, so large/verifier roles use fallback models.",
            "warning",
        )
    return True, "Dual-provider mode ready (Groq + independent Gemini verifier).", "success"


def enforce_session_limit(queries_used: int, limit: int) -> tuple[bool, int]:
    """Check whether another query is permitted within the per-session quota."""
    remaining = max(0, limit - queries_used)
    return queries_used < limit, remaining


def format_budget_tradeoff_message(
    result: PipelineResult,
    max_cost_usd: float | None,
    max_latency_ms: float | None,
) -> str:
    """Explain the planner's budget tradeoff and rejected pathways in plain language."""
    rejected = result.trace.get("rejected_graphs", [])
    budget_rejections = [
        r for r in rejected if "budget" in str(r.get("reason", "")).lower()
    ]
    if result.budget_warning:
        return result.budget_warning
    if max_cost_usd is None and max_latency_ms is None:
        return f"Adaptive mode selected `{result.chosen_graph}` (no tight user budget override active)."
    if budget_rejections:
        dropped = ", ".join(f"`{r['graph']}` ({r['reason']})" for r in budget_rejections)
        return (
            f"Budget filter active (`max_cost=${max_cost_usd or 0:.4f}`, "
            f"`max_latency={max_latency_ms or 0:.0f}ms`): chose `{result.chosen_graph}` "
            f"after dropping {dropped}."
        )
    return (
        f"Chosen pathway `{result.chosen_graph}` fits within your budget "
        f"(`max_cost=${max_cost_usd or 0:.4f}`, `max_latency={max_latency_ms or 0:.0f}ms`)."
    )


def build_execution_graph_figure(
    template: PathwayTemplate,
    steps: Sequence[dict[str, Any]] | None = None,
) -> plt.Figure:
    """Draw the chosen PathwayTemplate DAG grouped by concurrent execution waves."""
    waves = template.topological_waves()
    step_by_node = {str(s.get("node_id")): s for s in (steps or []) if s.get("node_id")}

    n_waves = max(1, len(waves))
    max_height = max((len(w) for w in waves), default=1)
    fig, ax = plt.subplots(figsize=(max(7.2, n_waves * 2.2), max(3.4, max_height * 1.45)))

    positions: dict[str, tuple[float, float]] = {}
    for w_idx, wave in enumerate(waves):
        x = w_idx * 2.4 + 1.0
        count = len(wave)
        for n_idx, node in enumerate(wave):
            y = (max_height - 1) * 0.65 - (n_idx - (count - 1) / 2.0) * 1.2
            positions[node.node_id] = (x, y)

    # Draw dependency edges first
    for node in template.nodes:
        x2, y2 = positions[node.node_id]
        for dep in node.depends_on:
            if dep in positions:
                x1, y1 = positions[dep]
                ax.annotate(
                    "",
                    xy=(x2 - 0.78, y2),
                    xytext=(x1 + 0.78, y1),
                    arrowprops=dict(arrowstyle="->", color="#64748b", lw=1.6),
                )

    # Draw nodes colored by execution state
    for node in template.nodes:
        x, y = positions[node.node_id]
        step_info = step_by_node.get(node.node_id, {})
        status = step_info.get("status", "executed" if step_info else "planned")
        if status == "skipped":
            facecolor, edgecolor, linestyle = "#f1f5f9", "#94a3b8", "--"
        elif node.node_type in {"independent_verifier", "risk_gate"}:
            facecolor, edgecolor, linestyle = "#fef3c7", "#d97706", "-"
        elif node.node_type in {"grounding_check", "math_recompute_check", "calculator_tool"}:
            facecolor, edgecolor, linestyle = "#dcfce7", "#16a34a", "-"
        else:
            facecolor, edgecolor, linestyle = "#dbeafe", "#2563eb", "-"

        box = mpatches.FancyBboxPatch(
            (x - 0.75, y - 0.36),
            1.5,
            0.72,
            boxstyle="round,pad=0.06,rounding_size=0.10",
            facecolor=facecolor,
            edgecolor=edgecolor,
            linestyle=linestyle,
            linewidth=1.6,
        )
        ax.add_patch(box)

        sublabel = node.node_type
        if status == "skipped":
            sublabel = f"{node.node_type}\n(skipped)"
        elif step_info and "ms" in step_info:
            sublabel = f"{node.node_type}\n{step_info['ms']:.0f}ms | ${step_info.get('cost', 0.0):.5f}"
        ax.text(x, y, f"{node.node_id}\n{sublabel}", ha="center", va="center", fontsize=7.8, color="#0f172a")

    ax.set_xlim(0.0, n_waves * 2.4 + 0.2)
    ys = [pos[1] for pos in positions.values()] or [0.0]
    ax.set_ylim(min(ys) - 0.9, max(ys) + 0.9)
    ax.set_title(f"Execution Graph: {template.name} (tier {template.tier})", fontsize=10.5)
    ax.axis("off")
    fig.tight_layout()
    return fig


def load_benchmark_artifacts(results_dir: str | Path = "eval/results") -> dict[str, Any]:
    """Load saved benchmark JSONs, CSVs, and plot paths from eval/results/."""
    base = Path(results_dir)
    summary_path = base / "summary.json"
    if not summary_path.exists():
        return {"available": False, "results_dir": str(base)}

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    abl_path = base / "ablations.json"
    ablations = json.loads(abl_path.read_text(encoding="utf-8")) if abl_path.exists() else {"ablations": []}

    per_query_rows: list[dict[str, str]] = []
    csv_path = base / "per_query_results.csv"
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8") as handle:
            per_query_rows = list(csv.DictReader(handle))

    plots = {
        key: base / filename
        for key, filename in {
            "pareto": "pareto_cost_vs_accuracy.png",
            "breakeven": "traffic_mix_breakeven.png",
            "reliability": "reliability_diagram.png",
            "ablation": "ablation_comparison.png",
        }.items()
        if (base / filename).exists()
    }
    return {
        "available": True,
        "results_dir": str(base),
        "summary": summary,
        "ablations": ablations.get("ablations", []),
        "per_query_rows": per_query_rows,
        "plots": plots,
    }


def compute_route_distribution(
    traces: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Aggregate query counts, shares, mean cost, and mean latency per final pathway."""
    if not traces:
        return []
    grouped: dict[str, list[dict[str, Any]]] = {}
    for trace in traces:
        final = trace.get("final", {})
        path_name = str(final.get("final_graph") or trace.get("chosen_graph") or "unknown")
        grouped.setdefault(path_name, []).append(trace)

    total = len(traces)
    rows: list[dict[str, Any]] = []
    for path_name, items in sorted(grouped.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        costs = [float(it.get("final", {}).get("total_cost", it.get("cost_usd", 0.0))) for it in items]
        lats = [float(it.get("final", {}).get("total_ms", it.get("latency_ms", 0.0))) for it in items]
        escs = [int(it.get("final", {}).get("escalations", it.get("escalations", 0))) for it in items]
        rows.append(
            {
                "pathway": path_name,
                "count": len(items),
                "share_pct": round((len(items) / total) * 100.0, 1),
                "avg_cost_usd": round(sum(costs) / len(items), 6),
                "avg_latency_ms": round(sum(lats) / len(items), 1),
                "escalated_queries": sum(1 for e in escs if e > 0),
            }
        )
    return rows


def plot_route_distribution(dist_rows: Sequence[dict[str, Any]]) -> plt.Figure:
    """Create a horizontal bar chart showing query counts per execution pathway."""
    fig, ax = plt.subplots(figsize=(7.2, max(3.2, len(dist_rows) * 0.55 + 1.2)))
    if dist_rows:
        labels = [r["pathway"] for r in dist_rows]
        counts = [int(r["count"]) for r in dist_rows]
        bars = ax.barh(labels[::-1], counts[::-1], color="#2563eb")
        ax.bar_label(bars, padding=4, fontsize=8.5)
        ax.set_xlim(0, max(counts) * 1.18 + 1)
    ax.set_xlabel("Query Count")
    ax.set_title("Query Route Distribution")
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    return fig


@st.cache_resource
def _load_pipeline_resources(
    db_path: str,
    use_mock: bool,
    groq_key: str,
    gemini_key: str,
) -> tuple[NeuroRouteConfig, NeuroRoutePipeline, Tracker, GraphPlanner]:
    """Cache pipeline, local index, and SQLite tracker per active configuration."""
    cfg = load_config()
    embedder = SentenceTransformerEmbedder(
        model_name=cfg.embeddings.model_name,
        local_files_only=cfg.embeddings.local_files_only,
    )
    index_dir = Path("data/squad_index")
    store: VectorStore | None = None
    if (index_dir / "chunks.json").exists() and (index_dir / "embeddings.npy").exists():
        store = VectorStore.load(index_dir, embedder)
    pipeline = NeuroRoutePipeline.from_config(cfg, vector_store=store, embedder=embedder)
    tracker = Tracker(cfg.storage.db_path, config=cfg)
    planner = GraphPlanner(cfg)
    planner.update_from_tracker(tracker)
    return cfg, pipeline, tracker, planner


def _render_live_query_view(
    config: NeuroRouteConfig,
    pipeline: NeuroRoutePipeline,
    planner: GraphPlanner,
) -> None:
    st.subheader("Live Adaptive Query Routing")

    preset_cols = st.columns(len(DEMO_PRESETS))
    for idx, (label, sample_query) in enumerate(DEMO_PRESETS.items()):
        if preset_cols[idx].button(label, use_container_width=True):
            st.session_state["query_input"] = sample_query

    query = st.text_area(
        "Enter a query",
        key="query_input",
        value=st.session_state.get("query_input", DEMO_PRESETS["Easy factual"]),
        height=90,
    )

    budget_enabled = st.checkbox("Enable strict budget constraints", value=False)
    b_col1, b_col2 = st.columns(2)
    max_cost: float | None = None
    max_lat: float | None = None
    if budget_enabled:
        max_cost = b_col1.number_input(
            "Max cost per query (USD)",
            min_value=0.00005,
            max_value=0.10,
            value=float(config.budget_defaults.max_cost_usd),
            step=0.0002,
            format="%.5f",
        )
        max_lat = b_col2.number_input(
            "Max latency (ms)",
            min_value=100.0,
            max_value=60000.0,
            value=float(config.budget_defaults.max_latency_ms),
            step=250.0,
        )

    can_run_keys, key_msg, key_level = check_api_key_status(config)
    used = int(st.session_state.get("session_queries_used", 0))
    within_quota, remaining = enforce_session_limit(used, config.storage.session_query_limit)

    if st.button("Run NeuroRoute", type="primary", disabled=not query.strip()):
        if not can_run_keys:
            st.error(key_msg or "API key is missing.")
            return
        if not within_quota:
            st.error(
                f"Per-session query limit reached ({config.storage.session_query_limit} queries). "
                "Start a new session or raise NEUROROUTE_SESSION_QUERY_LIMIT."
            )
            return

        with st.spinner("Routing and executing pathway..."):
            try:
                result = pipeline.run(
                    query.strip(),
                    max_cost_usd=max_cost,
                    max_latency_ms=max_lat,
                )
            except Exception as exc:
                st.error(f"Execution failed: {exc}")
                return

        st.session_state["session_queries_used"] = used + 1
        st.session_state["last_result"] = result
        st.session_state["last_budget"] = (max_cost, max_lat)

    result: PipelineResult | None = st.session_state.get("last_result")
    if result is None:
        return

    b_cost, b_lat = st.session_state.get("last_budget", (None, None))
    st.info(format_budget_tradeoff_message(result, b_cost, b_lat))

    if result.low_confidence:
        st.warning("Low confidence flag set: answer remained below acceptance threshold after escalation.")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Query Type", result.query_type)
    m2.metric("Final Graph", result.final_graph, delta=f"init: {result.chosen_graph}")
    m3.metric("Confidence", f"{result.confidence:.2f}", delta=f"thr {config.confidence.acceptance_threshold:.2f}")
    m4.metric("Total Cost", f"${result.total_cost_usd:.6f}")
    m5.metric("Latency / Esc", f"{result.total_latency_ms:.0f} ms", delta=f"{result.escalations} esc")

    st.markdown("### Final Answer")
    st.write(result.answer)

    # Drawn execution graph
    try:
        tpl = planner.get_template(result.final_graph)
        fig = build_execution_graph_figure(tpl, result.trace.get("steps", []))
        st.pyplot(fig)
        plt.close(fig)
    except KeyError:
        st.caption(f"Pathway `{result.final_graph}` (served via cache or custom graph).")

    # Step-by-step trace display
    st.markdown("### Execution Trace")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Signals**")
        st.json(result.trace.get("signals", {}))
    with c2:
        st.markdown("**Router Decision**")
        st.json(result.trace.get("router", {}))

    rejected = result.trace.get("rejected_graphs", [])
    if rejected:
        st.markdown("**Rejected Candidate Graphs**")
        st.dataframe(rejected, use_container_width=True)

    st.markdown("**Execution Steps**")
    st.dataframe(result.trace.get("steps", []), use_container_width=True)

    with st.expander("Full Machine-Readable Trace (TRD Sec 5)"):
        st.json(result.trace)


def _render_benchmark_view(results_dir: Path = Path("eval/results")) -> None:
    st.subheader("Benchmark Results")
    artifacts = load_benchmark_artifacts(results_dir)
    if not artifacts["available"]:
        st.info(
            "No saved benchmark results found in `eval/results/`. Run `python -m eval.harness` "
            "(or `python -m eval.harness --use-mock` for offline verification) to populate this view."
        )
        return

    summary = artifacts["summary"]
    st.caption(
        f"Mode: `{summary.get('mode')}` | Seed: `{summary.get('seed')}` | "
        f"Splits: `{summary.get('split_sizes')}`"
    )
    if summary.get("placeholder_prices"):
        st.warning(
            "Pricing entries in `config.yaml` are still marked `needs_manual_update: true`. "
            "Update them from provider pricing pages before reporting live cost savings."
        )

    st.markdown("### System Comparison Table")
    st.dataframe(summary.get("results", []), use_container_width=True)

    be = summary.get("break_even_hard_share")
    if be is not None:
        st.success(f"Measured traffic-mix break-even vs `always_full_stack`: **{be * 100:.1f}% hard queries**.")
    else:
        st.caption("Break-even point was not crossed across the evaluated 5%–85% hard-traffic sweep.")

    plots: dict[str, Path] = artifacts["plots"]
    import inspect

    _img_params = inspect.signature(st.image).parameters
    _img_kwargs = (
        {"use_container_width": True}
        if "use_container_width" in _img_params
        else {"use_column_width": True}
    )

    col1, col2 = st.columns(2)
    if "pareto" in plots:
        col1.image(str(plots["pareto"]), caption="Cost vs Accuracy Pareto Curve", **_img_kwargs)
    if "breakeven" in plots:
        col2.image(str(plots["breakeven"]), caption="Traffic-Mix Sensitivity & Break-Even", **_img_kwargs)

    col3, col4 = st.columns(2)
    if "reliability" in plots:
        col3.image(str(plots["reliability"]), caption="Calibration Reliability Plot", **_img_kwargs)
    if "ablation" in plots:
        col4.image(str(plots["ablation"]), caption="Ablation Study Comparison", **_img_kwargs)

    ablations = artifacts["ablations"]
    if ablations:
        st.markdown("### Ablation Results")
        st.dataframe(ablations, use_container_width=True)


def _render_route_distribution_view(tracker: Tracker, results_dir: Path = Path("eval/results")) -> None:
    st.subheader("Route Distribution")
    source = st.radio(
        "Source",
        options=("Live SQLite Tracker", "Saved Benchmark (NeuroRoute)"),
        horizontal=True,
    )

    traces: list[dict[str, Any]] = []
    if source == "Live SQLite Tracker":
        traces = tracker.get_recent_traces(limit=500)
    else:
        artifacts = load_benchmark_artifacts(results_dir)
        if artifacts["available"]:
            for row in artifacts["per_query_rows"]:
                if row.get("system") == "neuroroute":
                    traces.append(
                        {
                            "chosen_graph": row.get("chosen_graph", "unknown"),
                            "final": {
                                "final_graph": row.get("final_graph", "unknown"),
                                "total_cost": float(row.get("cost_usd") or 0.0),
                                "total_ms": float(row.get("latency_ms") or 0.0),
                                "escalations": int(row.get("escalations") or 0),
                            },
                        }
                    )

    if not traces:
        st.info("No queries logged for the selected source yet.")
        return

    dist_rows = compute_route_distribution(traces)
    st.dataframe(dist_rows, use_container_width=True)
    fig = plot_route_distribution(dist_rows)
    st.pyplot(fig)
    plt.close(fig)


def main() -> None:
    """Streamlit application entrypoint."""
    st.set_page_config(page_title="NeuroRoute Dashboard", layout="wide")
    st.title("NeuroRoute: Adaptive AI Inference Engine")

    cfg = load_config()
    _, pipeline, tracker, planner = _load_pipeline_resources(
        cfg.storage.db_path,
        cfg.use_mock,
        cfg.groq_api_key,
        cfg.gemini_api_key,
    )

    with st.sidebar:
        st.header("System Status")
        _, msg, level = check_api_key_status(cfg)
        if msg:
            getattr(st, level)(msg)

        if cfg.has_placeholder_prices():
            st.warning("Placeholder pricing active in `config.yaml` (`needs_manual_update: true`).")

        used = int(st.session_state.get("session_queries_used", 0))
        limit = cfg.storage.session_query_limit
        st.metric("Session Queries", f"{used} / {limit}")
        st.progress(min(1.0, used / max(1, limit)))

    tab_live, tab_bench, tab_routes = st.tabs(
        ["Live Query", "Benchmarks", "Route Distribution"]
    )
    with tab_live:
        _render_live_query_view(cfg, pipeline, planner)
    with tab_bench:
        _render_benchmark_view()
    with tab_routes:
        _render_route_distribution_view(tracker)


if __name__ == "__main__":
    main()
