"""Generate Markdown benchmark tables and matplotlib charts from eval/results/."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from neuroroute.calibration import plot_reliability_diagram


def _fmt_num(val: Any, suffix: str = "", decimals: int = 3) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, int):
        return f"{val}{suffix}"
    return f"{float(val):.{decimals}f}{suffix}"


def format_results_markdown(
    summary: dict[str, Any],
    ablations: dict[str, Any] | None = None,
) -> str:
    """Render Markdown results table, ablations table, and honest notes from saved JSON."""
    lines: list[str] = [
        "# NeuroRoute Benchmark Report",
        "",
        f"- **Mode:** `{summary.get('mode', 'unknown')}`",
        f"- **Single-provider fallback:** `{summary.get('single_provider_mode', True)}`",
        f"- **Seed / Runs:** `{summary.get('seed')}` / `{summary.get('runs')}`",
        f"- **Split sizes:** `{summary.get('split_sizes')}`",
    ]
    if summary.get("placeholder_prices"):
        lines.append(
            "- **Pricing notice:** `config.yaml` uses placeholder prices (`needs_manual_update: true`); update from provider pricing pages before reporting live cost claims."
        )

    lines.extend(
        [
            "",
            "## Main System Comparison",
            "",
            "| System | Accuracy | Cost / 1k ($) | p50 (ms) | p95 (ms) | Escalation Rate | Router Overhead | ECE | Risk Catch | Failures |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in summary.get("results", []):
        lines.append(
            "| {system} | {acc} | {cost} | {p50} | {p95} | {esc} | {rtr} | {ece} | {risk} | {fail} |".format(
                system=row["system"],
                acc=_fmt_num(row.get("accuracy"), decimals=3),
                cost=_fmt_num(row.get("cost_per_1000_queries"), decimals=4),
                p50=_fmt_num(row.get("p50_latency_ms"), decimals=1),
                p95=_fmt_num(row.get("p95_latency_ms"), decimals=1),
                esc=_fmt_num(row.get("escalation_rate"), decimals=3),
                rtr=_fmt_num(row.get("router_overhead_share"), decimals=3),
                ece=_fmt_num(row.get("calibration_error"), decimals=3),
                risk=_fmt_num(row.get("risk_gate_catch_rate"), decimals=3),
                fail=row.get("failure_count", 0),
            )
        )

    be = summary.get("break_even_hard_share")
    lines.extend(["", "## Traffic-Mix Break-Even Analysis", ""])
    if be is not None:
        lines.append(
            f"- Estimated break-even point vs `always_full_stack`: **{be * 100:.1f}% hard traffic**."
        )
    else:
        lines.append(
            "- Break-even point was not crossed across the evaluated 5%–85% hard-traffic sweep."
        )

    if ablations and ablations.get("ablations"):
        lines.extend(
            [
                "",
                "## Ablation Results",
                "",
                "| Variant | Accuracy | Cost / 1k ($) | p50 (ms) | Escalation Rate | Risk Catch | Failures |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in ablations["ablations"]:
            lines.append(
                "| {system} | {acc} | {cost} | {p50} | {esc} | {risk} | {fail} |".format(
                    system=row["system"],
                    acc=_fmt_num(row.get("accuracy"), decimals=3),
                    cost=_fmt_num(row.get("cost_per_1000_queries"), decimals=4),
                    p50=_fmt_num(row.get("p50_latency_ms"), decimals=1),
                    esc=_fmt_num(row.get("escalation_rate"), decimals=3),
                    risk=_fmt_num(row.get("risk_gate_catch_rate"), decimals=3),
                    fail=row.get("failure_count", 0),
                )
            )

    return "\n".join(lines) + "\n"


def plot_pareto_curve(summary: dict[str, Any], out_path: Path) -> Path:
    """Plot cost per 1,000 queries vs accuracy for NeuroRoute threshold sweep and baselines."""
    fig, ax = plt.subplots(figsize=(7.5, 4.8))

    sweep = summary.get("pareto_sweep", [])
    if sweep:
        xs = [float(r["cost_per_1000_queries"]) for r in sweep]
        ys = [float(r["accuracy"]) * 100.0 for r in sweep]
        ax.plot(xs, ys, marker="o", linewidth=2.0, label="NeuroRoute (threshold sweep)")
        for row in sweep:
            ax.annotate(
                f"t={row['threshold']:.2f}",
                (float(row["cost_per_1000_queries"]), float(row["accuracy"]) * 100.0),
                textcoords="offset points",
                xytext=(4, 5),
                fontsize=7.5,
            )

    for row in summary.get("results", []):
        if row["system"] == "neuroroute":
            continue
        ax.scatter(
            float(row["cost_per_1000_queries"]),
            float(row["accuracy"]) * 100.0,
            s=70,
            marker="D",
            label=row["system"],
        )

    ax.set_xlabel("Cost per 1,000 Queries (USD)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Cost vs. Accuracy Pareto Frontier")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_traffic_mix_breakeven(summary: dict[str, Any], out_path: Path) -> Path:
    """Plot NeuroRoute vs always_full_stack cost across traffic difficulty mixes."""
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    sweep = summary.get("traffic_mix_sweep", [])
    if sweep:
        xs = [float(r["hard_share"]) * 100.0 for r in sweep]
        nr_ys = [float(r["neuroroute_cost_per_1000"]) for r in sweep]
        fs_ys = [float(r["full_stack_cost_per_1000"]) for r in sweep]
        ax.plot(xs, nr_ys, marker="o", linewidth=2.0, label="NeuroRoute")
        ax.plot(xs, fs_ys, marker="s", linestyle="--", linewidth=2.0, label="always_full_stack")

        be = summary.get("break_even_hard_share")
        if be is not None:
            ax.axvline(be * 100.0, color="red", linestyle=":", linewidth=1.6, label=f"Break-even ({be * 100:.1f}% hard)")

    ax.set_xlabel("Hard Traffic Share (%)")
    ax.set_ylabel("Cost per 1,000 Queries (USD)")
    ax.set_title("Traffic-Mix Sensitivity & Cost Break-Even")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_ablation_comparison(ablations: dict[str, Any], out_path: Path) -> Path:
    """Plot accuracy across NeuroRoute full system and ablations."""
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    rows = ablations.get("ablations", [])
    if rows:
        names = [r["system"].replace("ablation_", "") for r in rows]
        accs = [float(r["accuracy"]) * 100.0 for r in rows]
        bars = ax.bar(names, accs, color="#3b82f6")
        ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8)
        ax.set_ylim(0, max(105.0, max(accs) + 12.0))
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right", fontsize=8)

    ax.set_ylabel("Accuracy (%)")
    ax.set_title("NeuroRoute Ablation Study")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def generate_all_reports(results_dir: str | Path = "eval/results") -> dict[str, Path]:
    """Read saved JSON results from results_dir and emit Markdown tables and PNG plots."""
    base = Path(results_dir)
    summary_path = base / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    abl_path = base / "ablations.json"
    ablations = json.loads(abl_path.read_text(encoding="utf-8")) if abl_path.exists() else {"ablations": []}

    md = format_results_markdown(summary, ablations)
    table_path = base / "results_table.md"
    report_path = base / "report.md"
    table_path.write_text(md, encoding="utf-8")
    report_path.write_text(md, encoding="utf-8")

    pareto_png = plot_pareto_curve(summary, base / "pareto_cost_vs_accuracy.png")
    breakeven_png = plot_traffic_mix_breakeven(summary, base / "traffic_mix_breakeven.png")
    ablation_png = plot_ablation_comparison(ablations, base / "ablation_comparison.png")

    outputs: dict[str, Path] = {
        "results_table": table_path,
        "report": report_path,
        "pareto_plot": pareto_png,
        "breakeven_plot": breakeven_png,
        "ablation_plot": ablation_png,
    }

    csv_path = base / "per_query_results.csv"
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        nr_rows = [
            r
            for r in rows
            if r.get("system") == "neuroroute"
            and r.get("is_risky") != "True"
            and r.get("failed") != "True"
        ]
        if nr_rows:
            probs = [float(r["confidence"]) for r in nr_rows]
            labels = [1 if r.get("correct") == "True" else 0 for r in nr_rows]
            outputs["reliability_plot"] = plot_reliability_diagram(
                probs,
                labels,
                base / "reliability_diagram.png",
                title="NeuroRoute Test-Set Reliability Diagram",
            )

    return outputs
