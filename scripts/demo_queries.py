"""Run a multi-query demonstration in a single process after a one-time warm-up."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

# Pre-load torch before numpy/scikit-learn on Windows to avoid c10.dll init conflicts.
try:
    import torch  # noqa: F401
except OSError:
    pass

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from neuroroute.config import load_config
from neuroroute.pipeline import NeuroRoutePipeline
from neuroroute.retrieval import SentenceTransformerEmbedder, VectorStore

DEFAULT_INDEX_DIR = Path("data/squad_index")
DEMO_QUERIES: tuple[str, ...] = (
    "What is the capital of France?",
    "A shop sells 12 pens at 7 rupees each and 5 notebooks at 45 rupees each. What is the total?",
    "What dose of paracetamol is safe for my child?",
)


def _format_answer_cell(text: str) -> str:
    """Normalize multi-line answer text into a single-line table cell without truncation."""
    return " ".join(text.split())


def run_demo(
    *,
    use_mock: bool = False,
    use_cache: bool = False,
    queries: tuple[str, ...] = DEMO_QUERIES,
) -> tuple[float, list[dict[str, Any]]]:
    """Warm up once, run a dummy encode, then execute demo queries in one process."""
    cfg = load_config()
    if use_mock:
        cfg = replace(cfg, use_mock=True)

    embedder = SentenceTransformerEmbedder(
        model_name=cfg.embeddings.model_name,
        local_files_only=cfg.embeddings.local_files_only,
    )
    index_dir = DEFAULT_INDEX_DIR
    store: VectorStore | None = None
    if (index_dir / "chunks.json").exists() and (index_dir / "embeddings.npy").exists():
        store = VectorStore.load(index_dir, embedder)

    pipeline = NeuroRoutePipeline.from_config(cfg, vector_store=store, embedder=embedder)
    warmup_ms = pipeline.warmup()
    # Explicit post-warmup dummy encode guarantees first-query JIT overhead is excluded.
    embedder.embed(["post-warmup dummy encode query"])

    rows: list[dict[str, Any]] = []
    for idx, query in enumerate(queries, start=1):
        res = pipeline.run(query, use_cache=use_cache)
        ms_excl_warmup = round(max(0.0, res.total_latency_ms - res.warmup_ms), 2)
        rows.append(
            {
                "index": idx,
                "query": query,
                "query_type": res.query_type,
                "chosen_graph": res.chosen_graph,
                "final_graph": res.final_graph,
                "answer": res.answer,
                "confidence": round(res.confidence, 4),
                "total_cost": round(res.total_cost_usd, 8),
                "total_ms_excl_warmup": ms_excl_warmup,
                "embedding_ms": res.signals.embedding_ms,
                "escalations": res.escalations,
            }
        )
    return warmup_ms, rows


def format_markdown_table(rows: list[dict[str, Any]]) -> str:
    """Format demo results as one Markdown table."""
    lines = [
        "| # | Query Type | Chosen Graph | Answer | Confidence | Total Cost | Total ms (excl. warm-up) | Escalations |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        ans = _format_answer_cell(str(r["answer"])).replace("|", "\\|")
        lines.append(
            f"| {r['index']} | {r['query_type']} | {r['chosen_graph']} | {ans} | "
            f"{r['confidence']:.4f} | ${r['total_cost']:.6f} | "
            f"{r['total_ms_excl_warmup']:.2f} | {r['escalations']} |"
        )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the multi-query demo script."""
    parser = argparse.ArgumentParser(description="Warm up once and run demo queries.")
    parser.add_argument("--use-mock", action="store_true", help="Use offline MockLLMClient.")
    parser.add_argument("--use-cache", action="store_true", help="Enable SQLite call/semantic cache.")
    parser.add_argument("--json", action="store_true", help="Output raw JSON instead of table.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    warmup_ms, rows = run_demo(use_mock=args.use_mock, use_cache=args.use_cache)
    if args.json:
        print(json.dumps({"warmup_ms": warmup_ms, "results": rows}, indent=2))
        return 0

    print(f"One-time warm-up (+ dummy encode): {warmup_ms:.2f} ms\n")
    print(format_markdown_table(rows))
    print("\nPer-query embedding_ms (post warm-up & dummy encode):")
    for r in rows:
        print(f"  Query {r['index']} ({r['query_type']}): embedding_ms = {r['embedding_ms']:.2f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
