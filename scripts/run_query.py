"""Run a single query through the NeuroRoute pipeline from the command line."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for single-query inference."""
    parser = argparse.ArgumentParser(description="Run a single query through NeuroRoute.")
    parser.add_argument("query", help="Input query text.")
    parser.add_argument("--use-mock", action="store_true", help="Use deterministic offline MockLLMClient.")
    parser.add_argument("--max-cost", type=float, default=None, help="Optional max cost budget (USD).")
    parser.add_argument("--max-latency", type=float, default=None, help="Optional max latency budget (ms).")
    parser.add_argument("--no-cache", action="store_true", help="Disable semantic cache lookup.")
    parser.add_argument("--json", action="store_true", help="Print full TRD Section 5 trace JSON.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute one query and print route, answer, cost, latency, and optional trace."""
    args = parse_args(argv)
    cfg = load_config()
    if args.use_mock:
        cfg = replace(cfg, use_mock=True)

    embedder = SentenceTransformerEmbedder(
        model_name=cfg.embeddings.model_name,
        local_files_only=cfg.embeddings.local_files_only,
    )
    index_dir = Path("data/squad_index")
    store: VectorStore | None = None
    if (index_dir / "chunks.json").exists() and (index_dir / "embeddings.npy").exists():
        store = VectorStore.load(index_dir, embedder)

    pipeline = NeuroRoutePipeline.from_config(cfg, vector_store=store, embedder=embedder)
    res = pipeline.run(
        args.query,
        max_cost_usd=args.max_cost,
        max_latency_ms=args.max_latency,
        use_cache=not args.no_cache,
    )

    if args.json:
        print(json.dumps({"answer": res.answer, "trace": res.trace}, indent=2))
        return 0

    print(f"Query Type : {res.query_type}")
    print(f"Pathway    : {res.chosen_graph} -> {res.final_graph} (escalations={res.escalations})")
    print(f"Confidence : {res.confidence:.4f} (low_confidence={res.low_confidence})")
    print(f"Cost / Time: ${res.total_cost_usd:.6f} | {res.total_latency_ms:.1f} ms")
    print(f"Answer     : {res.answer}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
