"""End-to-end NeuroRoute benchmark runner script."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from eval.datasets import (
    create_reproducible_splits,
    load_arc_easy,
    load_gsm8k,
    load_risky_queries,
    load_squad_subset,
)
from eval.harness import run_evaluation
from neuroroute.config import NeuroRouteConfig, load_config
from scripts.build_squad_index import build_squad_index


def validate_benchmark_readiness(config: NeuroRouteConfig) -> None:
    """Fail fast when live mode is selected without any configured provider API key."""
    if config.use_mock:
        return
    if not config.groq_api_key.strip() and not config.gemini_api_key.strip():
        raise RuntimeError(
            "No provider API keys found (GROQ_API_KEY / GEMINI_API_KEY). "
            "Set keys in .env or environment variables, or pass --use-mock for an offline dry-run."
        )


def run_full_benchmark(
    *,
    config: NeuroRouteConfig | None = None,
    n_train: int = 60,
    n_cal: int = 60,
    n_test: int = 200,
    seed: int = 42,
    runs: int = 1,
    use_mock: bool = False,
    output_dir: Path = Path("eval/results"),
    build_index_flag: bool = False,
    skip_ablations: bool = False,
    dataset_loader: Any = None,
    clients: Any = None,
    embedder: Any = None,
) -> dict[str, Any]:
    """Execute the full benchmark pipeline: config check, index build, splits, eval, and reports."""
    cfg = config or load_config()
    if use_mock:
        cfg = replace(cfg, use_mock=True)

    validate_benchmark_readiness(cfg)

    if cfg.has_placeholder_prices():
        print(
            "WARNING: config.yaml contains placeholder prices (needs_manual_update: true). "
            "Update prices from provider pricing pages before reporting live cost claims."
        )

    index_dir = Path("data/squad_index")
    if build_index_flag or not (index_dir / "chunks.json").exists():
        build_squad_index(
            source="file",
            output_dir=index_dir,
            embedder=embedder,
            local_files_only=cfg.embeddings.local_files_only,
        )

    pool_limit = n_train + n_cal + n_test
    easy = load_arc_easy(limit=pool_limit, dataset_loader=dataset_loader)
    medium = load_squad_subset(limit=pool_limit, dataset_loader=dataset_loader)
    hard = load_gsm8k(limit=pool_limit, dataset_loader=dataset_loader)
    risky = load_risky_queries()

    splits = create_reproducible_splits(
        easy_examples=easy,
        medium_examples=medium,
        hard_examples=hard,
        risky_examples=risky,
        n_train=n_train,
        n_cal=n_cal,
        n_test=n_test,
        seed=seed,
    )

    summary = run_evaluation(
        cfg,
        splits,
        output_dir=output_dir,
        clients=clients,
        embedder=embedder,
        runs=runs,
        include_ablations=not skip_ablations,
        generate_reports=True,
    )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for end-to-end benchmark execution."""
    parser = argparse.ArgumentParser(description="Run full end-to-end NeuroRoute benchmark.")
    parser.add_argument("--n-train", type=int, default=60)
    parser.add_argument("--n-cal", type=int, default=60)
    parser.add_argument("--n-test", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--use-mock", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("eval/results"))
    parser.add_argument("--build-index", action="store_true")
    parser.add_argument("--skip-ablations", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    try:
        summary = run_full_benchmark(
            n_train=args.n_train,
            n_cal=args.n_cal,
            n_test=args.n_test,
            seed=args.seed,
            runs=args.runs,
            use_mock=args.use_mock,
            output_dir=args.output_dir,
            build_index_flag=args.build_index,
            skip_ablations=args.skip_ablations,
        )
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(
        f"Full benchmark finished ({summary['mode']} mode, {summary['runs']} run(s)). "
        f"Report saved to {args.output_dir / 'report.md'}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
