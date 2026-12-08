"""Build and persist a vector index from passages of a SQuAD-style evaluation subset."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from neuroroute.config import load_config
from neuroroute.retrieval import (
    Embedder,
    SentenceTransformerEmbedder,
    VectorStore,
    build_index,
    extract_squad_passages,
)

DEFAULT_SAMPLE_PATH = Path("data/squad_sample.json")
DEFAULT_INDEX_DIR = Path("data/squad_index")
DEFAULT_CORPUS_OUT = Path("data/corpus.json")


def _load_from_hf(split: str, limit: int | None) -> list[dict[str, str]]:
    """Load SQuAD validation rows via HuggingFace datasets."""
    from datasets import load_dataset

    slice_expr = f"{split}[:{limit * 5}]" if limit is not None else split
    dataset = load_dataset("rajpurkar/squad", split=slice_expr)
    rows = [dict(row) for row in dataset]
    return extract_squad_passages(rows, max_passages=limit)


def load_squad_passages(
    *,
    source: str = "auto",
    input_path: Path | None = None,
    split: str = "validation",
    limit: int | None = 100,
    hf_loader: Callable[[str, int | None], list[dict[str, str]]] = _load_from_hf,
) -> list[dict[str, str]]:
    """Load deduplicated SQuAD passages from JSON file or HuggingFace datasets."""
    if source == "file" or (source == "auto" and input_path is not None):
        target = input_path or DEFAULT_SAMPLE_PATH
        payload = json.loads(target.read_text(encoding="utf-8"))
        return extract_squad_passages(payload, max_passages=limit)

    if source == "hf":
        return hf_loader(split, limit)

    # source == "auto" without explicit input_path: try HuggingFace, fall back to sample JSON.
    try:
        passages = hf_loader(split, limit)
        if passages:
            return passages
    except Exception:
        pass

    if DEFAULT_SAMPLE_PATH.exists():
        payload = json.loads(DEFAULT_SAMPLE_PATH.read_text(encoding="utf-8"))
        return extract_squad_passages(payload, max_passages=limit)
    raise FileNotFoundError(
        "Unable to load SQuAD from HuggingFace and fallback file data/squad_sample.json is missing."
    )


def build_squad_index(
    *,
    source: str = "auto",
    input_path: Path | None = None,
    output_dir: Path = DEFAULT_INDEX_DIR,
    corpus_out: Path | None = DEFAULT_CORPUS_OUT,
    split: str = "validation",
    limit: int | None = 100,
    chunk_size_words: int = 120,
    overlap_words: int = 25,
    embedder: Embedder | None = None,
    local_files_only: bool = True,
    hf_loader: Callable[[str, int | None], list[dict[str, str]]] = _load_from_hf,
) -> tuple[VectorStore, list[dict[str, str]]]:
    """Extract SQuAD passages, save corpus JSON, and write chunk/embedding index."""
    passages = load_squad_passages(
        source=source,
        input_path=input_path,
        split=split,
        limit=limit,
        hf_loader=hf_loader,
    )
    if corpus_out is not None:
        corpus_out.parent.mkdir(parents=True, exist_ok=True)
        corpus_out.write_text(json.dumps(passages, indent=2), encoding="utf-8")

    active_embedder = embedder or SentenceTransformerEmbedder(local_files_only=local_files_only)
    store = build_index(
        passages,
        embedder=active_embedder,
        output_dir=output_dir,
        chunk_size_words=chunk_size_words,
        overlap_words=overlap_words,
    )
    return store, passages


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for building the SQuAD passage index."""
    parser = argparse.ArgumentParser(description="Build NeuroRoute index from SQuAD passages.")
    parser.add_argument("--source", choices=("auto", "file", "hf"), default="auto")
    parser.add_argument("--input", type=Path, default=None, help="Path to SQuAD JSON file.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--corpus-out", type=Path, default=DEFAULT_CORPUS_OUT)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--overlap", type=int, default=None)
    parser.add_argument("--allow-download", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    cfg = load_config(load_env=False)
    chunk_size = args.chunk_size or cfg.embeddings.chunk_size_words
    overlap = args.overlap if args.overlap is not None else cfg.embeddings.chunk_overlap_words
    local_only = False if args.allow_download else cfg.embeddings.local_files_only

    store, passages = build_squad_index(
        source=args.source,
        input_path=args.input,
        output_dir=args.output_dir,
        corpus_out=args.corpus_out,
        split=args.split,
        limit=args.limit,
        chunk_size_words=chunk_size,
        overlap_words=overlap,
        local_files_only=local_only,
    )
    print(
        f"Indexed {len(passages)} SQuAD passages into {len(store)} chunks at {args.output_dir} "
        f"(corpus saved to {args.corpus_out})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
