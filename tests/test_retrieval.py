"""Unit tests for neuroroute.retrieval and SQuAD index builder."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from neuroroute.retrieval import (
    SentenceTransformerEmbedder,
    VectorStore,
    build_index,
    chunk_text,
    extract_squad_passages,
    load_documents_from_folder,
)
from scripts.build_squad_index import build_squad_index, main


class _KeywordEmbedder:
    """Fast deterministic test embedder based on simple topic buckets."""

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = []
        for text in texts:
            low = text.lower()
            v = [
                1.0 if ("paris" in low or "eiffel" in low or "france" in low) else 0.0,
                1.0 if ("python" in low or "asyncio" in low or "code" in low) else 0.0,
                1.0 if ("glucose" in low or "cell" in low or "mitochondria" in low or "atp" in low) else 0.0,
                1.0 if ("apollo" in low or "moon" in low or "armstrong" in low) else 0.0,
                0.05,
            ]
            vecs.append(v)
        return np.asarray(vecs, dtype=np.float32)


def test_chunk_text_overlap_and_validation() -> None:
    text = " ".join(f"w{i}" for i in range(10))
    chunks = chunk_text(text, chunk_size_words=4, overlap_words=1)
    assert chunks == [
        "w0 w1 w2 w3",
        "w3 w4 w5 w6",
        "w6 w7 w8 w9",
    ]
    assert chunk_text("   ") == []

    with pytest.raises(ValueError):
        chunk_text("hello world", chunk_size_words=0, overlap_words=0)
    with pytest.raises(ValueError):
        chunk_text("hello world", chunk_size_words=4, overlap_words=4)


def test_vector_store_search_and_persistence(tmp_path: Path) -> None:
    embedder = _KeywordEmbedder()
    store = VectorStore(embedder)
    added = store.add_documents(
        [
            {"doc_id": "d1", "title": "Paris", "text": "The Eiffel Tower is in Paris, France."},
            {"doc_id": "d2", "title": "Bio", "text": "Mitochondria produce ATP in the cell."},
        ]
    )
    assert added == 2

    hits = store.search("Where is the Eiffel Tower?", top_k=1)
    assert len(hits) == 1
    assert hits[0].doc_id == "d1"
    assert hits[0].score > 0.9

    save_dir = tmp_path / "vec"
    store.save(save_dir)
    loaded = VectorStore.load(save_dir, embedder)
    assert len(loaded) == 2
    assert loaded.search("Where is the Eiffel Tower?", top_k=1)[0].doc_id == "d1"


def test_load_documents_from_folder_and_top_k_retrieval(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    nested = docs_dir / "science"
    nested.mkdir(parents=True)

    (docs_dir / "paris.txt").write_text(
        "Paris is the capital of France. The Eiffel Tower stands on the Champ de Mars in Paris.",
        encoding="utf-8",
    )
    (nested / "biology.md").write_text(
        "# Cellular Respiration\nMitochondria produce ATP from glucose inside each cell.",
        encoding="utf-8",
    )
    (docs_dir / "empty.txt").write_text("   \n  ", encoding="utf-8")
    (docs_dir / "ignored.csv").write_text("col1,col2\n1,2", encoding="utf-8")

    docs = load_documents_from_folder(docs_dir)
    assert [d["doc_id"] for d in docs] == ["paris", "science/biology"]
    assert docs[1]["title"] == "Cellular Respiration"

    store = VectorStore(_KeywordEmbedder())
    chunk_count = store.add_folder(docs_dir, chunk_size_words=8, overlap_words=2)
    assert chunk_count >= 3

    hits = store.search("How do mitochondria make ATP?", top_k=2)
    assert len(hits) == 2
    assert hits[0].doc_id == "science/biology"
    assert hits[0].score >= hits[1].score

    with pytest.raises(FileNotFoundError):
        load_documents_from_folder(tmp_path / "missing")


def test_extract_squad_passages_and_build_index_script(tmp_path: Path) -> None:
    squad_file = tmp_path / "mini_squad.json"
    squad_file.write_text(
        json.dumps(
            {
                "data": [
                    {
                        "title": "Apollo_11",
                        "paragraphs": [
                            {"context": "Apollo 11 landed Neil Armstrong on the Moon in 1969."},
                            {"context": "Apollo 11 landed Neil Armstrong on the Moon in 1969."},
                        ],
                    },
                    {
                        "title": "Eiffel_Tower",
                        "paragraphs": [
                            {"context": "The Eiffel Tower is in Paris, France."},
                        ],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    payload = json.loads(squad_file.read_text(encoding="utf-8"))
    deduped = extract_squad_passages(payload)
    assert len(deduped) == 2

    flat_deduped = extract_squad_passages(
        [
            {"title": "T1", "context": "Paris is in France."},
            {"title": "T2", "context": "Paris is in France."},
            {"title": "T3", "context": "Python supports asyncio."},
        ],
        max_passages=2,
    )
    assert len(flat_deduped) == 2

    index_dir = tmp_path / "index"
    corpus_out = tmp_path / "corpus.json"
    store, passages = build_squad_index(
        source="file",
        input_path=squad_file,
        output_dir=index_dir,
        corpus_out=corpus_out,
        chunk_size_words=10,
        overlap_words=2,
        embedder=_KeywordEmbedder(),
    )
    assert len(passages) == 2
    assert (index_dir / "chunks.json").exists()
    assert (index_dir / "embeddings.npy").exists()
    assert corpus_out.exists()

    hits = store.search("Who landed on the Moon in Apollo 11?", top_k=1)
    assert hits[0].title == "Apollo_11"


def test_sentence_transformer_embedder_wiring_and_tiny_doc_set(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    calls: list[dict[str, object]] = []

    class _FakeSTModel:
        def __init__(self, model_name: str, *, device: str, local_files_only: bool) -> None:
            calls.append(
                {
                    "model_name": model_name,
                    "device": device,
                    "local_files_only": local_files_only,
                }
            )

        def encode(
            self,
            texts: list[str],
            *,
            convert_to_numpy: bool,
            normalize_embeddings: bool,
            show_progress_bar: bool,
        ) -> np.ndarray:
            return _KeywordEmbedder().embed(texts)

    fake_mod = types.ModuleType("sentence_transformers")
    fake_mod.SentenceTransformer = _FakeSTModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_mod)

    docs_dir = tmp_path / "tiny_docs"
    docs_dir.mkdir()
    (docs_dir / "moon.txt").write_text("Apollo 11 landed humans on the Moon in July 1969.", encoding="utf-8")
    (docs_dir / "paris.txt").write_text("The Eiffel Tower is a lattice tower in Paris, France.", encoding="utf-8")
    (docs_dir / "bio.txt").write_text("Photosynthesis converts sunlight and water into glucose.", encoding="utf-8")

    docs = load_documents_from_folder(docs_dir)
    embedder = SentenceTransformerEmbedder(local_files_only=True)
    assert embedder.embed([]).shape == (0, 384)

    store = build_index(docs, embedder=embedder, chunk_size_words=30, overlap_words=5)
    assert calls == [
        {
            "model_name": "sentence-transformers/all-MiniLM-L6-v2",
            "device": "cpu",
            "local_files_only": True,
        }
    ]

    hits = store.search("Where is the Eiffel Tower located?", top_k=2)
    assert len(hits) == 2
    assert hits[0].doc_id == "paris"
    assert hits[0].score > hits[1].score
