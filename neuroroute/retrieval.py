"""Document chunking, local CPU embeddings, and numpy cosine vector store."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

if TYPE_CHECKING:
    from neuroroute.config import NeuroRouteConfig


class Embedder(Protocol):
    """Protocol for text embedding providers."""

    def embed(self, texts: list[str]) -> np.ndarray:
        """Encode a list of strings into a 2-D float32 numpy array."""


@dataclass(frozen=True)
class DocumentChunk:
    """Single indexed passage chunk."""

    chunk_id: str
    doc_id: str
    title: str
    text: str


@dataclass(frozen=True)
class RetrievedPassage:
    """Search hit returned by the vector store."""

    chunk_id: str
    doc_id: str
    title: str
    text: str
    score: float


class SentenceTransformerEmbedder:
    """Lazy-loaded local CPU sentence-transformers embedder."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        *,
        local_files_only: bool = True,
    ) -> None:
        self._model_name = model_name
        self._local_files_only = local_files_only
        self._model: Any = None

    @property
    def is_loaded(self) -> bool:
        """Return True if the underlying SentenceTransformer model is already loaded."""
        return self._model is not None

    def warmup(self) -> float:
        """Load the embedding model and run a dummy encode to exclude first-query overhead."""
        if self._model is not None:
            return 0.0
        started = time.perf_counter()
        model = self._get_model()
        model.encode(
            ["warmup"],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        # Run a second dummy encode through self.embed() so tokenizer and buffer warmup are complete.
        self.embed(["Calculate 15 * 12 dummy warmup encode"])
        return round((time.perf_counter() - started) * 1000.0, 2)

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(
                self._model_name,
                device="cpu",
                local_files_only=self._local_files_only,
            )
        return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalized float32 embeddings for input texts."""
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        model = self._get_model()
        vectors = model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize each row of a 2-D numpy array safely."""
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return arr / norms


def chunk_text(
    text: str,
    *,
    chunk_size_words: int = 120,
    overlap_words: int = 25,
) -> list[str]:
    """Split text into overlapping word chunks."""
    words = re.findall(r"\S+", text.strip())
    if not words:
        return []
    if chunk_size_words <= 0:
        raise ValueError("chunk_size_words must be positive")
    if overlap_words < 0 or overlap_words >= chunk_size_words:
        raise ValueError("overlap_words must be >= 0 and < chunk_size_words")
    step = chunk_size_words - overlap_words
    chunks: list[str] = []
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size_words]
        chunks.append(" ".join(window))
        if start + chunk_size_words >= len(words):
            break
    return chunks


class VectorStore:
    """Plain numpy cosine-similarity vector store for document passages."""

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder
        self._chunks: list[DocumentChunk] = []
        self._embeddings: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self._chunks)

    def add_documents(
        self,
        documents: list[dict[str, str]],
        *,
        chunk_size_words: int = 120,
        overlap_words: int = 25,
    ) -> int:
        """Chunk, embed, and index documents with 'doc_id', 'title', and 'text'."""
        new_chunks: list[DocumentChunk] = []
        for idx, doc in enumerate(documents):
            doc_id = str(doc.get("doc_id", f"doc_{idx}"))
            title = str(doc.get("title", doc_id))
            text = str(doc.get("text", "")).strip()
            for part_idx, chunk_str in enumerate(
                chunk_text(text, chunk_size_words=chunk_size_words, overlap_words=overlap_words)
            ):
                new_chunks.append(
                    DocumentChunk(
                        chunk_id=f"{doc_id}::c{part_idx}",
                        doc_id=doc_id,
                        title=title,
                        text=chunk_str,
                    )
                )

        if not new_chunks:
            return 0

        new_vecs = normalize_rows(self._embedder.embed([c.text for c in new_chunks]))
        self._chunks.extend(new_chunks)
        if self._embeddings is None:
            self._embeddings = new_vecs
        else:
            self._embeddings = np.vstack([self._embeddings, new_vecs])
        return len(new_chunks)

    def add_folder(
        self,
        folder: str | Path,
        *,
        extensions: tuple[str, ...] = (".txt", ".md"),
        chunk_size_words: int = 120,
        overlap_words: int = 25,
    ) -> int:
        """Load text documents from a folder, chunk with overlap, and index them."""
        docs = load_documents_from_folder(folder, extensions=extensions)
        return self.add_documents(
            docs,
            chunk_size_words=chunk_size_words,
            overlap_words=overlap_words,
        )

    @classmethod
    def from_config(
        cls,
        config: NeuroRouteConfig,
        *,
        embedder: Embedder | None = None,
    ) -> VectorStore:
        """Instantiate an empty VectorStore configured from NeuroRouteConfig."""
        resolved_embedder = embedder or SentenceTransformerEmbedder(
            model_name=config.embeddings.model_name,
            local_files_only=config.embeddings.local_files_only,
        )
        return cls(resolved_embedder)

    def search(
        self,
        query: str,
        *,
        top_k: int = 3,
        query_embedding: np.ndarray | None = None,
    ) -> list[RetrievedPassage]:
        """Return top-k passages ordered by descending cosine similarity."""
        if not self._chunks or self._embeddings is None or top_k <= 0:
            return []
        q_vec = (
            normalize_rows(query_embedding)[0]
            if query_embedding is not None
            else normalize_rows(self._embedder.embed([query]))[0]
        )
        scores = self._embeddings @ q_vec
        k = min(top_k, len(self._chunks))
        top_indices = np.argsort(scores)[::-1][:k]
        return [
            RetrievedPassage(
                chunk_id=self._chunks[i].chunk_id,
                doc_id=self._chunks[i].doc_id,
                title=self._chunks[i].title,
                text=self._chunks[i].text,
                score=round(float(scores[i]), 4),
            )
            for i in top_indices
        ]

    def top_similarity(
        self,
        query: str,
        *,
        query_embedding: np.ndarray | None = None,
    ) -> float:
        """Return highest cosine similarity between query and any indexed chunk."""
        hits = self.search(query, top_k=1, query_embedding=query_embedding)
        return max(0.0, hits[0].score) if hits else 0.0

    def save(self, directory: str | Path) -> None:
        """Save chunks and embeddings to disk."""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "chunks.json").open("w", encoding="utf-8") as handle:
            json.dump([asdict(c) for c in self._chunks], handle, indent=2)
        if self._embeddings is not None:
            np.save(out_dir / "embeddings.npy", self._embeddings)

    @classmethod
    def load(cls, directory: str | Path, embedder: Embedder) -> VectorStore:
        """Load a previously saved VectorStore from disk."""
        in_dir = Path(directory)
        store = cls(embedder)
        chunks_file = in_dir / "chunks.json"
        emb_file = in_dir / "embeddings.npy"
        if chunks_file.exists():
            raw = json.loads(chunks_file.read_text(encoding="utf-8"))
            store._chunks = [DocumentChunk(**item) for item in raw]
        if emb_file.exists():
            store._embeddings = np.load(emb_file)
        return store


def _extract_title(path: Path, text: str) -> str:
    """Use first markdown heading as title if present, otherwise file stem."""
    if path.suffix.lower() == ".md":
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                heading = stripped.lstrip("#").strip()
                if heading:
                    return heading
    return path.stem


def load_documents_from_folder(
    folder: str | Path,
    *,
    extensions: tuple[str, ...] = (".txt", ".md"),
) -> list[dict[str, str]]:
    """Load non-empty text files recursively from a folder into document dicts."""
    root = Path(folder)
    if not root.exists():
        raise FileNotFoundError(f"Document folder does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Expected a directory path: {root}")

    allowed = {ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in extensions}
    documents: list[dict[str, str]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in allowed:
            continue
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        rel_id = path.relative_to(root).with_suffix("").as_posix()
        documents.append(
            {
                "doc_id": rel_id,
                "title": _extract_title(path, text),
                "text": text,
            }
        )
    return documents


def extract_squad_passages(
    payload: Any,
    *,
    max_passages: int | None = None,
) -> list[dict[str, str]]:
    """Extract deduplicated passages from SQuAD JSON or HuggingFace squad rows."""
    raw_entries: list[tuple[str, str]] = []
    if isinstance(payload, dict) and isinstance(payload.get("data"), list):
        for article in payload["data"]:
            if not isinstance(article, dict):
                continue
            title = str(article.get("title", "SQuAD Passage")).strip() or "SQuAD Passage"
            for para in article.get("paragraphs", []):
                if isinstance(para, dict) and para.get("context"):
                    raw_entries.append((title, str(para["context"]).strip()))
    elif isinstance(payload, list):
        for item in payload:
            if not isinstance(item, dict):
                continue
            context = item.get("context") or item.get("text")
            if context:
                title = str(item.get("title", "SQuAD Passage")).strip() or "SQuAD Passage"
                raw_entries.append((title, str(context).strip()))
    else:
        raise ValueError("Unsupported SQuAD payload structure")

    seen_contexts: set[str] = set()
    passages: list[dict[str, str]] = []
    for title, context in raw_entries:
        if not context or context in seen_contexts:
            continue
        seen_contexts.add(context)
        passages.append(
            {
                "doc_id": f"squad_{len(passages):04d}",
                "title": title,
                "text": context,
            }
        )
        if max_passages is not None and len(passages) >= max_passages:
            break
    return passages


def build_index(
    documents: list[dict[str, str]],
    *,
    embedder: Embedder | None = None,
    output_dir: str | Path | None = None,
    chunk_size_words: int = 120,
    overlap_words: int = 25,
) -> VectorStore:
    """Chunk, embed, and index documents, optionally persisting to disk."""
    store = VectorStore(embedder or SentenceTransformerEmbedder())
    store.add_documents(
        documents,
        chunk_size_words=chunk_size_words,
        overlap_words=overlap_words,
    )
    if output_dir is not None:
        store.save(output_dir)
    return store


def load_corpus_from_json(path: str | Path) -> list[dict[str, str]]:
    """Load document dicts from a JSON file if present."""
    file_path = Path(path)
    if not file_path.exists():
        return []
    raw = json.loads(file_path.read_text(encoding="utf-8"))
    return [item for item in raw if isinstance(item, dict) and item.get("text")]
