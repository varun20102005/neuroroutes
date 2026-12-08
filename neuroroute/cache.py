"""SQLite-backed deterministic call cache and semantic answer cache."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CachedCall:
    """Cached raw LLM response preserving original token counts and latency."""

    cache_key: str
    provider: str
    model: str
    text: str
    tokens_in: int
    tokens_out: int
    latency_ms: float
    created_at: float


@dataclass(frozen=True)
class SemanticCacheHit:
    """Matched semantic cache entry."""

    query_text: str
    query_type: str
    answer: str
    confidence: float
    similarity: float
    trace: dict[str, Any]


def build_call_cache_key(
    provider: str,
    model: str,
    prompt: str,
    system_prompt: str = "",
    temperature: float = 0.0,
    max_tokens: int = 512,
    json_mode: bool = False,
) -> str:
    """Compute a deterministic SHA-256 cache key for an LLM request."""
    payload = json.dumps(
        {
            "provider": provider,
            "model": model,
            "system_prompt": system_prompt,
            "prompt": prompt,
            "temperature": round(temperature, 4),
            "max_tokens": max_tokens,
            "json_mode": json_mode,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two 1-D numpy vectors."""
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


class CallCache:
    """Persistent SQLite cache for raw provider LLM calls."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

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
                CREATE TABLE IF NOT EXISTS call_cache (
                    cache_key TEXT PRIMARY KEY,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    text TEXT NOT NULL,
                    tokens_in INTEGER NOT NULL,
                    tokens_out INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    def get(self, cache_key: str) -> CachedCall | None:
        """Return cached call by key if present."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM call_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        return CachedCall(
            cache_key=row["cache_key"],
            provider=row["provider"],
            model=row["model"],
            text=row["text"],
            tokens_in=int(row["tokens_in"]),
            tokens_out=int(row["tokens_out"]),
            latency_ms=float(row["latency_ms"]),
            created_at=float(row["created_at"]),
        )

    def put(
        self,
        cache_key: str,
        provider: str,
        model: str,
        text: str,
        tokens_in: int,
        tokens_out: int,
        latency_ms: float,
    ) -> None:
        """Insert or replace a cached call entry."""
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO call_cache
                (cache_key, provider, model, text, tokens_in, tokens_out, latency_ms, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (cache_key, provider, model, text, tokens_in, tokens_out, latency_ms, now),
            )
            conn.commit()

    def count(self) -> int:
        """Return total number of cached LLM calls."""
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM call_cache").fetchone()
        return int(row["cnt"]) if row else 0

    def get_for_call(
        self,
        provider: str,
        model: str,
        prompt: str,
        temperature: float = 0.0,
        *,
        system_prompt: str = "",
        max_tokens: int = 512,
        json_mode: bool = False,
    ) -> CachedCall | None:
        """Look up a cached entry directly by request parameters."""
        key = build_call_cache_key(
            provider=provider,
            model=model,
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )
        return self.get(key)

    def put_for_call(
        self,
        provider: str,
        model: str,
        prompt: str,
        text: str,
        tokens_in: int,
        tokens_out: int,
        latency_ms: float,
        temperature: float = 0.0,
        *,
        system_prompt: str = "",
        max_tokens: int = 512,
        json_mode: bool = False,
    ) -> str:
        """Store a response keyed by request hash and return the cache key."""
        key = build_call_cache_key(
            provider=provider,
            model=model,
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )
        self.put(
            cache_key=key,
            provider=provider,
            model=model,
            text=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=latency_ms,
        )
        return key


class SemanticCache:
    """Embedding-similarity cache with expiry and strict risky-query exclusion."""

    def __init__(
        self,
        db_path: str | Path,
        similarity_threshold: float = 0.92,
        ttl_seconds: int = 3600,
    ) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._similarity_threshold = similarity_threshold
        self._ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._init_schema()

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
                CREATE TABLE IF NOT EXISTS semantic_cache (
                    query_hash TEXT PRIMARY KEY,
                    query_text TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    query_type TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    trace_json TEXT NOT NULL,
                    is_risky INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    ttl_seconds INTEGER NOT NULL
                )
                """
            )
            conn.commit()

    def put(
        self,
        query_text: str,
        embedding: np.ndarray,
        query_type: str,
        answer: str,
        confidence: float,
        trace: dict[str, Any],
        *,
        is_risky: bool,
        ttl_seconds: int | None = None,
    ) -> bool:
        """Store a validated answer unless the query is risky."""
        if is_risky:
            return False
        query_hash = hashlib.sha256(query_text.strip().lower().encode("utf-8")).hexdigest()
        emb_json = json.dumps(np.asarray(embedding, dtype=float).tolist())
        ttl = ttl_seconds if ttl_seconds is not None else self._ttl_seconds
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO semantic_cache
                (query_hash, query_text, embedding_json, query_type, answer,
                 confidence, trace_json, is_risky, created_at, ttl_seconds)
                VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    query_hash,
                    query_text,
                    emb_json,
                    query_type,
                    answer,
                    float(confidence),
                    json.dumps(trace),
                    time.time(),
                    int(ttl),
                ),
            )
            conn.commit()
        return True

    def lookup(
        self,
        embedding: np.ndarray,
        *,
        is_risky: bool,
        now: float | None = None,
    ) -> SemanticCacheHit | None:
        """Find best unexpired semantic match; always returns None for risky queries."""
        if is_risky:
            return None
        current_time = now if now is not None else time.time()
        query_vec = np.asarray(embedding, dtype=float)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM semantic_cache WHERE is_risky = 0"
            ).fetchall()

        best_hit: SemanticCacheHit | None = None
        best_sim = -1.0
        for row in rows:
            age = current_time - float(row["created_at"])
            if age > float(row["ttl_seconds"]):
                continue
            cand_vec = np.asarray(json.loads(row["embedding_json"]), dtype=float)
            if cand_vec.shape != query_vec.shape:
                continue
            sim = _cosine_similarity(query_vec, cand_vec)
            if sim >= self._similarity_threshold and sim > best_sim:
                best_sim = sim
                best_hit = SemanticCacheHit(
                    query_text=row["query_text"],
                    query_type=row["query_type"],
                    answer=row["answer"],
                    confidence=float(row["confidence"]),
                    similarity=round(sim, 4),
                    trace=json.loads(row["trace_json"]),
                )
        return best_hit

    def purge_expired(self, now: float | None = None) -> int:
        """Delete expired cache entries and return count removed."""
        current_time = now if now is not None else time.time()
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM semantic_cache WHERE (? - created_at) > ttl_seconds",
                (current_time,),
            )
            conn.commit()
            return int(cursor.rowcount or 0)
