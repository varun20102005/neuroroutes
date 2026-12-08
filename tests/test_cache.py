"""Unit tests for neuroroute.cache."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from neuroroute.cache import CallCache, SemanticCache, build_call_cache_key


def test_call_cache_roundtrip(tmp_path: Path) -> None:
    cache = CallCache(tmp_path / "cache.db")
    key = build_call_cache_key("groq", "m1", "hi", "", 0.0, 128)
    assert cache.get(key) is None

    cache.put(key, "groq", "m1", "hello", 10, 5, 42.5)
    hit = cache.get(key)
    assert hit is not None
    assert hit.text == "hello"
    assert hit.tokens_in == 10
    assert hit.tokens_out == 5
    assert hit.latency_ms == 42.5
    assert cache.count() == 1


def test_semantic_cache_skips_risky_and_respects_ttl(tmp_path: Path) -> None:
    sem = SemanticCache(tmp_path / "sem.db", similarity_threshold=0.9, ttl_seconds=10)
    vec = np.array([1.0, 0.0, 0.0])

    # Risky query is never stored or retrieved
    stored_risky = sem.put(
        "What dosage of insulin should I take?",
        vec,
        "risky",
        "Consult a doctor",
        0.95,
        {},
        is_risky=True,
    )
    assert stored_risky is False
    assert sem.lookup(vec, is_risky=True) is None

    stored_safe = sem.put(
        "What is the capital of France?",
        vec,
        "simple_factual",
        "Paris",
        0.96,
        {"chosen_graph": "simple_fast"},
        is_risky=False,
    )
    assert stored_safe is True

    # Lookup for a risky flag never reuses cached entry
    assert sem.lookup(vec, is_risky=True) is None

    now = time.time()
    hit = sem.lookup(np.array([0.99, 0.05, 0.0]), is_risky=False, now=now + 1)
    assert hit is not None
    assert hit.answer == "Paris"

    # Expired after TTL
    expired = sem.lookup(vec, is_risky=False, now=now + 100)
    assert expired is None
    assert sem.purge_expired(now=now + 100) == 1


def test_call_cache_persists_to_disk_and_distinguishes_temperature_and_model(tmp_path: Path) -> None:
    db_path = tmp_path / "disk_cache.db"
    writer = CallCache(db_path)
    key = writer.put_for_call(
        provider="groq",
        model="llama-3.1-8b-instant",
        prompt="What is 2+2?",
        text="4",
        tokens_in=8,
        tokens_out=2,
        latency_ms=65.0,
        temperature=0.0,
    )
    assert len(key) == 64

    reader = CallCache(db_path)
    hit = reader.get_for_call("groq", "llama-3.1-8b-instant", "What is 2+2?", temperature=0.0)
    assert hit is not None
    assert hit.text == "4"

    # Changing temperature or model produces a cache miss
    assert reader.get_for_call("groq", "llama-3.1-8b-instant", "What is 2+2?", temperature=0.7) is None
    assert reader.get_for_call("groq", "llama-3.3-70b-versatile", "What is 2+2?", temperature=0.0) is None
