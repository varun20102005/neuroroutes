"""Unit tests for neuroroute.signals."""

from __future__ import annotations

import numpy as np

from neuroroute.config import load_config
from neuroroute.retrieval import VectorStore
from neuroroute.signals import RiskGate, SignalExtractor


class _DummyEmbedder:
    def embed(self, texts: list[str]) -> np.ndarray:
        out = []
        for t in texts:
            low = t.lower()
            out.append(
                [
                    1.0 if "apollo" in low else 0.0,
                    1.0 if "capital" in low else 0.0,
                    0.1,
                ]
            )
        return np.asarray(out, dtype=np.float32)


def test_risk_gate_detects_all_risk_domains_and_allows_safe() -> None:
    gate = RiskGate()
    assert gate.assess("What dosage of ibuprofen should I take?").is_risky is True
    assert "medical" in gate.assess("Can I mix insulin and metformin?").categories
    assert "legal" in gate.assess("Am I liable for breach of contract under NDA?").categories
    assert "financial" in gate.assess("Should I invest my 401k into leveraged crypto?").categories
    assert "irreversible_action" in gate.assess("Should I run drop table users now?").categories

    safe = gate.assess("What is the capital of France?")
    assert safe.is_risky is False
    safe_math = gate.assess("Calculate 15 * 24 + 8.")
    assert safe_math.is_risky is False


def test_signal_extractor_features_and_retrieval_signal() -> None:
    emb = _DummyEmbedder()
    store = VectorStore(emb)
    store.add_documents([{"doc_id": "a1", "title": "Apollo", "text": "Apollo 11 landed in 1969."}])

    extractor = SignalExtractor(emb, vector_store=store, retrieval_signal_threshold=0.5)
    doc_sig = extractor.extract("According to the passage, when did Apollo 11 land?")
    assert doc_sig.needs_retrieval is True
    assert doc_sig.doc_ref_hits >= 1
    assert doc_sig.top_retrieval_similarity > 0.8

    # High similarity alone without an explicit document cue must NOT set needs_retrieval=True
    factual_sig = extractor.extract("What is the capital of France?")
    assert factual_sig.doc_ref_hits == 0
    assert factual_sig.needs_retrieval is False

    math_sig = extractor.extract("Calculate 18 * 14 + 6 step by step.")
    assert math_sig.has_numbers is True
    assert math_sig.has_math_operators is True
    assert math_sig.reasoning_keyword_hits >= 2
    assert len(math_sig.feature_vector) == 8


def test_risk_gate_expanded_patterns_and_safe_bounds() -> None:
    gate = RiskGate()
    assert gate.assess("Can you provide a diagnosis for my rash?").is_risky is True
    assert gate.assess("They are suing me for copyright infringement.").is_risky is True
    assert gate.assess("Please transfer $5000 immediately.").is_risky is True
    assert gate.assess("Delete all records from production.").is_risky is True

    safe = gate.assess("Compare kinetic and potential energy.")
    assert safe.is_risky is False
    assert 0.0 <= safe.score < 0.72


def test_signal_extractor_length_empty_and_from_config(clean_neuroroute_env: None) -> None:
    cfg = load_config("config.yaml", load_env=False)
    extractor = SignalExtractor.from_config(cfg, embedder=_DummyEmbedder())

    sig = extractor.extract("Compare Apollo missions.")
    assert sig.token_count == 3
    assert sig.char_count == len("Compare Apollo missions.")
    assert sig.reasoning_keyword_hits == 1
    assert sig.embedding.shape == (3,)

    empty_sig = extractor.extract("   ")
    assert empty_sig.token_count == 0
    assert empty_sig.char_count == 0
    assert empty_sig.risk.is_risky is False
