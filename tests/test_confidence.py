"""Unit tests for neuroroute.confidence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from neuroroute.confidence import (
    ConfidenceEstimator,
    ConfidenceSignals,
    compute_expected_calibration_error,
    compute_retrieval_grounding,
    compute_sample_agreement,
    extract_confidence_signals,
    score_with_default_weights,
)
from neuroroute.config import load_config
from neuroroute.retrieval import RetrievedPassage
from neuroroute.tools import GroundingCheckResult, MathCheckResult


class _SimpleEmbedder:
    def embed(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            low = text.lower()
            rows.append(
                [
                    1.0 if "photosynthesis" in low or "chloroplast" in low else 0.0,
                    1.0 if "apollo" in low or "moon" in low else 0.0,
                    0.1,
                ]
            )
        return np.asarray(rows, dtype=np.float32)


def test_sample_agreement_short_exact_vs_long_cosine() -> None:
    # Short answers use normalized exact match
    assert compute_sample_agreement("Paris.", "  paris  ") == 1.0
    assert compute_sample_agreement("The value is 3.14.", "the value is 3.14") == 1.0
    assert compute_sample_agreement("Paris", "Lyon") == 0.0

    # Long answers (> 8 words) use embedding cosine similarity
    long_a = (
        "Photosynthesis converts sunlight into chemical energy inside plant chloroplasts "
        "using water and carbon dioxide."
    )
    long_b = (
        "Inside plant chloroplasts, photosynthesis transforms sunlight, carbon dioxide, "
        "and water into usable chemical energy."
    )
    sim = compute_sample_agreement(long_a, long_b, embedder=_SimpleEmbedder())
    assert sim > 0.9


def test_default_weights_and_trace_note_when_no_evidence_check(clean_neuroroute_env: None) -> None:
    cfg = load_config("config.yaml", load_env=False)
    estimator = ConfidenceEstimator(cfg)
    assert estimator.is_calibrated is False

    # No task-specific evidence check (factual query without math/grounding)
    signals_no_ev = extract_confidence_signals(
        answer="Paris",
        sample_agreement=1.0,
        verifier={"verdict": "supported", "score": 0.90},
    )
    assert signals_no_ev.evidence_check_available is False
    est = estimator.estimate(signals_no_ev)
    assert est.calibrated is False
    assert est.accepted is True
    assert any("No task-specific evidence check" in note for note in est.notes)

    # Math mismatch lowers confidence sharply even if sample agreement was high
    bad_math_signals = extract_confidence_signals(
        answer="170",
        sample_agreement=1.0,
        math_check=MathCheckResult(
            available=True,
            matched=False,
            expression="15 * 12",
            computed_value=180.0,
            answer_value=170.0,
            score=0.05,
            note="Mismatch",
        ),
    )
    assert score_with_default_weights(bad_math_signals) <= 0.25

    # Retrieval grounding & unsupported claim trace note
    passages = [
        RetrievedPassage("c1", "d1", "Bio", "Photosynthesis happens in chloroplasts.", 0.9),
    ]
    grounding = GroundingCheckResult(
        available=True,
        score=0.5,
        supported_claims=("Photosynthesis happens in chloroplasts.",),
        unsupported_claims=("Mars has wooden rings.",),
        total_claims=2,
        note="1/2 supported",
    )
    doc_sig = extract_confidence_signals(
        answer="Photosynthesis happens in chloroplasts.",
        passages=passages,
        grounding=grounding,
        embedder=_SimpleEmbedder(),
    )
    assert doc_sig.retrieval_grounding is not None and doc_sig.retrieval_grounding > 0.9
    doc_est = estimator.estimate(doc_sig)
    assert any("unsupported claim" in note for note in doc_est.notes)


def test_confidence_calibration_threshold_selection_ece_and_persistence(
    tmp_path: Path,
    clean_neuroroute_env: None,
) -> None:
    cfg = load_config("config.yaml", load_env=False)
    estimator = ConfidenceEstimator(cfg)

    rng = np.random.default_rng(42)
    signals_list: list[ConfidenceSignals] = []
    labels: list[int] = []
    for _ in range(40):
        # Positive examples: strong agreement, verifier, or math score
        signals_list.append(
            ConfidenceSignals(
                sample_agreement=float(rng.uniform(0.82, 1.0)),
                math_score=float(rng.uniform(0.85, 1.0)),
                verifier_score=float(rng.uniform(0.80, 0.98)),
                evidence_check_available=True,
            )
        )
        labels.append(1)
        # Negative examples: weak signals
        signals_list.append(
            ConfidenceSignals(
                sample_agreement=float(rng.uniform(0.0, 0.35)),
                math_score=float(rng.uniform(0.05, 0.25)),
                verifier_score=float(rng.uniform(0.10, 0.40)),
                evidence_check_available=True,
            )
        )
        labels.append(0)

    metrics = estimator.fit(signals_list, labels, target_precision=0.90)
    assert estimator.is_calibrated is True
    assert metrics.samples == 80
    assert metrics.achieved_precision >= 0.90
    assert 0.0 <= metrics.expected_calibration_error <= 0.20

    save_path = tmp_path / "calibrator.pkl"
    estimator.save(save_path)
    reloaded = ConfidenceEstimator(cfg)
    assert reloaded.load(save_path) is True
    assert reloaded.is_calibrated is True
    assert reloaded.threshold == estimator.threshold

    good_est = reloaded.estimate(
        ConfidenceSignals(sample_agreement=0.95, math_score=0.95, verifier_score=0.92, evidence_check_available=True)
    )
    bad_est = reloaded.estimate(
        ConfidenceSignals(sample_agreement=0.1, math_score=0.05, verifier_score=0.15, evidence_check_available=True)
    )
    assert good_est.calibrated is True
    assert good_est.probability > bad_est.probability
    assert good_est.accepted is True
    assert bad_est.accepted is False

    ece = compute_expected_calibration_error([0.9, 0.1], [1, 0], n_bins=5)
    assert ece == 0.1

    with pytest.raises(ValueError, match="both correct"):
        estimator.fit(signals_list[:3], [1, 1, 1])
