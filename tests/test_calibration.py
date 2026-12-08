"""Unit tests for neuroroute.calibration on synthetic data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from neuroroute.calibration import (
    calibrate_from_held_out,
    coerce_confidence_signals,
    plot_reliability_diagram,
)
from neuroroute.confidence import ConfidenceEstimator, ConfidenceSignals, compute_reliability_bins
from neuroroute.config import load_config


def _make_synthetic_calibration_set(
    n_samples: int = 200,
    seed: int = 42,
) -> tuple[list[ConfidenceSignals | dict[str, object]], list[int]]:
    """Generate realistic synthetic confidence signals with noisy binary correctness labels."""
    rng = np.random.default_rng(seed)
    signals: list[ConfidenceSignals | dict[str, object]] = []
    labels: list[int] = []

    for idx in range(n_samples):
        true_quality = float(rng.uniform(0.0, 1.0))
        sample_agreement = float(np.clip(true_quality + rng.normal(0.0, 0.12), 0.0, 1.0))
        verifier_score = float(np.clip(true_quality + rng.normal(0.0, 0.10), 0.0, 1.0))

        # Mix raw dict records and ConfidenceSignals instances, and vary available evidence checks.
        if idx % 3 == 0:
            math_score: float | None = float(np.clip(true_quality + rng.normal(0.0, 0.08), 0.0, 1.0))
            grounding_score: float | None = None
        elif idx % 3 == 1:
            math_score = None
            grounding_score = float(np.clip(true_quality + rng.normal(0.0, 0.08), 0.0, 1.0))
        else:
            math_score = None
            grounding_score = None

        prob_correct = 1.0 / (1.0 + np.exp(-10.0 * (true_quality - 0.45)))
        label = int(rng.random() < prob_correct)

        if idx % 2 == 0:
            signals.append(
                {
                    "sample_agreement": sample_agreement,
                    "math_score": math_score,
                    "grounding_score": grounding_score,
                    "verifier_score": verifier_score,
                    "verifier_verdict": "supported" if verifier_score >= 0.55 else "unsupported",
                }
            )
        else:
            signals.append(
                ConfidenceSignals(
                    sample_agreement=sample_agreement,
                    math_score=math_score,
                    grounding_score=grounding_score,
                    verifier_score=verifier_score,
                    verifier_verdict="supported" if verifier_score >= 0.55 else "unsupported",
                    evidence_check_available=(math_score is not None or grounding_score is not None),
                )
            )
        labels.append(label)

    return signals, labels


def test_split_calibration_fits_selects_precision_threshold_computes_ece_and_saves(
    tmp_path: Path,
    clean_neuroroute_env: None,
) -> None:
    cfg = load_config("config.yaml", load_env=False)
    signals, labels = _make_synthetic_calibration_set(n_samples=200, seed=42)

    model_path = tmp_path / "calibrated_model.pkl"
    plot_path = tmp_path / "reliability.png"

    outcome = calibrate_from_held_out(
        signals,
        labels,
        cfg,
        target_precision=0.90,
        n_bins=10,
        model_path=model_path,
        reliability_plot_path=plot_path,
    )

    assert outcome.metrics.samples == 200
    assert outcome.metrics.achieved_precision >= 0.90
    assert 0.0 <= outcome.metrics.expected_calibration_error < 0.10
    assert outcome.metrics.coverage > 0.15
    assert len(outcome.bins) >= 4
    assert model_path.exists()
    assert plot_path.exists()
    assert plot_path.stat().st_size > 1000

    # Reload saved calibrator + threshold from disk and verify inference on fresh synthetic points
    reloaded = ConfidenceEstimator(cfg)
    assert reloaded.load(model_path) is True
    assert reloaded.is_calibrated is True
    assert reloaded.threshold == outcome.metrics.selected_threshold

    high_est = reloaded.estimate(
        ConfidenceSignals(
            sample_agreement=0.96,
            math_score=0.95,
            verifier_score=0.94,
            evidence_check_available=True,
        )
    )
    low_est = reloaded.estimate(
        ConfidenceSignals(
            sample_agreement=0.10,
            math_score=0.05,
            verifier_score=0.12,
            evidence_check_available=True,
        )
    )
    assert high_est.accepted is True
    assert low_est.accepted is False
    assert high_est.probability > low_est.probability


def test_reliability_bins_plot_and_validation_errors(tmp_path: Path, clean_neuroroute_env: None) -> None:
    probs = [0.1, 0.2, 0.55, 0.85, 0.92]
    labels = [0, 0, 1, 1, 1]
    bins = compute_reliability_bins(probs, labels, n_bins=5)
    assert sum(b.count for b in bins) == 5

    out_png = plot_reliability_diagram(probs, labels, tmp_path / "rel_test.png", n_bins=5, threshold=0.78)
    assert out_png.exists()

    sig = coerce_confidence_signals({"sample_agreement": 0.9, "math_score": 0.95})
    assert sig.evidence_check_available is True

    cfg = load_config("config.yaml", load_env=False)
    with pytest.raises(ValueError, match="equal length"):
        calibrate_from_held_out([sig], [1, 0], cfg)
    with pytest.raises(ValueError, match="both correct"):
        calibrate_from_held_out([sig, sig], [1, 1], cfg)
