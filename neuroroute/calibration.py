"""Split calibration with a risk-control threshold and reliability diagram plotting.

This module implements empirical split calibration (fitting a logistic-regression
combiner on raw confidence signals from a held-out set, choosing an acceptance
threshold that achieves a target precision, and computing Expected Calibration Error).
This is split calibration with a risk-control threshold, NOT formal conformal prediction.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from neuroroute.confidence import (
    CalibrationMetrics,
    ConfidenceEstimator,
    ConfidenceSignals,
    ReliabilityBin,
    compute_expected_calibration_error,
    compute_reliability_bins,
    select_risk_control_threshold,
)
from neuroroute.config import NeuroRouteConfig


@dataclass(frozen=True)
class CalibrationOutcome:
    """Artifacts and summary produced by split calibration on a held-out set."""

    estimator: ConfidenceEstimator
    metrics: CalibrationMetrics
    probabilities: tuple[float, ...]
    labels: tuple[int, ...]
    bins: tuple[ReliabilityBin, ...]
    model_path: Path
    reliability_plot_path: Path | None = None


def coerce_confidence_signals(item: ConfidenceSignals | Mapping[str, Any]) -> ConfidenceSignals:
    """Convert a raw dictionary or ConfidenceSignals object into ConfidenceSignals."""
    if isinstance(item, ConfidenceSignals):
        return item

    def _opt_float(key: str) -> float | None:
        val = item.get(key)
        return None if val is None else float(val)

    math_score = _opt_float("math_score")
    grounding_score = _opt_float("grounding_score")
    explicit_ev = item.get("evidence_check_available")
    ev_avail = bool(explicit_ev) if explicit_ev is not None else (
        math_score is not None or grounding_score is not None
    )
    raw_unsupported = item.get("unsupported_claims") or ()
    return ConfidenceSignals(
        sample_agreement=_opt_float("sample_agreement"),
        retrieval_grounding=_opt_float("retrieval_grounding"),
        grounding_score=grounding_score,
        math_score=math_score,
        verifier_score=_opt_float("verifier_score"),
        verifier_verdict=str(item["verifier_verdict"]) if item.get("verifier_verdict") is not None else None,
        unsupported_claims=tuple(str(c) for c in raw_unsupported),
        evidence_check_available=ev_avail,
    )


def _compute_calibration_probabilities(
    x_mat: np.ndarray,
    y: np.ndarray,
    *,
    use_cross_validation: bool = True,
) -> tuple[LogisticRegression, np.ndarray]:
    """Fit logistic regression combiner and obtain probabilities for risk-control threshold selection."""
    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    clf.fit(x_mat, y)

    min_class_count = min(int(np.sum(y == 0)), int(np.sum(y == 1)))
    if use_cross_validation and min_class_count >= 5:
        n_splits = min(5, min_class_count)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        probs = cross_val_predict(
            LogisticRegression(max_iter=1000, C=1.0, random_state=42),
            x_mat,
            y,
            cv=cv,
            method="predict_proba",
        )[:, 1]
    else:
        probs = clf.predict_proba(x_mat)[:, 1]
    return clf, probs


def plot_reliability_diagram(
    probabilities: Sequence[float],
    labels: Sequence[int],
    out_path: str | Path,
    *,
    n_bins: int = 10,
    threshold: float | None = None,
    ece: float | None = None,
    title: str = "Calibration Reliability Diagram (Predicted vs Actual Accuracy)",
) -> Path:
    """Plot predicted confidence vs actual accuracy with perfect-calibration diagonal."""
    bins = compute_reliability_bins(probabilities, labels, n_bins=n_bins)
    computed_ece = (
        compute_expected_calibration_error(probabilities, labels, n_bins=n_bins)
        if ece is None
        else ece
    )

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="gray", linewidth=1.4, label="Perfect calibration")

    if bins:
        xs = [b.mean_predicted_confidence for b in bins]
        ys = [b.actual_accuracy for b in bins]
        sizes = [max(35, min(220, b.count * 6)) for b in bins]
        ax.plot(xs, ys, color="#2563eb", linewidth=2.0, label="Model reliability")
        ax.scatter(xs, ys, s=sizes, color="#1d4ed8", alpha=0.85, zorder=3)

    if threshold is not None:
        ax.axvline(
            threshold,
            color="#dc2626",
            linestyle=":",
            linewidth=1.6,
            label=f"Risk-control threshold ({threshold:.2f})",
        )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Actual Accuracy")
    ax.set_title(f"{title}\nECE = {computed_ece:.4f}")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target


def calibrate_from_held_out(
    held_out_signals: Sequence[ConfidenceSignals | Mapping[str, Any]],
    correctness_labels: Sequence[int | bool],
    config: NeuroRouteConfig,
    *,
    target_precision: float = 0.90,
    n_bins: int = 10,
    model_path: str | Path | None = None,
    reliability_plot_path: str | Path | None = None,
    use_cross_validation: bool = True,
) -> CalibrationOutcome:
    """Run split calibration with a risk-control threshold on a held-out dataset.

    This fits the logistic-regression combiner on the held-out signals and
    correctness labels, picks the acceptance threshold achieving `target_precision`,
    computes ECE, saves the fitted model and threshold to disk, and optionally
    emits a reliability plot. (Not formal conformal prediction.)
    """
    if len(held_out_signals) != len(correctness_labels):
        raise ValueError("held_out_signals and correctness_labels must have equal length")

    coerced = [coerce_confidence_signals(item) for item in held_out_signals]
    y = np.asarray([1 if bool(lbl) else 0 for lbl in correctness_labels], dtype=np.int32)
    if len(set(y.tolist())) < 2:
        raise ValueError("Held-out calibration set must contain both correct (1) and incorrect (0) labels")

    x_mat = np.vstack([sig.to_feature_vector() for sig in coerced])
    clf, probs = _compute_calibration_probabilities(x_mat, y, use_cross_validation=use_cross_validation)

    thr, achieved_prec, coverage = select_risk_control_threshold(
        probs,
        y,
        target_precision=target_precision,
        default_threshold=config.confidence.acceptance_threshold,
    )
    bins = compute_reliability_bins(probs, y, n_bins=n_bins)
    ece = compute_expected_calibration_error(probs, y, n_bins=n_bins)
    brier = round(float(np.mean((probs - y) ** 2)), 4)

    metrics = CalibrationMetrics(
        samples=len(y),
        selected_threshold=thr,
        achieved_precision=achieved_prec,
        coverage=coverage,
        expected_calibration_error=ece,
        brier_score=brier,
    )

    estimator = ConfidenceEstimator(config)
    estimator._clf = clf
    estimator._threshold = thr
    estimator._calibration_metrics = metrics
    saved_model = estimator.save(model_path or config.confidence.calibrator_path)

    saved_plot: Path | None = None
    if reliability_plot_path is not None:
        saved_plot = plot_reliability_diagram(
            probs,
            y,
            reliability_plot_path,
            n_bins=n_bins,
            threshold=thr,
            ece=ece,
        )

    return CalibrationOutcome(
        estimator=estimator,
        metrics=metrics,
        probabilities=tuple(round(float(p), 4) for p in probs),
        labels=tuple(int(v) for v in y),
        bins=tuple(bins),
        model_path=saved_model,
        reliability_plot_path=saved_plot,
    )
