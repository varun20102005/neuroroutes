"""Confidence signal computation, split calibration, and risk-control threshold selection.

Note on methodology: this module implements empirical split calibration with a
risk-control acceptance threshold (fitting logistic regression on a held-out
calibration set and picking a precision-targeted cutoff), NOT formal conformal
prediction with finite-sample distribution-free coverage guarantees.
"""

from __future__ import annotations

import pickle
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from neuroroute.config import NeuroRouteConfig
from neuroroute.retrieval import Embedder, RetrievedPassage, normalize_rows
from neuroroute.tools import GroundingCheckResult, MathCheckResult

# Fixed default weights used before a LogisticRegression calibrator is fitted.
# Task-specific evidence checks (math_recompute, claim grounding) carry the highest weight.
DEFAULT_SIGNAL_WEIGHTS: dict[str, float] = {
    "math_score": 2.0,
    "grounding_score": 1.6,
    "verifier_score": 1.6,
    "retrieval_grounding": 1.1,
    "sample_agreement": 1.0,
}


@dataclass(frozen=True)
class ConfidenceSignals:
    """Normalized measurable reliability signals for a candidate answer."""

    sample_agreement: float | None = None
    retrieval_grounding: float | None = None
    grounding_score: float | None = None
    math_score: float | None = None
    verifier_score: float | None = None
    verifier_verdict: str | None = None
    unsupported_claims: tuple[str, ...] = ()
    evidence_check_available: bool = False

    def to_feature_vector(self) -> np.ndarray:
        """Convert signals and availability indicators into a fixed 10-D feature vector."""
        return np.asarray(
            [
                float(self.sample_agreement) if self.sample_agreement is not None else 0.5,
                1.0 if self.sample_agreement is not None else 0.0,
                float(self.retrieval_grounding) if self.retrieval_grounding is not None else 0.5,
                1.0 if self.retrieval_grounding is not None else 0.0,
                float(self.grounding_score) if self.grounding_score is not None else 0.5,
                1.0 if self.grounding_score is not None else 0.0,
                float(self.math_score) if self.math_score is not None else 0.5,
                1.0 if self.math_score is not None else 0.0,
                float(self.verifier_score) if self.verifier_score is not None else 0.5,
                1.0 if self.verifier_score is not None else 0.0,
            ],
            dtype=np.float32,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize signals for machine-readable traces."""
        return {
            "sample_agreement": self.sample_agreement,
            "retrieval_grounding": self.retrieval_grounding,
            "grounding_score": self.grounding_score,
            "math_score": self.math_score,
            "verifier_score": self.verifier_score,
            "verifier_verdict": self.verifier_verdict,
            "unsupported_claims": list(self.unsupported_claims),
            "evidence_check_available": self.evidence_check_available,
        }


@dataclass(frozen=True)
class ReliabilityBin:
    """Single bin summary for reliability diagrams and Expected Calibration Error."""

    bin_lower: float
    bin_upper: float
    count: int
    mean_predicted_confidence: float
    actual_accuracy: float
    abs_gap: float


@dataclass(frozen=True)
class CalibrationMetrics:
    """Split-calibration fit metrics and selected risk-control acceptance threshold."""

    samples: int
    selected_threshold: float
    achieved_precision: float
    coverage: float
    expected_calibration_error: float
    brier_score: float


@dataclass(frozen=True)
class ConfidenceEstimate:
    """Calibrated or heuristic probability of answer correctness plus trace notes."""

    probability: float
    threshold: float
    accepted: bool
    calibrated: bool
    signals: ConfidenceSignals
    notes: tuple[str, ...]


def normalize_short_answer(text: str) -> str:
    """Normalize short factual or numeric strings for exact comparison."""
    cleaned = re.sub(r"[^a-z0-9\s\.\-]", "", text.lower()).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.rstrip(".")


def _bag_of_words_cosine(text_a: str, text_b: str) -> float:
    """Compute cosine similarity over token term-frequency vectors as fallback."""
    tokens_a = re.findall(r"[a-z0-9]+", text_a.lower())
    tokens_b = re.findall(r"[a-z0-9]+", text_b.lower())
    if not tokens_a or not tokens_b:
        return 0.0
    counts_a = Counter(tokens_a)
    counts_b = Counter(tokens_b)
    shared = set(counts_a) & set(counts_b)
    dot = sum(counts_a[t] * counts_b[t] for t in shared)
    norm_a = float(sum(v * v for v in counts_a.values()) ** 0.5)
    norm_b = float(sum(v * v for v in counts_b.values()) ** 0.5)
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return round(min(1.0, max(0.0, dot / (norm_a * norm_b))), 4)


def compute_sample_agreement_with_method(
    primary: str,
    secondary: str,
    *,
    embedder: Embedder | None = None,
    short_word_limit: int = 8,
) -> tuple[float, str]:
    """Return (agreement_score, method) using exact match for short text or cosine for long."""
    norm_a = normalize_short_answer(primary)
    norm_b = normalize_short_answer(secondary)
    words_a = norm_a.split()
    words_b = norm_b.split()
    is_short = len(words_a) <= short_word_limit and len(words_b) <= short_word_limit

    if not norm_a or not norm_b:
        return 0.0, "normalized_exact_match" if is_short else "empty"
    if norm_a == norm_b:
        return 1.0, "normalized_exact_match"
    if is_short:
        return 0.0, "normalized_exact_match"

    if embedder is not None:
        vecs = normalize_rows(embedder.embed([primary, secondary]))
        return round(min(1.0, max(0.0, float(np.dot(vecs[0], vecs[1])))), 4), "embedding_cosine"

    return _bag_of_words_cosine(primary, secondary), "bag_of_words_cosine"


def compute_sample_agreement(
    primary: str,
    secondary: str,
    *,
    embedder: Embedder | None = None,
    short_word_limit: int = 8,
) -> float:
    """Normalized exact match for short answers; embedding cosine similarity for long text."""
    score, _ = compute_sample_agreement_with_method(
        primary,
        secondary,
        embedder=embedder,
        short_word_limit=short_word_limit,
    )
    return score


def compute_retrieval_grounding(
    answer: str,
    passages: Sequence[RetrievedPassage],
    *,
    embedder: Embedder | None = None,
) -> float | None:
    """Measure similarity between the candidate answer and retrieved passages."""
    if not answer.strip() or not passages:
        return None

    passage_texts = [p.text for p in passages if p.text.strip()]
    if not passage_texts:
        return None

    if embedder is not None:
        ans_vec = normalize_rows(embedder.embed([answer]))[0]
        passage_vecs = normalize_rows(embedder.embed(passage_texts))
        sims = passage_vecs @ ans_vec
        return round(min(1.0, max(0.0, float(np.max(sims)))), 4)

    return max(_bag_of_words_cosine(answer, text) for text in passage_texts)


def compute_reliability_bins(
    probabilities: Sequence[float],
    labels: Sequence[int],
    *,
    n_bins: int = 10,
) -> list[ReliabilityBin]:
    """Bin predicted probabilities against actual correctness rates for reliability plots and ECE."""
    probs = np.asarray(probabilities, dtype=np.float64)
    y_true = np.asarray(labels, dtype=np.float64)
    if len(probs) == 0 or len(probs) != len(y_true):
        raise ValueError("probabilities and labels must be non-empty and equal length")
    if n_bins <= 0:
        raise ValueError("n_bins must be positive")

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[ReliabilityBin] = []
    for idx in range(n_bins):
        low, high = float(bin_edges[idx]), float(bin_edges[idx + 1])
        if idx == n_bins - 1:
            mask = (probs >= low) & (probs <= high)
        else:
            mask = (probs >= low) & (probs < high)
        count = int(np.sum(mask))
        if count == 0:
            continue
        avg_conf = float(np.mean(probs[mask]))
        avg_acc = float(np.mean(y_true[mask]))
        bins.append(
            ReliabilityBin(
                bin_lower=round(low, 4),
                bin_upper=round(high, 4),
                count=count,
                mean_predicted_confidence=round(avg_conf, 4),
                actual_accuracy=round(avg_acc, 4),
                abs_gap=round(abs(avg_acc - avg_conf), 4),
            )
        )
    return bins


def compute_expected_calibration_error(
    probabilities: Sequence[float],
    labels: Sequence[int],
    *,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over probability bins."""
    bins = compute_reliability_bins(probabilities, labels, n_bins=n_bins)
    total = sum(b.count for b in bins)
    ece = sum((b.count / total) * b.abs_gap for b in bins)
    return round(float(ece), 4)


def select_risk_control_threshold(
    probabilities: Sequence[float],
    labels: Sequence[int],
    *,
    target_precision: float = 0.90,
    default_threshold: float = 0.78,
) -> tuple[float, float, float]:
    """Risk-control threshold selection on held-out calibration probabilities (not conformal prediction)."""
    probs = np.asarray(probabilities, dtype=np.float64)
    y_true = np.asarray(labels, dtype=np.int32)
    if len(probs) == 0 or len(probs) != len(y_true):
        return default_threshold, 0.0, 0.0

    candidates = sorted({round(float(p), 4) for p in probs} | {0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95})
    best_meeting: tuple[float, float, float] | None = None
    fallback: tuple[float, float, float] = (default_threshold, 0.0, 0.0)
    best_precision_seen = -1.0

    for thr in candidates:
        mask = probs >= thr
        accepted_count = int(np.sum(mask))
        if accepted_count == 0:
            continue
        precision = float(np.mean(y_true[mask]))
        coverage = accepted_count / len(probs)
        if precision >= target_precision:
            best_meeting = (round(thr, 4), round(precision, 4), round(coverage, 4))
            break
        if precision > best_precision_seen or (
            precision == best_precision_seen and coverage > fallback[2]
        ):
            best_precision_seen = precision
            fallback = (round(thr, 4), round(precision, 4), round(coverage, 4))

    return best_meeting if best_meeting is not None else fallback


def extract_confidence_signals(
    *,
    answer: str,
    passages: Sequence[RetrievedPassage] = (),
    sample_agreement: float | None = None,
    grounding: GroundingCheckResult | None = None,
    math_check: MathCheckResult | None = None,
    verifier: dict[str, Any] | None = None,
    embedder: Embedder | None = None,
) -> ConfidenceSignals:
    """Assemble ConfidenceSignals from task-specific evidence checks and model signals."""
    math_score = math_check.score if (math_check is not None and math_check.available) else None
    grounding_score = grounding.score if (grounding is not None and grounding.available) else None
    unsupported = grounding.unsupported_claims if grounding is not None else ()
    retrieval_grounding = compute_retrieval_grounding(answer, passages, embedder=embedder)

    verifier_score = float(verifier["score"]) if verifier is not None else None
    verifier_verdict = str(verifier.get("verdict", "")) if verifier is not None else None

    evidence_available = bool(
        (math_check is not None and math_check.available)
        or (grounding is not None and grounding.available)
    )
    return ConfidenceSignals(
        sample_agreement=sample_agreement,
        retrieval_grounding=retrieval_grounding,
        grounding_score=grounding_score,
        math_score=math_score,
        verifier_score=verifier_score,
        verifier_verdict=verifier_verdict,
        unsupported_claims=unsupported,
        evidence_check_available=evidence_available,
    )


def score_with_default_weights(signals: ConfidenceSignals) -> float:
    """Compute bounded [0, 1] confidence using fixed default weights before calibration."""
    weighted_terms: list[tuple[float, float]] = []
    pairs = (
        (signals.math_score, DEFAULT_SIGNAL_WEIGHTS["math_score"]),
        (signals.grounding_score, DEFAULT_SIGNAL_WEIGHTS["grounding_score"]),
        (signals.verifier_score, DEFAULT_SIGNAL_WEIGHTS["verifier_score"]),
        (signals.retrieval_grounding, DEFAULT_SIGNAL_WEIGHTS["retrieval_grounding"]),
        (signals.sample_agreement, DEFAULT_SIGNAL_WEIGHTS["sample_agreement"]),
    )
    for value, weight in pairs:
        if value is not None:
            weighted_terms.append((float(value), weight))

    if not weighted_terms:
        return 0.5

    total_weight = sum(w for _, w in weighted_terms)
    score = sum(v * w for v, w in weighted_terms) / total_weight

    if signals.math_score is not None and signals.math_score < 0.2:
        score = min(score, 0.25)
    if signals.verifier_verdict == "unsupported":
        score = min(score, 0.30)
    return round(min(1.0, max(0.0, score)), 4)


class ConfidenceEstimator:
    """Split-calibrated confidence combiner with risk-control acceptance threshold."""

    def __init__(self, config: NeuroRouteConfig) -> None:
        self._config = config
        self._clf: LogisticRegression | None = None
        self._threshold: float = config.confidence.acceptance_threshold
        self._calibration_metrics: CalibrationMetrics | None = None

    @property
    def is_calibrated(self) -> bool:
        """Return True when a LogisticRegression calibrator has been fitted or loaded."""
        return self._clf is not None

    @property
    def threshold(self) -> float:
        """Return active acceptance threshold (calibrated or default config)."""
        return self._threshold

    @property
    def calibration_metrics(self) -> CalibrationMetrics | None:
        """Return latest split-calibration evaluation metrics if fitted."""
        return self._calibration_metrics

    def fit(
        self,
        signals_list: Sequence[ConfidenceSignals],
        labels: Sequence[int | bool],
        *,
        target_precision: float | None = None,
    ) -> CalibrationMetrics:
        """Fit LogisticRegression on held-out calibration signals and choose threshold."""
        if len(signals_list) != len(labels):
            raise ValueError("signals_list and labels must have equal length")
        y = np.asarray([1 if bool(lbl) else 0 for lbl in labels], dtype=np.int32)
        if len(set(y.tolist())) < 2:
            raise ValueError("Calibration split must contain both correct (1) and incorrect (0) labels")

        x_mat = np.vstack([sig.to_feature_vector() for sig in signals_list])
        clf = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
        clf.fit(x_mat, y)
        probs = clf.predict_proba(x_mat)[:, 1]

        goal_precision = (
            self._config.confidence.target_precision
            if target_precision is None
            else target_precision
        )
        thr, achieved_prec, coverage = select_risk_control_threshold(
            probs,
            y,
            target_precision=goal_precision,
            default_threshold=self._config.confidence.acceptance_threshold,
        )
        ece = compute_expected_calibration_error(probs, y)
        brier = round(float(np.mean((probs - y) ** 2)), 4)

        self._clf = clf
        self._threshold = thr
        self._calibration_metrics = CalibrationMetrics(
            samples=len(y),
            selected_threshold=thr,
            achieved_precision=achieved_prec,
            coverage=coverage,
            expected_calibration_error=ece,
            brier_score=brier,
        )
        return self._calibration_metrics

    def save(self, path: str | Path | None = None) -> Path:
        """Persist fitted calibrator, threshold, and calibration metrics to disk."""
        target = Path(path or self._config.confidence.calibrator_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as handle:
            pickle.dump(
                {
                    "clf": self._clf,
                    "threshold": self._threshold,
                    "metrics": self._calibration_metrics,
                },
                handle,
            )
        return target

    def load(self, path: str | Path | None = None) -> bool:
        """Load a previously saved calibrator from disk if present."""
        target = Path(path or self._config.confidence.calibrator_path)
        if not target.exists():
            return False
        with target.open("rb") as handle:
            payload = pickle.load(handle)
        self._clf = payload.get("clf")
        self._threshold = float(payload.get("threshold", self._config.confidence.acceptance_threshold))
        self._calibration_metrics = payload.get("metrics")
        return self._clf is not None

    def estimate(self, signals: ConfidenceSignals) -> ConfidenceEstimate:
        """Predict correctness probability and decide whether to accept or escalate."""
        if self._clf is not None:
            prob = float(self._clf.predict_proba(signals.to_feature_vector().reshape(1, -1))[0][1])
            prob = round(min(1.0, max(0.0, prob)), 4)
            calibrated = True
        else:
            prob = score_with_default_weights(signals)
            calibrated = False

        notes: list[str] = []
        if not signals.evidence_check_available:
            notes.append(
                "No task-specific evidence check was available; relied on sample agreement and/or verifier signals."
            )
        if signals.unsupported_claims:
            notes.append(
                f"{len(signals.unsupported_claims)} unsupported claim(s) flagged during grounding check."
            )

        accepted = prob >= self._threshold
        return ConfidenceEstimate(
            probability=prob,
            threshold=self._threshold,
            accepted=accepted,
            calibrated=calibrated,
            signals=signals,
            notes=tuple(notes),
        )

    def score_state(
        self,
        state: dict[str, Any],
        *,
        embedder: Embedder | None = None,
    ) -> ConfidenceEstimate:
        """Convenience wrapper scoring an executor state dictionary."""
        signals = extract_confidence_signals(
            answer=str(state.get("answer", "")),
            passages=state.get("passages") or (),
            sample_agreement=state.get("sample_agreement"),
            grounding=state.get("grounding"),
            math_check=state.get("math_check"),
            verifier=state.get("verifier"),
            embedder=embedder,
        )
        return self.estimate(signals)
