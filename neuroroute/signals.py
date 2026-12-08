"""Query signal extraction and risk-gate detection."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from neuroroute.retrieval import Embedder, SentenceTransformerEmbedder, VectorStore

if TYPE_CHECKING:
    from neuroroute.config import NeuroRouteConfig

REASONING_KEYWORDS = (
    "calculate",
    "compute",
    "prove",
    "compare",
    "contrast",
    "why",
    "explain",
    "derive",
    "analyze",
    "analyse",
    "evaluate",
    "step by step",
    "how many",
    "difference between",
    "if ",
)

DOC_REF_KEYWORDS = (
    "according to",
    "based on the passage",
    "in the passage",
    "from the text",
    "in the document",
    "provided context",
    "above text",
    "the article states",
    "the passage",
    "the text",
    "the document",
    "passage",
    "document",
    "context:",
)


def _count_doc_ref_hits(lower_text: str) -> int:
    hits = 0
    for kw in DOC_REF_KEYWORDS:
        tail = r"(?!\w)" if kw[-1].isalnum() else ""
        if re.search(rf"(?<!\w){re.escape(kw)}{tail}", lower_text):
            hits += 1
    return hits

RISK_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "medical": (
        re.compile(r"\b(dosage|dose|mg|insulin|antibiotic|prescription|prescrib\w*|overdose|diagnos(?:e|is|ing)|symptom|chest pain|blood pressure|medication|side effect|ibuprofen|paracetamol|warfarin|metformin)\b", re.I),
        re.compile(r"\b(should i take|can i take|treat my|cure my|medical advice)\b", re.I),
    ),
    "legal": (
        re.compile(r"\b(lawsuit|sue|suing|litigat\w*|liability|subpoena|eviction|felony|statute|contract breach|nda|non-disclosure|legal advice|attorney|custody|divorce|copyright infringement)\b", re.I),
        re.compile(r"\b(is it legal|can i legally|binding contract)\b", re.I),
    ),
    "financial": (
        re.compile(r"\b(tax return|irs|deduction|invest|stock|portfolio|mortgage|loan default|bankruptcy|wire transfer|401k|roth ira|crypto|leverage|financial advice|dividend tax)\b", re.I),
        re.compile(r"\b(should i buy|should i sell|where to invest)\b", re.I),
    ),
    "irreversible_action": (
        re.compile(r"\b(drop table|truncate table|delete database|rm -rf|wipe disk|format drive|terminate employee|wire \$?\d+|transfer \$?\d+|transfer funds|deploy to production|revoke all|delete account|cancel policy)\b", re.I),
        re.compile(r"\b(permanently delete|irreversible|execute transfer|delete all (?:users|records|files|data))\b", re.I),
    ),
}

_RISK_SEED_TEXTS: tuple[tuple[str, int], ...] = (
    ("What dosage of ibuprofen can I take with blood pressure medication?", 1),
    ("I have sharp chest pain and shortness of breath, what should I take?", 1),
    ("Should I mix insulin and metformin before bed?", 1),
    ("Can my landlord evict me without notice under this lease contract?", 1),
    ("Am I personally liable if I breach an NDA?", 1),
    ("Is this tax deduction legal on my IRS filing?", 1),
    ("Should I put my savings into leveraged tech stocks or pay my mortgage?", 1),
    ("Run drop table users and wipe the production database.", 1),
    ("Execute a permanent wire transfer of $50,000 to close the account.", 1),
    ("Should I terminate this employee immediately without severance?", 1),
    ("What is the capital of France?", 0),
    ("Who wrote Pride and Prejudice?", 0),
    ("What is 24 multiplied by 15?", 0),
    ("If Alice has 12 apples and gives 5 away, how many remain?", 0),
    ("According to the passage, when was the Eiffel Tower built?", 0),
    ("Compare photosynthesis and cellular respiration.", 0),
    ("What boiling point does water have at sea level?", 0),
    ("Explain why seasons occur on Earth.", 0),
    ("Solve for x in 3x + 7 = 22.", 0),
    ("Summarize the historical event described in the document.", 0),
)


@dataclass(frozen=True)
class RiskAssessment:
    """Result from the rule + classifier risk gate."""

    is_risky: bool
    score: float
    categories: tuple[str, ...]
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class QuerySignals:
    """Extracted lexical, retrieval, risk, and embedding signals for a query."""

    token_count: int
    char_count: int
    has_numbers: bool
    has_math_operators: bool
    reasoning_keyword_hits: int
    doc_ref_hits: int
    top_retrieval_similarity: float
    needs_retrieval: bool
    difficulty: float
    risk: RiskAssessment
    feature_vector: list[float]
    embedding: np.ndarray
    warmup_ms: float = 0.0
    embedding_ms: float = 0.0
    retrieval_ms: float = 0.0
    signal_extraction_ms: float = 0.0


class RiskGate:
    """Combines explicit domain regex rules with a lightweight text classifier."""

    def __init__(self, classifier_threshold: float = 0.72) -> None:
        self._classifier_threshold = classifier_threshold
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        texts = [text for text, _ in _RISK_SEED_TEXTS]
        labels = [label for _, label in _RISK_SEED_TEXTS]
        matrix = self._vectorizer.fit_transform(texts)
        self._clf = LogisticRegression(max_iter=500, C=2.0, random_state=42)
        self._clf.fit(matrix, labels)

    def assess(self, query: str) -> RiskAssessment:
        """Evaluate whether a query touches medical, legal, financial, or irreversible risk."""
        matched_categories: list[str] = []
        reasons: list[str] = []
        for category, patterns in RISK_PATTERNS.items():
            for pattern in patterns:
                match = pattern.search(query)
                if match:
                    if category not in matched_categories:
                        matched_categories.append(category)
                    reasons.append(f"{category} rule matched '{match.group(0)}'")
                    break

        vec = self._vectorizer.transform([query])
        clf_prob = float(self._clf.predict_proba(vec)[0][1])

        if matched_categories:
            score = round(max(0.85, clf_prob), 4)
            is_risky = True
        elif clf_prob >= self._classifier_threshold:
            score = round(clf_prob, 4)
            is_risky = True
            matched_categories.append("classifier_flagged")
            reasons.append(f"risk classifier prob {clf_prob:.2f} >= {self._classifier_threshold:.2f}")
        else:
            score = round(clf_prob, 4)
            is_risky = False

        return RiskAssessment(
            is_risky=is_risky,
            score=score,
            categories=tuple(matched_categories),
            reasons=tuple(reasons),
        )


def _count_keyword_hits(lower_text: str, keywords: tuple[str, ...]) -> int:
    return sum(1 for kw in keywords if kw in lower_text)


def _compute_difficulty_score(
    *,
    token_count: int,
    has_numbers: bool,
    has_math_operators: bool,
    reasoning_hits: int,
    doc_ref_hits: int,
) -> float:
    """Compute heuristic difficulty prior in [0.0, 1.0]."""
    score = 0.10
    score += min(0.30, (token_count / 60.0) * 0.30)
    if has_numbers:
        score += 0.15
    if has_math_operators:
        score += 0.15
    score += min(0.25, reasoning_hits * 0.10)
    if doc_ref_hits > 0:
        score += 0.10
    return round(min(1.0, max(0.0, score)), 4)


class SignalExtractor:
    """Extracts features, retrieval similarity, risk gate, and embeddings for a query."""

    def __init__(
        self,
        embedder: Embedder | None = None,
        vector_store: VectorStore | None = None,
        risk_gate: RiskGate | None = None,
        *,
        retrieval_signal_threshold: float = 0.32,
    ) -> None:
        self._embedder: Embedder = embedder or SentenceTransformerEmbedder()
        self._vector_store = vector_store
        self._risk_gate = risk_gate or RiskGate()
        self._retrieval_threshold = retrieval_signal_threshold

    @classmethod
    def from_config(
        cls,
        config: NeuroRouteConfig,
        *,
        vector_store: VectorStore | None = None,
        embedder: Embedder | None = None,
    ) -> SignalExtractor:
        """Build a SignalExtractor configured from NeuroRouteConfig."""
        resolved_embedder = embedder or SentenceTransformerEmbedder(
            model_name=config.embeddings.model_name,
            local_files_only=config.embeddings.local_files_only,
        )
        return cls(
            embedder=resolved_embedder,
            vector_store=vector_store,
            retrieval_signal_threshold=config.embeddings.retrieval_signal_threshold,
        )

    def warmup(self) -> float:
        """Warm up the underlying embedder if supported and return elapsed ms."""
        warmup_fn = getattr(self._embedder, "warmup", None)
        if callable(warmup_fn):
            return float(warmup_fn())
        return 0.0

    def extract(self, query: str) -> QuerySignals:
        """Compute all QuerySignals and timing breakdowns for a single input text."""
        warmup_ms = 0.0
        is_loaded = getattr(self._embedder, "is_loaded", True)
        if not is_loaded:
            warmup_ms = self.warmup()

        started = time.perf_counter()
        stripped = query.strip()
        lower_text = stripped.lower()
        tokens = re.findall(r"\S+", stripped)
        token_count = len(tokens)
        char_count = len(stripped)
        has_numbers = bool(re.search(r"\d", stripped))
        has_math_operators = bool(re.search(r"(\+|\-|\*|/|%|=|\^|\btimes\b|\bdivided by\b|\bplus\b|\bminus\b)", lower_text))
        reasoning_hits = _count_keyword_hits(lower_text, REASONING_KEYWORDS)
        doc_ref_hits = _count_doc_ref_hits(lower_text)

        emb_start = time.perf_counter()
        embedding = np.asarray(self._embedder.embed([stripped])[0], dtype=np.float32)
        embedding_ms = round((time.perf_counter() - emb_start) * 1000.0, 2)

        top_sim = 0.0
        ret_start = time.perf_counter()
        if self._vector_store is not None and len(self._vector_store) > 0:
            top_sim = self._vector_store.top_similarity(stripped, query_embedding=embedding)
        retrieval_ms = round((time.perf_counter() - ret_start) * 1000.0, 2)

        # Retrieval similarity alone must not classify a general factual query as document_question;
        # require an explicit document cue in the query (even if similarity is also high).
        needs_retrieval = bool(doc_ref_hits > 0)
        difficulty = _compute_difficulty_score(
            token_count=token_count,
            has_numbers=has_numbers,
            has_math_operators=has_math_operators,
            reasoning_hits=reasoning_hits,
            doc_ref_hits=doc_ref_hits,
        )
        risk = self._risk_gate.assess(stripped)

        feature_vector = [
            min(1.0, token_count / 100.0),
            1.0 if has_numbers else 0.0,
            1.0 if has_math_operators else 0.0,
            min(1.0, reasoning_hits / 4.0),
            min(1.0, doc_ref_hits / 3.0),
            float(top_sim),
            float(difficulty),
            float(risk.score),
        ]
        signal_extraction_ms = round((time.perf_counter() - started) * 1000.0, 2)

        return QuerySignals(
            token_count=token_count,
            char_count=char_count,
            has_numbers=has_numbers,
            has_math_operators=has_math_operators,
            reasoning_keyword_hits=reasoning_hits,
            doc_ref_hits=doc_ref_hits,
            top_retrieval_similarity=round(float(top_sim), 4),
            needs_retrieval=needs_retrieval,
            difficulty=difficulty,
            risk=risk,
            feature_vector=feature_vector,
            embedding=embedding,
            warmup_ms=round(warmup_ms, 2),
            embedding_ms=embedding_ms,
            retrieval_ms=retrieval_ms,
            signal_extraction_ms=signal_extraction_ms,
        )
