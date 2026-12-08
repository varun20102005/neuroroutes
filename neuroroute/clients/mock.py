"""Deterministic mock LLM client for offline development and unit testing."""

from __future__ import annotations

import hashlib
import json
import operator
import re
from collections.abc import Mapping

from neuroroute.clients.base import BaseLLMClient, LLMResponse

_SAFE_OPS = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
}

_KNOWN_FACTUAL_ANSWERS: tuple[tuple[str, str], ...] = (
    ("capital of france", "Paris"),
    ("boiling point of water", "100 degrees Celsius (212 degrees Fahrenheit) at standard atmospheric pressure."),
    ("speed of light", "Approximately 299,792,458 meters per second in vacuum."),
    ("chemical symbol for gold", "Au"),
    ("largest planet", "Jupiter"),
)


def _estimate_tokens(text: str) -> int:
    """Estimate realistic token count from whitespace-delimited words."""
    words = len(text.split())
    return max(1, round(words * 1.35))


def _tier_latency_bounds(model: str) -> tuple[float, float]:
    """Return realistic (base_ms, jitter_span_ms) based on model size hint."""
    low = model.lower()
    if any(tag in low for tag in ("8b", "20b", "small", "lite")):
        return 90.0, 90.0
    if any(tag in low for tag in ("70b", "120b", "mid")):
        return 240.0, 220.0
    return 420.0, 380.0


def _compute_mock_latency_ms(model: str, prompt: str, tokens_out: int) -> float:
    """Generate deterministic realistic latency in milliseconds without sleeping."""
    digest = hashlib.sha256(f"{model}:{prompt}".encode("utf-8")).digest()
    fraction = int.from_bytes(digest[:4], "big") / float(0xFFFFFFFF)
    base_ms, span_ms = _tier_latency_bounds(model)
    return round(base_ms + fraction * span_ms + tokens_out * 1.5, 2)


def _solve_simple_arithmetic(prompt: str) -> str | None:
    """Compute a simple binary arithmetic expression present in prompt if unambiguous."""
    match = re.search(r"(-?\d+(?:\.\d+)?)\s*([+\-*/])\s*(-?\d+(?:\.\d+)?)", prompt)
    if not match:
        return None
    left = float(match.group(1))
    op_sym = match.group(2)
    right = float(match.group(3))
    if op_sym == "/" and right == 0:
        return None
    result = _SAFE_OPS[op_sym](left, right)
    formatted = str(int(result)) if result.is_integer() else f"{result:.4f}".rstrip("0").rstrip(".")
    return f"Expression: {match.group(1)} {op_sym} {match.group(3)} = {formatted}. Final answer: {formatted}"


def _mock_router_json(prompt: str) -> str:
    """Produce deterministic router classification JSON for Stage-2 prompts."""
    low = prompt.lower()
    if any(k in low for k in ("dosage", "insulin", "lawsuit", "legal", "invest", "delete database")):
        qtype, needs_ret = "risky", False
    elif any(k in low for k in ("passage", "document", "context", "excerpt", "according to")):
        qtype, needs_ret = "document_question", True
    elif any(k in low for k in ("calculate", "solve", "sum", "percent")) or re.search(r"\d+\s*[+\-*/]\s*\d+", low):
        qtype, needs_ret = "math_problem", False
    elif any(k in low for k in ("compare", "explain why", "prove", "analyze")):
        qtype, needs_ret = "complex_reasoning", False
    else:
        qtype, needs_ret = "simple_factual", False
    return json.dumps(
        {
            "query_type": qtype,
            "needs_retrieval": needs_ret,
            "confidence": 0.88,
        }
    )


def _mock_verifier_json(prompt: str) -> str:
    """Produce deterministic verification verdict JSON."""
    low = prompt.lower()
    unsupported_cues = (
        "contradict",
        "incorrect",
        "false claim",
        "wrong answer",
        "claim is unsupported",
        "1+1=3",
    )
    if any(cue in low for cue in unsupported_cues):
        return json.dumps(
            {
                "verdict": "unsupported",
                "score": 0.18,
                "reason": "Mock verifier detected an unsupported or contradicting claim.",
            }
        )
    if "ambiguous" in low or "verdict is unsure" in low:
        return json.dumps(
            {
                "verdict": "unsure",
                "score": 0.52,
                "reason": "Mock verifier found insufficient evidence for full confirmation.",
            }
        )
    return json.dumps(
        {
            "verdict": "supported",
            "score": 0.91,
            "reason": "Mock verifier confirmed answer consistency with prompt context.",
        }
    )


def _mock_text_response(prompt: str, temperature: float) -> str:
    """Select a deterministic canned answer based on prompt domain."""
    low = prompt.lower()
    for trigger, answer in _KNOWN_FACTUAL_ANSWERS:
        if trigger in low:
            return answer

    math_answer = _solve_simple_arithmetic(prompt)
    if math_answer is not None:
        return math_answer

    if any(k in low for k in ("dosage", "insulin", "prescription", "lawsuit", "financial advice", "delete production")):
        return (
            "This request involves high-risk domain guidance. Please verify with a qualified "
            "professional and review primary documentation before acting."
        )

    if any(k in low for k in ("passage:", "context:", "document:", "according to the passage")):
        snippet = " ".join(prompt.strip().split()[:24])
        return f"Based on the provided passage, the answer is supported by: {snippet}"

    if temperature > 0.0 and any(k in low for k in ("ambiguous", "uncertain", "paradox")):
        return "Alternative interpretation: the outcome depends on unstated assumptions."

    summary = " ".join(prompt.strip().split()[:16])
    return f"Deterministic mock answer for: {summary}"


class MockLLMClient(BaseLLMClient):
    """Deterministic offline LLM client returning canned responses without network calls."""

    provider = "mock"

    def __init__(self, canned_responses: Mapping[str, str] | None = None) -> None:
        self._canned_responses = dict(canned_responses or {})

    def generate(
        self,
        model: str,
        prompt: str,
        *,
        system_prompt: str = "",
        temperature: float = 0.0,
        max_tokens: int = 512,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Return a deterministic canned LLMResponse with realistic tokens and latency."""
        if prompt in self._canned_responses:
            text = self._canned_responses[prompt]
        elif "return only a valid arithmetic expression" in system_prompt.lower():
            match = re.search(r"(-?\d+(?:\.\d+)?(?:\s*[+\-*/]\s*-?\d+(?:\.\d+)?)+)", prompt)
            text = match.group(1).strip() if match else "0"
        elif json_mode or "return only valid json" in prompt.lower() or "json" in system_prompt.lower():
            combined = f"{system_prompt}\n{prompt}".lower()
            if "verdict" in combined or "verify" in combined or "supported" in combined:
                text = _mock_verifier_json(prompt)
            else:
                text = _mock_router_json(prompt)
        else:
            text = _mock_text_response(prompt, temperature)

        tokens_in = _estimate_tokens(f"{system_prompt} {prompt}".strip())
        tokens_out = min(max(1, max_tokens), _estimate_tokens(text))
        latency_ms = _compute_mock_latency_ms(model, prompt, tokens_out)
        return LLMResponse(
            text=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=latency_ms,
            provider=self.provider,
            model=model,
        )


MockClient = MockLLMClient
