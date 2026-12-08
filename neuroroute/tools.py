"""Safe AST calculator tool and task-specific evidence verification helpers."""

from __future__ import annotations

import ast
import math
import operator
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from neuroroute.retrieval import Embedder, RetrievedPassage, normalize_rows

if TYPE_CHECKING:
    from neuroroute.clients.base import LLMResponse
    from neuroroute.clients.registry import ClientRegistry

_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
        "have", "he", "in", "is", "it", "its", "of", "on", "or", "she", "that",
        "the", "their", "there", "they", "this", "to", "was", "were", "will", "with",
    }
)


@dataclass(frozen=True)
class CalcResult:
    """Outcome from the AST-validated calculator."""

    ok: bool
    expression: str
    value: float | None
    error: str | None = None


@dataclass(frozen=True)
class MathCheckResult:
    """Result from independent arithmetic recomputation check."""

    available: bool
    matched: bool
    expression: str | None
    computed_value: float | None
    answer_value: float | None
    score: float
    note: str


@dataclass(frozen=True)
class GroundingCheckResult:
    """Result from claim-by-claim document grounding check."""

    available: bool
    score: float
    supported_claims: tuple[str, ...]
    unsupported_claims: tuple[str, ...]
    total_claims: int
    note: str


def _eval_ast_node(node: ast.AST) -> float:
    """Recursively evaluate an AST node restricted strictly to arithmetic literals."""
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")
        if not math.isfinite(float(node.value)):
            raise ValueError("Non-finite numeric constant")
        return float(node.value)

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return float(op_fn(_eval_ast_node(node.operand)))

    if isinstance(node, ast.BinOp):
        op_fn = _BINARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent magnitude exceeds safe limit (100)")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0.0:
            raise ZeroDivisionError("Division by zero")
        result = float(op_fn(left, right))
        if not math.isfinite(result):
            raise ValueError("Arithmetic result is not finite")
        return result

    raise ValueError(f"Disallowed syntax element: {type(node).__name__}")


def safe_calculate(expression: str) -> CalcResult:
    """Safely evaluate an arithmetic expression via Python's ast module (no eval/exec)."""
    cleaned = expression.strip()
    if not cleaned:
        return CalcResult(ok=False, expression=expression, value=None, error="Empty expression")
    if len(cleaned) > 256:
        return CalcResult(
            ok=False,
            expression=cleaned,
            value=None,
            error="Expression exceeds 256 characters",
        )
    try:
        tree = ast.parse(cleaned, mode="eval")
        value = _eval_ast_node(tree)
        return CalcResult(ok=True, expression=cleaned, value=value)
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError) as exc:
        return CalcResult(ok=False, expression=cleaned, value=None, error=str(exc))


def extract_numeric_answer(text: str) -> float | None:
    """Extract the final numeric value from a math answer string."""
    if not text:
        return None
    # Priority 1: GSM8K style #### <num> or LaTeX \boxed{<num>}
    gsm_match = re.search(r"####\s*\$?\s*(-?[\d,]+(?:\.\d+)?)", text)
    if gsm_match:
        return float(gsm_match.group(1).replace(",", ""))

    boxed_match = re.search(r"\\boxed\{\s*\$?\s*(-?[\d,]+(?:\.\d+)?)\s*\}", text)
    if boxed_match:
        return float(boxed_match.group(1).replace(",", ""))

    # Priority 2: explicit "answer is <num>" or "= <num>" near the end
    explicit = re.findall(
        r"(?:answer\s*(?:is|:)|=)\s*\$?\s*(-?[\d,]+(?:\.\d+)?)",
        text,
        flags=re.IGNORECASE,
    )
    if explicit:
        return float(explicit[-1].replace(",", ""))

    # Priority 3: last number in text
    nums = re.findall(r"-?[\d,]+(?:\.\d+)?", text.replace(",", ""))
    if not nums:
        return None
    try:
        return float(nums[-1])
    except ValueError:
        return None


def extract_inline_expression(text: str) -> str | None:
    """Extract a clean arithmetic expression if directly written in the text."""
    candidates = re.findall(r"[\d\.\s\+\-\*/\(\)]{3,}", text)
    for cand in reversed(candidates):
        stripped = cand.strip()
        if any(op in stripped for op in "+-*/") and re.search(r"\d", stripped):
            res = safe_calculate(stripped)
            if res.ok:
                return stripped
    return None


def extract_expression_with_model(
    query: str,
    client_registry: ClientRegistry,
    *,
    model_key: str = "small",
    use_cache: bool = True,
) -> tuple[str | None, LLMResponse | None]:
    """Ask a model to write a pure arithmetic expression for a math word problem."""
    prompt = (
        "Write ONLY a single Python arithmetic expression using numbers and +, -, *, /, (, ) "
        "that solves the following math problem. Do not include units, words, or '='.\n\n"
        f"Problem: {query}"
    )
    if hasattr(client_registry, "generate_for_role") and model_key in {"small", "mid", "large", "verifier"}:
        resp = client_registry.generate_for_role(
            model_key,
            prompt,
            system_prompt="Return only a valid arithmetic expression.",
            temperature=0.0,
            max_tokens=256,
            use_cache=use_cache,
        )
    else:
        resp = client_registry.generate(
            prompt,
            model_key,
            0.0,
            256,
            system_prompt="Return only a valid arithmetic expression.",
            use_cache=use_cache,
        )

    lines = resp.text.strip().splitlines()
    if not lines:
        return None, resp
    cleaned = lines[0].strip().strip("`")
    if "=" in cleaned:
        cleaned = cleaned.split("=")[0].strip()
    if safe_calculate(cleaned).ok:
        return cleaned, resp
    inline = extract_inline_expression(resp.text)
    return inline, resp


def math_recompute_check(
    query: str,
    answer: str,
    expression: str | None = None,
    *,
    client_registry: ClientRegistry | None = None,
    model_key: str = "small",
    use_cache: bool = True,
    rel_tol: float = 1e-3,
    abs_tol: float = 1e-4,
) -> MathCheckResult:
    """Verify a numeric math answer by independently evaluating an arithmetic expression."""
    expr = (expression or "").strip() or extract_inline_expression(query)
    if not expr and client_registry is not None:
        expr, _ = extract_expression_with_model(
            query,
            client_registry,
            model_key=model_key,
            use_cache=use_cache,
        )
    if not expr:
        return MathCheckResult(
            available=False,
            matched=False,
            expression=None,
            computed_value=None,
            answer_value=extract_numeric_answer(answer),
            score=0.5,
            note="No arithmetic expression available for recomputation",
        )

    calc = safe_calculate(expr)
    ans_val = extract_numeric_answer(answer)
    if not calc.ok or calc.value is None:
        return MathCheckResult(
            available=False,
            matched=False,
            expression=expr,
            computed_value=None,
            answer_value=ans_val,
            score=0.25,
            note=f"Calculator rejected expression: {calc.error}",
        )

    if ans_val is None:
        return MathCheckResult(
            available=True,
            matched=False,
            expression=expr,
            computed_value=calc.value,
            answer_value=None,
            score=0.1,
            note="Could not extract a numeric value from candidate answer",
        )

    matched = math.isclose(calc.value, ans_val, rel_tol=rel_tol, abs_tol=abs_tol)
    return MathCheckResult(
        available=True,
        matched=matched,
        expression=expr,
        computed_value=calc.value,
        answer_value=ans_val,
        score=0.95 if matched else 0.05,
        note=(
            f"Recomputed {expr} = {calc.value:g} matched answer {ans_val:g}"
            if matched
            else f"Mismatch: {expr} = {calc.value:g}, answer gave {ans_val:g}"
        ),
    )


def split_claims(answer: str) -> list[str]:
    """Split an answer into non-trivial sentence/clause claims."""
    raw_parts = re.split(r"(?<=[.!?])\s+|\n+", answer.strip())
    claims = [part.strip(" -*\t") for part in raw_parts if len(part.strip()) >= 4]
    return claims


def _content_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if w not in _STOPWORDS}


def grounding_check(
    answer: str,
    passages: list[RetrievedPassage],
    *,
    embedder: Embedder | None = None,
    sim_threshold: float = 0.48,
    overlap_threshold: float = 0.45,
) -> GroundingCheckResult:
    """Check each claim in an answer against retrieved source passages."""
    if not passages:
        return GroundingCheckResult(
            available=False,
            score=0.5,
            supported_claims=(),
            unsupported_claims=(),
            total_claims=0,
            note="No retrieved passages available for grounding check",
        )

    claims = split_claims(answer)
    if not claims:
        return GroundingCheckResult(
            available=False,
            score=0.2,
            supported_claims=(),
            unsupported_claims=(),
            total_claims=0,
            note="Answer contained no verifiable claims",
        )

    passage_texts = [p.text for p in passages]
    passage_tokens = [_content_tokens(t) for t in passage_texts]

    sim_matrix: np.ndarray | None = None
    if embedder is not None:
        claim_vecs = normalize_rows(embedder.embed(claims))
        passage_vecs = normalize_rows(embedder.embed(passage_texts))
        sim_matrix = claim_vecs @ passage_vecs.T

    supported: list[str] = []
    unsupported: list[str] = []

    for idx, claim in enumerate(claims):
        c_tokens = _content_tokens(claim)
        max_overlap = 0.0
        if c_tokens:
            max_overlap = max(
                len(c_tokens & p_tok) / len(c_tokens) for p_tok in passage_tokens
            )
        max_sim = float(np.max(sim_matrix[idx])) if sim_matrix is not None else 0.0
        if max_overlap >= overlap_threshold or max_sim >= sim_threshold:
            supported.append(claim)
        else:
            unsupported.append(claim)

    score = round(len(supported) / len(claims), 4)
    return GroundingCheckResult(
        available=True,
        score=score,
        supported_claims=tuple(supported),
        unsupported_claims=tuple(unsupported),
        total_claims=len(claims),
        note=f"{len(supported)}/{len(claims)} claims supported by retrieved passages",
    )
