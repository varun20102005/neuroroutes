"""Unit tests for neuroroute.tools."""

from __future__ import annotations

from neuroroute.clients import ClientRegistry
from neuroroute.config import load_config
from neuroroute.retrieval import RetrievedPassage
from neuroroute.tools import (
    extract_numeric_answer,
    grounding_check,
    math_recompute_check,
    safe_calculate,
)


def test_safe_calculate_arithmetic_and_security() -> None:
    res = safe_calculate("(12 + 8) * 3 / 4 - 2 ** 3")
    assert res.ok is True
    assert res.value == 7.0

    for malicious in [
        "__import__('os').system('echo hi')",
        "open('secret.txt').read()",
        "eval('1+1')",
        "exec('import os')",
        "(1).__class__.__base__",
        "[x for x in range(5)]",
        "lambda x: x",
        "True + 1",
        "'abc' + 'def'",
        "2 ** 500",
        "10 / 0",
        "x + 2",
        "1 + " * 100,
    ]:
        bad = safe_calculate(malicious)
        assert bad.ok is False
        assert bad.value is None


def test_extract_numeric_and_math_recompute_check() -> None:
    assert extract_numeric_answer("Step 1: 12 * 4 = 48.\n#### 48") == 48.0
    assert extract_numeric_answer("The total cost is $1,250.50") == 1250.5

    good = math_recompute_check("What is 15 * 12?", "The answer is 180.", expression="15 * 12")
    assert good.available is True
    assert good.matched is True
    assert good.score > 0.9

    bad = math_recompute_check("What is 15 * 12?", "The answer is 170.", expression="15 * 12")
    assert bad.available is True
    assert bad.matched is False
    assert bad.score < 0.2


def test_grounding_check_detects_supported_and_unsupported_claims() -> None:
    passages = [
        RetrievedPassage(
            chunk_id="c1",
            doc_id="d1",
            title="Solar",
            text="Mars has two small moons named Phobos and Deimos. Olympus Mons is a large volcano on Mars.",
            score=0.9,
        )
    ]
    res = grounding_check(
        "Mars has two moons called Phobos and Deimos. Jupiter has rings made of gold.",
        passages,
    )
    assert res.available is True
    assert res.total_claims == 2
    assert len(res.supported_claims) == 1
    assert len(res.unsupported_claims) == 1
    assert res.unsupported_claims == ("Jupiter has rings made of gold.",)
    assert res.score == 0.5


def test_math_recompute_check_uses_model_expression_for_word_problem(
    clean_neuroroute_env: None,
    monkeypatch,
) -> None:
    from neuroroute.clients import MockLLMClient

    monkeypatch.setenv("USE_MOCK", "true")
    cfg = load_config("config.yaml", load_env=False)
    mock = MockLLMClient(
        canned_responses={
            (
                "Write ONLY a single Python arithmetic expression using numbers and +, -, *, /, (, ) "
                "that solves the following math problem. Do not include units, words, or '='.\n\n"
                "Problem: Alice has three boxes with four apples in each box."
            ): "3 * 4"
        }
    )
    registry = ClientRegistry(cfg, clients={"mock": mock})

    matched = math_recompute_check(
        "Alice has three boxes with four apples in each box.",
        "Alice has 12 apples in total.",
        client_registry=registry,
    )
    assert matched.available is True
    assert matched.expression == "3 * 4"
    assert matched.computed_value == 12.0
    assert matched.matched is True

    mismatched = math_recompute_check(
        "Alice has three boxes with four apples in each box.",
        "Alice has 15 apples in total.",
        client_registry=registry,
    )
    assert mismatched.available is True
    assert mismatched.matched is False


def test_extract_expression_handles_empty_model_response(clean_neuroroute_env: None) -> None:
    from neuroroute.clients import BaseLLMClient, LLMResponse
    from neuroroute.tools import extract_expression_with_model

    class _EmptyClient(BaseLLMClient):
        provider = "groq"

        def generate(self, model: str, prompt: str, **kwargs) -> LLMResponse:
            return LLMResponse(
                text="",
                tokens_in=20,
                tokens_out=64,
                latency_ms=40.0,
                provider="groq",
                model=model,
            )

    cfg = load_config("config.yaml", load_env=False)
    registry = ClientRegistry(cfg, clients={"groq": _EmptyClient(), "gemini": _EmptyClient()})
    expr, resp = extract_expression_with_model("Word problem", registry, use_cache=False)
    assert expr is None
    assert resp is not None
