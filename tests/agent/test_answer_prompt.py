"""The answer prompt: one set of rules, two output formats.

The LangGraph flow asks for JSON, the pipeline streams Markdown. Both call the
same builder, so a safety rule cannot be fixed in one flow and missed in the other.
"""
from __future__ import annotations

import pytest

from src.agentrag.agent.service import (
    ANTI_INJECTION_RULE,
    LOW_RELEVANCE_RULE,
    answer_prompt,
)
from src.agentrag.config import settings

QUESTION = "Liều metformin cho người suy thận?"


def _prompt(as_json: bool, score: float = 0.9) -> str:
    context = [{"source": 1, "document_title": "d", "excerpt": "x", "rerank_score": score}]
    return answer_prompt(QUESTION, context, verbose=False, as_json=as_json)


@pytest.mark.parametrize("as_json", [True, False])
def test_both_formats_carry_the_safety_rules(monkeypatch, as_json):
    monkeypatch.setattr(settings, "ANSWER_ABSTAIN_ON_THIN_CONTEXT", True)
    prompt = _prompt(as_json, score=0.02)
    for rule in (ANTI_INJECTION_RULE, LOW_RELEVANCE_RULE, "INLINE CITATIONS", "Answer ONLY from the provided context"):
        assert rule in prompt
    assert LOW_RELEVANCE_RULE not in _prompt(as_json, score=0.9)


def test_the_markdown_format_does_not_ask_for_json_fields():
    prompt = _prompt(as_json=False)
    for leftover in ("OUTPUT SCHEMA", '"answer"', "`answer`", "citations to []", "highlights:", "top-level key"):
        assert leftover not in prompt
    assert "OUTPUT SCHEMA" in _prompt(as_json=True)
