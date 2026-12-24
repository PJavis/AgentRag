"""ContextAssembler.select: several result lists in, one packed context out."""
from __future__ import annotations

import pytest

from src.agentrag.agent.context import ContextAssembler
from src.agentrag.agent.service import _low_relevance
from src.agentrag.config import settings


class _Scorer:
    """Stands in for the cross-encoder: scores come from `scores`, 0.05 otherwise."""

    def __init__(self, scores: dict[str, float]):
        self.scores, self.calls = scores, []

    async def maybe_rerank(self, query, items, top_k, force=False, depth=None):
        self.calls.append((query, [i["content_hash"] for i in items[:depth]]))
        for item in items[:depth]:
            item["rerank_score"] = self.scores.get(item["content_hash"], 0.05)
        return items, True, "ok"


def _hits(*names: str) -> list[dict]:
    return [{"content_hash": n, "document_title": n, "content": f"nội dung {n}", "rrf_score": 0.01} for n in names]


@pytest.fixture
def assembler(monkeypatch):
    monkeypatch.setattr(settings, "RETRIEVAL_RERANK_ENABLED", True)
    monkeypatch.setattr(settings, "RETRIEVAL_RERANK_TOP_N", 3)
    monkeypatch.setattr(settings, "RETRIEVAL_RELEVANCE_GATE_ENABLED", True)
    monkeypatch.setattr(settings, "RETRIEVAL_RELEVANCE_MIN_PROB", 0.2)
    return ContextAssembler()


async def test_the_top_of_every_list_is_scored_in_one_pass(assembler):
    assembler._reranker = scorer = _Scorer({"b3": 0.9})
    packed = await assembler.select("câu hỏi", [_hits("a1", "a2", "a3", "a4"), _hits("b1", "a1", "b3", "b4")])
    assert len(scorer.calls) == 1
    question, scored = scorer.calls[0]
    assert question == "câu hỏi"
    assert sorted(scored) == ["a1", "a2", "a3", "b1", "b3"]  # depth 3 of both lists, "a1" once
    assert [p["content_hash"] for p in packed] == ["b3"]  # only what passed the relevance floor


async def test_cached_search_results_are_not_marked_with_this_turns_scores(assembler):
    # The retriever keeps result lists in memory; a score written into them
    # would be read by a later turn that asks something else.
    assembler._reranker = _Scorer({"a1": 0.9})
    cached = _hits("a1", "a2")
    await assembler.select("câu hỏi", [cached])
    assert all("rerank_score" not in hit for hit in cached)
    await assembler.assemble("câu hỏi", [{"results": cached}])
    assert all("rerank_score" not in hit for hit in cached)


async def test_a_single_passage_is_checked_for_relevance_too(assembler, monkeypatch):
    monkeypatch.setattr(settings, "RETRIEVAL_RELEVANCE_GATE_ENABLED", False)
    assembler._reranker = _Scorer({})
    packed = await assembler.select("ngoài phạm vi tài liệu", [_hits("a1")])
    assert [p["rerank_score"] for p in packed] == [0.05]
    assert _low_relevance(packed, 0.2)


async def test_nothing_found_gives_an_empty_context(assembler):
    assembler._reranker = _Scorer({})
    assert await assembler.select("câu hỏi", [[], []]) == []
