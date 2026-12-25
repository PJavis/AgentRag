"""Relevance-floor citation gate — drop low-relevance distractors before the
answer node sees them. Pure-function unit tests."""
from __future__ import annotations

from src.agentrag.agent.context import apply_relevance_floor


def test_drops_below_floor_keeps_above():
    items = [{"id": "a", "rerank_score": 0.8}, {"id": "b", "rerank_score": 0.1},
             {"id": "c", "rerank_score": 0.35}]
    out = apply_relevance_floor(items, floor=0.3)
    ids = {i["id"] for i in out}
    assert ids == {"a", "c"}          # b (0.1) dropped


def test_all_below_floor_yields_empty():
    items = [{"id": "a", "rerank_score": 0.1}, {"id": "b", "rerank_score": 0.05}]
    assert apply_relevance_floor(items, floor=0.3) == []   # → empty context → clean abstain


def test_no_score_present_is_passthrough():
    items = [{"id": "a"}, {"id": "b"}]                      # reranker off / no score
    assert apply_relevance_floor(items, floor=0.3) == items


def test_candidates_the_reranker_never_saw_do_not_pass_the_gate():
    # b is past RETRIEVAL_RERANK_TOP_N. Keeping such items meant an
    # out-of-corpus question never reached the empty context that refuses.
    assert [i["id"] for i in apply_relevance_floor(
        [{"id": "a", "rerank_score": 0.9}, {"id": "b"}], floor=0.3)] == ["a"]
    assert apply_relevance_floor([{"id": "a", "rerank_score": 0.1}, {"id": "b"}], floor=0.3) == []

