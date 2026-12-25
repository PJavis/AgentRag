"""Scoring one merged pool: deeper than one search needs, without losing the server's limits."""
from __future__ import annotations

import pytest

from src.agentrag.config import settings
from src.agentrag.retrieval.reranker import LLMReranker


def _pool(n: int) -> list[dict]:
    return [{"id": str(i), "content": f"đoạn {i}"} for i in range(n)]


class _TeiServer:
    """Scores a text by its number and refuses large requests, like TEI's default limit."""

    def __init__(self):
        self.batches: list[int] = []

    async def __call__(self, url, payload):
        self.batches.append(len(payload["texts"]))
        if len(payload["texts"]) > 32:
            raise RuntimeError("413: batch size > maximum allowed batch size 32")
        return [{"index": i, "score": int(t.split()[1]) / 1000} for i, t in enumerate(payload["texts"])]


@pytest.fixture
def tei(monkeypatch):
    monkeypatch.setattr(settings, "RETRIEVAL_RERANK_BACKEND", "tei")
    monkeypatch.setattr(settings, "RETRIEVAL_RERANK_TEI_URL", "http://tei")
    monkeypatch.setattr(settings, "RETRIEVAL_RERANK_TOP_N", 20)
    reranker = LLMReranker()
    server = _TeiServer()
    monkeypatch.setattr(reranker, "_tei_post", server)
    return reranker, server


async def test_a_caller_can_have_more_than_top_n_scored(tei):
    reranker, server = tei
    ranked, ok, reason = await reranker.maybe_rerank("q", _pool(75), top_k=75, force=True, depth=70)
    assert ok, reason
    assert [c["id"] for c in ranked[:2]] == ["69", "68"]  # best of the 70 scored
    assert [c["id"] for c in ranked[70:]] == ["70", "71", "72", "73", "74"]  # the rest keeps its order
    assert sum("rerank_score" in c for c in ranked) == 70
    assert max(server.batches) <= 32


async def test_without_a_depth_only_top_n_is_scored(tei):
    reranker, server = tei
    ranked, ok, _ = await reranker.maybe_rerank("q", _pool(75), top_k=75, force=True)
    assert ok and server.batches == [20]
    assert sum("rerank_score" in c for c in ranked) == 20


async def test_a_model_that_ranks_by_prompt_keeps_its_small_pool(monkeypatch):
    # The "llm" backends put every candidate in one prompt; top_n protects its size.
    monkeypatch.setattr(settings, "RETRIEVAL_RERANK_BACKEND", "llm")
    monkeypatch.setattr(settings, "RETRIEVAL_RERANK_TOP_N", 5)
    reranker = LLMReranker()
    reranker.provider, reranker.client, reranker.model = "ollama", object(), "m"
    seen: list[int] = []

    async def native(query, scoped):
        seen.append(len(scoped))
        return [str(c["id"]) for c in scoped], "ok"

    monkeypatch.setattr(reranker, "_try_ollama_native_rerank", native)
    await reranker.maybe_rerank("q", _pool(30), top_k=30, force=True, depth=30)
    assert seen == [5]
