"""Keyword and vector search do not wait for each other."""
from __future__ import annotations

import asyncio

from src.agentrag.ingestion.stores.elasticsearch_store import ElasticsearchStore


async def test_both_searches_are_open_at_the_same_time(monkeypatch):
    store = ElasticsearchStore()
    both = asyncio.Barrier(2)

    async def search(**kw):
        async with asyncio.timeout(5):
            await both.wait()  # passes only when the other search is waiting too
        return [{"id": "embedding" if "query_embedding" in kw else "words", "rank": 1, "score": 1.0}]

    monkeypatch.setattr(store, "sparse_search", search)
    monkeypatch.setattr(store, "dense_search", search)
    hits = await store.hybrid_search("q", [0.1], top_k=2)
    assert {h["id"] for h in hits} == {"words", "embedding"}
