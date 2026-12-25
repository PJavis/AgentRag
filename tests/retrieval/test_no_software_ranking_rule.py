"""Clinical words must not switch on a ranking rule written for a software README.

"chức năng thận" (kidney function) and "clinical features" were taken for a
question about product features: the query got extra keywords and the reranker's
order was thrown away for the fused one.
"""
import pytest

from src.agentrag.retrieval import elasticsearch_retriever as R


@pytest.mark.parametrize("question", [
    "Đánh giá chức năng thận bằng xét nghiệm nào?",
    "What are the clinical features of dengue?",
])
async def test_the_question_and_the_reranked_order_are_left_alone(monkeypatch, question):
    retriever = R.ElasticsearchRetriever()
    sent = []

    class _Store:
        async def sparse_search(self, query, **_kw):
            sent.append(query)
            return [{"content_hash": c, "content": f"đoạn {c}", "rrf_score": s}
                    for c, s in (("fused-first", 0.9), ("reranked-first", 0.1))]

    async def _rerank(*, hits, **_kw):
        return list(reversed(hits)), True

    monkeypatch.setattr(retriever, "store", _Store())
    monkeypatch.setattr(retriever, "_rerank_hits", _rerank)
    R._RESULT_CACHE.clear()
    result = await retriever.search(query=question, mode="sparse", top_k=2)
    assert sent == [question]
    assert [h["content_hash"] for h in result["results"]] == ["reranked-first", "fused-first"]
