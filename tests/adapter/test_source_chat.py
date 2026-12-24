"""Chat about one document follows the same safety rules as notebook chat."""
from __future__ import annotations

import asyncio
import json
import uuid

import pytest
from starlette.requests import Request

from src.agentrag.adapter.models import SendMessageRequest, UpdateSessionRequest
from src.agentrag.adapter.routers import chat
from src.agentrag.agent.service import ANTI_INJECTION_RULE, BUSY_MESSAGE, LOW_RELEVANCE_RULE
from src.agentrag.chat.history import ConversationStore
from src.agentrag.config import settings
from src.agentrag.retrieval import elasticsearch_retriever
from src.agentrag.services import llm_gateway

QUESTION = "Liều metformin tối đa là bao nhiêu?"


@pytest.fixture
def ask(monkeypatch):
    """ask(score) with one passage of that rerank score; ask(None) finds nothing.
    `ask.replies` is what the model returns, `ask.calls` what it was sent."""
    chat._DIRECT_RAG_CACHE.clear()
    monkeypatch.setattr(settings, "ANSWER_ABSTAIN_ON_THIN_CONTEXT", True)
    hits: list[dict] = []

    class _Retriever:
        async def search(self, **kw):
            ask_.searches.append(kw)
            return {"results": hits}

    class _Gateway:
        async def json_response(self, **kw):
            ask_.calls.append(kw)
            await asyncio.sleep(ask_.delay)
            return {"answer": ask_.replies.pop(0), "highlights": []}, 1.0

    monkeypatch.setattr(elasticsearch_retriever, "ElasticsearchRetriever", _Retriever)
    monkeypatch.setattr(llm_gateway, "LLMGateway", _Gateway)

    async def ask_(score, model=None, **kw):
        hits[:] = [] if score is None else [
            {"content_hash": "h", "document_title": "d", "content": "x", "rerank_score": score}]
        answer, citations, _highlights, _trace = await chat._direct_rag(QUESTION, [], model, **kw)
        return answer, citations

    ask_.calls, ask_.searches, ask_.replies, ask_.delay = [], [], [], 0
    yield ask_
    chat._DIRECT_RAG_CACHE.clear()


async def test_nothing_found_refuses_without_asking_the_model(ask):
    answer, citations = await ask(None)
    assert "không có thông tin" in answer
    assert (citations, ask.calls) == ([], [])


async def test_the_prompt_carries_the_injection_rule(ask):
    ask.replies = ["1000 mg [1]."]
    answer, citations = await ask(0.9)
    assert (answer, len(citations)) == ("1000 mg [1].", 1)
    prompt = ask.calls[0]["system_prompt"]
    assert ANTI_INJECTION_RULE in prompt and LOW_RELEVANCE_RULE not in prompt


async def test_a_refusal_over_unrelated_passages_cites_nothing(ask):
    ask.replies = ["Tài liệu không có thông tin về vấn đề này [1]."]
    answer, citations = await ask(0.02)
    assert LOW_RELEVANCE_RULE in ask.calls[0]["system_prompt"]
    assert (answer, citations) == ("Tài liệu không có thông tin về vấn đề này.", [])


async def test_an_empty_reply_is_an_error_and_is_not_cached(ask):
    ask.replies = ["", "1000 mg [1]."]
    with pytest.raises(RuntimeError, match="thử lại"):
        await ask(0.9)
    assert (await ask(0.9))[0] == "1000 mg [1]."


async def test_a_slow_answer_ends_with_the_busy_message(ask, monkeypatch):
    monkeypatch.setattr(settings, "AGENT_TOTAL_TIMEOUT_S", 0.05)
    ask.delay, ask.replies = 30, ["never"]
    with pytest.raises(TimeoutError, match=BUSY_MESSAGE):
        await ask(0.9)


async def test_each_picked_model_answers_for_itself(ask):
    ask.replies = ["by default", "by pick"]
    assert (await ask(0.9))[0] == "by default"
    assert (await ask(0.9, model="deepseek-v4-pro"))[0] == "by pick"  # not the cached one
    assert [c["model"] for c in ask.calls] == [None, "deepseek-v4-pro"]


async def test_the_picked_length_decides_how_much_is_read_and_written(ask):
    ask.replies = ["ngắn", "dài"]
    assert (await ask(0.9))[0] == "ngắn"
    assert (await ask(0.9, verbosity="detailed"))[0] == "dài"  # not the cached short one
    assert [s["top_k"] for s in ask.searches] == [12, 30]
    assert ["DETAILED request" in c["system_prompt"] for c in ask.calls] == [False, True]


@pytest.mark.needs_postgres
async def test_a_reader_who_leaves_at_the_first_word_finds_the_answer(db, monkeypatch):
    async def answered(**_kw):
        return "500 mg mỗi ngày.", [], [], []

    monkeypatch.setattr(chat, "_direct_rag", answered)
    store, source = ConversationStore(), str(uuid.uuid4())
    sid = (await store.create_conversation(extra_metadata={"source_id": source}))["conversation_id"]

    sent = await chat.send_message(source, sid, SendMessageRequest(message=QUESTION), Request({"type": "http", "headers": []}))
    async for line in sent.body_iterator:
        if json.loads(line)["type"] == "ai":
            break
    await sent.body_iterator.aclose()

    assert [m["content"] for m in await store.list_messages(sid)] == [QUESTION, "500 mg mỗi ngày."]


@pytest.mark.needs_postgres
async def test_a_rename_and_a_model_pick_are_saved(db):
    store = ConversationStore()
    conv = await store.create_conversation(title="cũ", extra_metadata={"notebook_id": str(uuid.uuid4())})
    sid, pick = conv["conversation_id"], "task::deepseek::deepseek-v4-pro"

    await chat.update_session(sid, UpdateSessionRequest(title="mới"))
    await chat.update_session(sid, UpdateSessionRequest(model_override=pick))
    session = await chat.get_session(sid)
    assert (session["title"], session["model_override"]) == ("mới", pick)
    assert session["notebook_id"] == conv["extra_metadata"]["notebook_id"]
    assert chat._picked_model(pick) == "deepseek-v4-pro"

    await chat.update_session(sid, UpdateSessionRequest(model_override=None))  # "default" in the picker
    session = await chat.get_session(sid)
    assert (session["title"], session["model_override"]) == ("mới", None)
