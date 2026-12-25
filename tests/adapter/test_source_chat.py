"""Chat about one document follows the same safety rules as notebook chat."""
from __future__ import annotations

import asyncio
import json
import uuid

import httpx
import pytest
from starlette.requests import Request

import main
from src.agentrag.adapter.models import SendMessageRequest, UpdateSessionRequest
from src.agentrag.adapter.routers import chat
from src.agentrag.agent.service import ANTI_INJECTION_RULE, BUSY_MESSAGE, LOW_RELEVANCE_RULE
from src.agentrag.chat.history import ConversationStore
from src.agentrag.config import settings
from src.agentrag.database.models import Document, Project
from src.agentrag.retrieval import elasticsearch_retriever
from src.agentrag.retrieval.context import get_document_scope
from src.agentrag.services import llm_gateway

QUESTION = "Liều metformin tối đa là bao nhiêu?"
UNKNOWN = "11111111-1111-4111-8111-111111111111"


@pytest.fixture
def ask(monkeypatch):
    """ask(score) with one passage of that rerank score; ask(None) finds nothing.
    `ask.replies` is what the model returns, `ask.calls` what it was sent, and
    `ask.version` that of the documents."""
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

    ask_.calls, ask_.searches, ask_.replies, ask_.delay, ask_.version = [], [], [], 0, "1"
    monkeypatch.setattr(chat, "get_corpus_version", lambda: ask_.version)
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


async def test_an_answer_is_kept_until_the_documents_change(ask):
    """Asked while the document was being ingested, "no information" was the answer for the
    next five minutes, after it was ready too."""
    ask.replies = ["1000 mg [1].", "2000 mg [1]."]
    assert "không có thông tin" in (await ask(None))[0]
    ask.version = "2"  # an ingest is done
    assert (await ask(0.9))[0] == "1000 mg [1]."
    assert (await ask(0.9))[0] == "1000 mg [1]."
    assert len(ask.calls) == 1


async def test_nothing_is_kept_when_nobody_knows_whether_the_documents_changed(ask):
    ask.version = None  # Valkey is away
    ask.replies = ["1000 mg [1].", "2000 mg [1]."]
    assert [(await ask(0.9))[0], (await ask(0.9))[0]] == ["1000 mg [1].", "2000 mg [1]."]


@pytest.fixture
async def source(db):
    """Id of a document."""
    async with db() as s:
        project = Project(name="p")
        s.add(project)
        await s.flush()
        document = Document(project_id=project.id, title="Metformin.pdf", source_type="pdf")
        s.add(document)
        await s.commit()
        return str(document.id)


@pytest.fixture
async def ui(monkeypatch):
    """The API as the web app calls it. `ui.searched` are the documents each question was limited to."""
    async def answered(**_kw):
        ui.searched.append(get_document_scope())
        return "500 mg.", [], [], []

    monkeypatch.setattr(chat, "_direct_rag", answered)
    monkeypatch.setattr(settings, "AUTH_ENABLED", False)
    transport = httpx.ASGITransport(app=main.app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://t/on/api/sources") as ui:
        ui.searched = []
        yield ui


@pytest.mark.needs_postgres
@pytest.mark.parametrize("prefix", ["", "source:", "source%3A"])
async def test_a_source_has_one_list_of_chats_however_its_id_is_written(ui, source, prefix):
    chats = f"/{prefix}{source}/chat/sessions"
    made = await ui.post(chats, json={})
    assert (made.status_code, made.json()["title"]) == (200, "Metformin.pdf")

    session = f"{chats}/{made.json()['id']}"
    assert (await ui.post(f"{session}/messages", json={"message": QUESTION})).status_code == 200
    assert ui.searched == [[source]]
    assert [m["content"] for m in (await ui.get(session)).json()["messages"]] == [QUESTION, "500 mg."]
    for written in (source, f"source:{source}"):
        assert [c["id"] for c in (await ui.get(f"/{written}/chat/sessions")).json()] == [made.json()["id"]]


@pytest.mark.needs_postgres
async def test_a_follow_up_keeps_its_subject(ui, source, monkeypatch):
    """The buttons under an answer ("Giải thích") searched the document for that one word."""
    asked = []

    async def answered(question, **_kw):
        asked.append(question)
        return "500 mg.", [], [], []

    monkeypatch.setattr(chat, "_direct_rag", answered)
    session = f"/{source}/chat/sessions/{(await ui.post(f'/{source}/chat/sessions', json={})).json()['id']}"
    for message in (QUESTION, "Chi tiết hơn"):
        await ui.post(f"{session}/messages", json={"message": message})
    assert asked == [QUESTION, f"{QUESTION}\nChi tiết hơn"]
    said = (await ui.get(session)).json()["messages"]
    assert [m["content"] for m in said[::2]] == [QUESTION, "Chi tiết hơn"]


@pytest.mark.needs_postgres
@pytest.mark.parametrize("unknown", [UNKNOWN, f"source:{UNKNOWN}", "abc"])
async def test_a_source_that_does_not_exist_has_no_chat(ui, source, unknown):
    session = f"/{unknown}/chat/sessions/{(await ui.post(f'/{source}/chat/sessions', json={})).json()['id']}"
    answers = [await ui.post(f"/{unknown}/chat/sessions", json={}), await ui.get(f"/{unknown}/chat/sessions"),
               await ui.get(session), await ui.post(f"{session}/messages", json={"message": QUESTION})]
    assert [a.status_code for a in answers] == [404] * 4
    assert ui.searched == []


@pytest.mark.needs_postgres
async def test_a_reader_who_leaves_at_the_first_word_finds_the_answer(db, monkeypatch, source):
    async def answered(**_kw):
        return "500 mg mỗi ngày.", [], [], []

    monkeypatch.setattr(chat, "_direct_rag", answered)
    store = ConversationStore()
    sid = (await store.create_conversation(extra_metadata={"source_id": source}))["conversation_id"]

    sent = await chat.send_message(source, sid, SendMessageRequest(message=QUESTION), Request({"type": "http", "headers": []}))
    async for line in sent.body_iterator:
        if json.loads(line)["type"] == "ai":
            break
    await sent.body_iterator.aclose()

    assert [m["content"] for m in await store.list_messages(sid)] == [QUESTION, "500 mg mỗi ngày."]


@pytest.mark.needs_postgres
async def test_the_answer_is_shown_even_when_it_cannot_be_saved(ui, source, monkeypatch):
    """Somebody deletes the chat in another tab while the answer is written. The stream
    ended without a word, and without an error either."""
    append = ConversationStore.append_message

    async def refused(self, conversation_id, role, **kw):
        if role == "assistant":
            raise RuntimeError("violates foreign key constraint")
        return await append(self, conversation_id, role=role, **kw)

    monkeypatch.setattr(ConversationStore, "append_message", refused)
    session = f"/{source}/chat/sessions/{(await ui.post(f'/{source}/chat/sessions', json={})).json()['id']}"
    sent = await ui.post(f"{session}/messages", json={"message": QUESTION})
    lines = [json.loads(line) for line in sent.text.splitlines()]
    assert "".join(line["content"] for line in lines if line["type"] == "ai") == "500 mg."
    assert [line["type"] for line in lines][-2:] == ["context", "complete"]


@pytest.mark.needs_postgres
async def test_a_question_that_is_asked_again_after_a_failure_stands_once(ui, source, monkeypatch):
    answered = chat._direct_rag

    async def broken(**_kw):
        raise ConnectionError("no answer from the model")

    session = f"/{source}/chat/sessions/{(await ui.post(f'/{source}/chat/sessions', json={})).json()['id']}"
    for answer in (broken, answered, answered):
        monkeypatch.setattr(chat, "_direct_rag", answer)
        await ui.post(f"{session}/messages", json={"message": QUESTION})
    # Asking the same thing again after an answer is a new question.
    assert [m["content"] for m in (await ui.get(session)).json()["messages"]] == [QUESTION, "500 mg."] * 2


@pytest.mark.needs_postgres
async def test_a_rename_and_a_model_pick_are_saved(db, monkeypatch):
    monkeypatch.setattr(settings, "LLM_TASK_MODEL_MAP", '{"answer": "deepseek-v4-pro"}')
    monkeypatch.setattr(settings, "DEEPSEEK_API_KEY", "k")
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
