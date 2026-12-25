"""An answer that cannot be read is a failure, in every way to ask.

The model wrote plain text in place of JSON, or its JSON was cut off. The reader was told that
the documents have no clear information on the question, with seven sources below."""
from __future__ import annotations

import io
import json
import uuid
from types import SimpleNamespace

import httpx
import pytest
from rich.console import Console

import main
from src.agentrag.agent import followups
from src.agentrag.agent import graph_service as gs
from src.agentrag.agent.service import BUSY_MESSAGE
from src.agentrag.chat.history import ConversationStore
from src.agentrag.cli import chat as terminal
from src.agentrag.cli import state
from src.agentrag.config import settings
from src.agentrag.services.llm_gateway import LLMGateway

pytestmark = pytest.mark.needs_postgres

QUESTION = "Metformin chống chỉ định khi nào?"
UNREADABLE = {
    "plain text": "Metformin chống chỉ định khi eGFR dưới 30 ml/phút [1].",
    "cut off": '{"answer": "Metformin chống chỉ định khi eGFR dư',
    "empty": "",
}


@pytest.fixture
def model(db, monkeypatch):
    """`model.says` is what the answer model replies, word for word. The question has one passage."""
    async def create(**_kw):
        return SimpleNamespace(usage=None, choices=[SimpleNamespace(message=SimpleNamespace(content=model.says))])

    class _AnswerOnly:
        async def ainvoke(self, turn, config=None):
            passage = {"source": 1, "document_title": "d", "excerpt": "eGFR dưới 30: chống chỉ định."}
            return await gs.answer_node({**turn, "packed_context": [passage], "tool_trace": []})

    async def no_suggestions(**_kw):
        return []

    model = SimpleNamespace(says="")
    gateway = LLMGateway()
    gateway._default_client.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(gs._INNER, "llm_gateway", gateway)
    monkeypatch.setattr(gs, "_GRAPH", _AnswerOnly())
    monkeypatch.setattr(followups, "generate_followups", no_suggestions)
    for flag in ("AUTH_ENABLED", "LLM_ROUTING_ENABLED", "CHAT_STRUCTMEM_ENABLED"):
        monkeypatch.setattr(settings, flag, False)
    monkeypatch.setattr(settings, "AGENT_BACKEND", "graph")
    return model


@pytest.fixture
async def api():
    transport = httpx.ASGITransport(app=main.app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        yield client


async def _chat() -> str:
    conversation = await ConversationStore().create_conversation(extra_metadata={"notebook_id": str(uuid.uuid4())})
    return conversation["conversation_id"]


async def _stored(chat: str) -> list[str]:
    return [m["content"] for m in await ConversationStore().list_messages(chat)]


@pytest.mark.parametrize("reply", UNREADABLE.values(), ids=UNREADABLE)
@pytest.mark.parametrize("path, question, chat_id", [
    ("/on/api/chat/execute", "message", "session_id"), ("/chat", "question", "conversation_id")])
async def test_in_one_piece(model, api, reply, path, question, chat_id):
    model.says, chat = reply, await _chat()
    for _ in range(2):  # Retry does not write the question twice
        answer = await api.post(path, json={question: QUESTION, chat_id: chat})
        assert (answer.status_code, "vui lòng thử lại" in answer.json()["detail"]) == (503, True)
    assert await _stored(chat) == [QUESTION]


@pytest.mark.parametrize("reply", UNREADABLE.values(), ids=UNREADABLE)
async def test_asked_without_a_chat(model, api, reply):
    model.says = reply
    answer = await api.post("/on/api/search/ask/simple", json={"question": QUESTION})
    assert (answer.status_code, "vui lòng thử lại" in answer.json()["detail"]) == (503, True)


@pytest.mark.parametrize("path, question, chat_id", [
    ("/on/api/chat/execute", "message", "session_id"), ("/chat", "question", "conversation_id")])
async def test_an_answer_that_took_too_long(model, api, monkeypatch, path, question, chat_id):
    """The excuse was stored as the answer, and the next question was asked along with it."""
    async def slow(*_a, **_kw):
        raise TimeoutError

    monkeypatch.setattr(gs._GRAPH, "ainvoke", slow)
    chat = await _chat()
    answer = await api.post(path, json={question: QUESTION, chat_id: chat})
    assert (answer.status_code, answer.json()["detail"]) == (503, BUSY_MESSAGE)
    assert await _stored(chat) == [QUESTION]


@pytest.mark.parametrize("reply", UNREADABLE.values(), ids=UNREADABLE)
@pytest.mark.parametrize("path, question, chat_id", [
    ("/on/api/chat/execute-stream", "message", "session_id"), ("/chat/stream", "question", "conversation_id")])
async def test_streamed(model, api, reply, path, question, chat_id):
    model.says, chat = reply, await _chat()
    shown = (await api.post(path, json={question: QUESTION, chat_id: chat})).text
    assert "event: error" in shown and "vui lòng thử lại" in shown
    assert "event: done" not in shown and "event: token" not in shown
    assert await _stored(chat) == [QUESTION]


async def test_regenerate_keeps_the_old_answer(model, api):
    chat, store = await _chat(), ConversationStore()
    await store.append_message(chat, role="user", content=QUESTION)
    old = await store.append_message(chat, role="assistant", content="Khi suy thận nặng.")
    model.says = UNREADABLE["cut off"]
    answer = await api.post("/on/api/chat/regenerate", json={"session_id": chat, "assistant_message_id": old["message_id"]})
    assert (answer.status_code, "vui lòng thử lại" in answer.json()["detail"]) == (503, True)
    assert await _stored(chat) == [QUESTION, "Khi suy thận nặng."]


async def test_in_the_terminal(model, monkeypatch, tmp_path):
    model.says = UNREADABLE["plain text"]
    typed = iter([QUESTION, "/quit"])
    screen = Console(file=io.StringIO(), width=100)
    monkeypatch.setattr(screen, "input", lambda *_: next(typed))
    monkeypatch.setattr(terminal, "console", screen)
    monkeypatch.setattr(terminal, "err_console", screen)
    monkeypatch.setattr(state, "_STATE_DIR", tmp_path)
    monkeypatch.setattr(state, "_STATE_FILE", tmp_path / "state.json")
    await terminal._chat_loop(None, None)
    assert "vui lòng thử lại" in screen.file.getvalue()
    assert await _stored(state.get_active_conversation()[0]) == [QUESTION]


async def test_an_answer_with_real_line_breaks_in_its_json_is_read(model, api):
    model.says, chat = '{"answer": "Hai trường hợp:\n- eGFR dưới 30 [1]\n- suy tim cấp [1]"}', await _chat()
    await api.post("/on/api/chat/execute-stream", json={"message": QUESTION, "session_id": chat})
    assert await _stored(chat) == [QUESTION, json.loads(model.says, strict=False)["answer"]]
