"""Regenerate swaps an answer once the new one is there. It used to delete the old
answer and every later turn first: during a model outage one click replaced a good
conversation with an error text. It also searched sources the user had unticked."""
from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import httpx
import pytest
from sqlalchemy import select

import main
from src.agentrag.adapter.db import AdapterNotebook, adapter_notebook_sources
from src.agentrag.adapter.routers import chat
from src.agentrag.agent import followups
from src.agentrag.config import settings
from src.agentrag.database.models import ChatMessage, Conversation, Document, Project
from src.agentrag.retrieval.context import get_document_scope
from src.agentrag.services import container

pytestmark = pytest.mark.needs_postgres


@pytest.fixture
def agent(monkeypatch):
    """agent.reply: what the next turn returns or raises. agent.turns: (scope, history) of each turn."""

    class _Agent:
        reply: dict | Exception = {"answer": "Trả lời mới", "citations": [], "reasoning_path": "semantic"}
        turns: list = []

        async def chat(self, *, question, chat_history, **_kw):
            _Agent.turns.append((get_document_scope(), [m["content"] for m in chat_history]))
            if isinstance(_Agent.reply, Exception):
                raise _Agent.reply
            return _Agent.reply

    async def _no_suggestions(**_kw):
        return []

    _Agent.turns = []
    monkeypatch.setattr(chat, "get_agent_service", _Agent)
    monkeypatch.setattr(followups, "generate_followups", _no_suggestions)
    monkeypatch.setattr(settings, "AUTH_ENABLED", False)
    monkeypatch.setattr(settings, "DOMAIN_FILTER_ENABLED", False)
    monkeypatch.setattr(settings, "CHAT_STRUCTMEM_ENABLED", False)
    return _Agent


@pytest.fixture
async def session(db):
    """A notebook with two sources and a chat of two turns."""
    async with db() as s:
        project, notebook = Project(name="p"), AdapterNotebook(name="n")
        s.add_all([project, notebook])
        await s.flush()
        docs = [Document(id=uuid.uuid4(), project_id=project.id, title=f"{t} {uuid.uuid4()}", source_type="pdf") for t in "AB"]
        conv = Conversation(id=uuid.uuid4(), extra_metadata={"notebook_id": str(notebook.id)})
        s.add_all([*docs, conv])
        await s.flush()
        await s.execute(adapter_notebook_sources.insert(), [{"notebook_id": notebook.id, "document_id": d.id} for d in docs])
        start = datetime.now(UTC) - timedelta(minutes=1)
        turns = [ChatMessage(id=uuid.uuid4(), conversation_id=conv.id, role=role, content=text, created_at=start + timedelta(seconds=i))
                 for i, (role, text) in enumerate([("user", "Câu 1?"), ("assistant", "Trả lời 1"), ("user", "Câu 2?"), ("assistant", "Trả lời 2")])]
        s.add_all(turns)
        await s.commit()
        return {"id": str(conv.id), "answers": [str(turns[1].id), str(turns[3].id)], "sources": [str(d.id) for d in docs]}


async def _regenerate(session, answer: int, **body) -> tuple[httpx.Response, list[str]]:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://t/on/api") as ui:
        sent = await ui.post("/chat/regenerate", json={
            "session_id": session["id"], "assistant_message_id": session["answers"][answer], **body})
        kept = (await ui.get(f"/chat/sessions/{session['id']}")).json()["messages"]
    return sent, [m["content"] for m in kept]


async def test_the_new_answer_replaces_the_old_one_and_what_followed(agent, session):
    sent, kept = await _regenerate(session, 0, source_ids=session["sources"][:1])
    assert sent.status_code == 200
    assert kept == ["Câu 1?", "Trả lời mới"]
    # Only the ticked source was searched, and the stale turns were not part of the history.
    assert agent.turns == [(session["sources"][:1], [])]


@pytest.mark.parametrize("failure", [
    ConnectionError("model is down"),
    {"answer": "Hệ thống đang bận", "citations": [], "reasoning_path": "timeout"},
])
async def test_a_failure_leaves_the_conversation_as_it_was(agent, session, failure):
    agent.reply = failure
    sent, kept = await _regenerate(session, 0)
    assert sent.status_code == 503
    assert kept == ["Câu 1?", "Trả lời 1", "Câu 2?", "Trả lời 2"]


async def test_a_summary_that_got_nothing_is_not_an_answer(agent, session, monkeypatch, db):
    """With the model down, every part of a summary failed and the old answer was
    replaced by "no summary could be extracted"."""
    from src.agentrag.generation.summary_service import SummaryService

    class _Nothing(SummaryService):
        def __init__(self):
            pass

        async def generate_full(self, title, **_kw):
            return {"title": title, "sections": [], "batch_count": 3}

    monkeypatch.setattr("src.agentrag.generation.summary_service.SummaryService", _Nothing)
    async with db() as s:
        first = (await s.get(Conversation, uuid.UUID(session["id"])))
        question = (await s.execute(select(ChatMessage).where(
            ChatMessage.conversation_id == first.id, ChatMessage.role == "user").order_by(ChatMessage.created_at))).scalars().first()
        question.content = "Tóm tắt toàn bộ tài liệu"
        await s.commit()
    _sent, kept = await _regenerate(session, 0, source_ids=session["sources"][:1])
    assert kept == ["Tóm tắt toàn bộ tài liệu", "Trả lời mới"]


@pytest.fixture
async def about_a_picture(agent, session, monkeypatch, tmp_path):
    """The chat of `session` with a question about a picture at its end. `sees` is what the vision model says or
    raises, and `shown` what it was asked."""
    class _Vision:
        sees: str | Exception = "Mảng đỏ trên da."
        shown: list = []

        async def vision_response(self, *, text_prompt, image_bytes, mime_type, **_kw):
            _Vision.shown.append((text_prompt, image_bytes, mime_type))
            if isinstance(_Vision.sees, Exception):
                raise _Vision.sees
            return _Vision.sees, 1.0

    _Vision.shown = []
    monkeypatch.setattr(container, "get_container", lambda: SimpleNamespace(llm=_Vision()))
    monkeypatch.setattr(settings, "IMAGE_STORAGE_DIR", str(tmp_path))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://t/on/api") as ui:
        sent = await ui.post("/chat/with-image", data={"session_id": session["id"], "message": "Trong ảnh có gì?"},
                             files={"image": ("anh.png", b"PNG", "image/png")})
    session["answers"].append(sent.json()["messages"][-1]["id"])
    return _Vision


BEFORE_THE_PICTURE = ["Câu 1?", "Trả lời 1", "Câu 2?", "Trả lời 2"]


async def test_a_question_about_a_picture_is_answered_from_the_picture_again(agent, session, about_a_picture, monkeypatch):
    """It was answered from the documents, without a look at the picture."""
    async def guess(*_a):
        raise AssertionError("nothing is searched, so no field is needed")

    monkeypatch.setattr(chat, "_turn_domain_filter", guess)
    about_a_picture.sees = "Ban do thuốc."
    sent, kept = await _regenerate(session, 2)
    assert sent.status_code == 200
    assert kept == [*BEFORE_THE_PICTURE, "Trong ảnh có gì?", "Ban do thuốc."]
    assert about_a_picture.shown == [("Trong ảnh có gì?", b"PNG", "image/png")] * 2
    assert agent.turns == []
    assert sent.json()["messages"][-1]["reasoning_path"] == "vision_chat"


@pytest.mark.parametrize("sees", [ConnectionError("model is down"), "", None])
async def test_without_a_new_look_at_the_picture_the_old_answer_stays(agent, session, about_a_picture, tmp_path, sees):
    if sees is None:
        next(tmp_path.rglob("*.png")).unlink()
    about_a_picture.sees = sees
    sent, kept = await _regenerate(session, 2)
    assert sent.status_code == 503
    assert kept == [*BEFORE_THE_PICTURE, "Trong ảnh có gì?", "Mảng đỏ trên da."]
    assert agent.turns == []
    if sees is None:
        assert "Không còn ảnh" in sent.json()["detail"]


async def test_only_a_picture_of_this_chat_is_read(agent, session, about_a_picture, tmp_path, db):
    (tmp_path / "secret.png").write_bytes(b"SECRET")
    async with db() as s:
        question = (await s.scalars(select(ChatMessage).where(ChatMessage.content == "Trong ảnh có gì?",
                                                              ChatMessage.conversation_id == uuid.UUID(session["id"])))).one()
        question.extra_metadata = {"attached_image_url": "/images/chat-uploads/../secret.png"}
        await s.commit()
    sent, _kept = await _regenerate(session, 2)
    assert sent.status_code == 503
    assert len(about_a_picture.shown) == 1  # when it was asked
