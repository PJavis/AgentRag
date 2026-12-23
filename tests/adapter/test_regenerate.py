"""Regenerate swaps an answer once the new one is there. It used to delete the old
answer and every later turn first: during a model outage one click replaced a good
conversation with an error text. It also searched sources the user had unticked."""
from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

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
        start = datetime.now(UTC)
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
