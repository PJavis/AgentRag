"""The activity page counts the questions that were answered.

The web app asks with /chat/execute-stream, and only the route without streaming told the
activity page, so that it showed 0 chats."""
from __future__ import annotations

import json
import uuid

import httpx
import pytest
from sqlalchemy import select

import main
from src.agentrag.adapter.db import AdapterNotebook, adapter_notebook_sources
from src.agentrag.adapter.routers import chat
from src.agentrag.agent import followups
from src.agentrag.config import settings
from src.agentrag.database.models import Document, EventLog, Project
from src.agentrag.generation import summary_service

pytestmark = pytest.mark.needs_postgres

DONE = {"answer": "500 mg.", "reasoning_path": "semantic", "timings_ms": {"total": 1200, "tokens_in": 90, "tokens_out": 9}}


@pytest.fixture
async def ask(db, monkeypatch):
    """ask(route, question, *frames): the ids of the stored messages and the events of a new chat, in which
    the agent answers with these frames."""
    class _Agent:
        async def chat(self, **_kw):
            return DONE

        async def chat_stream(self, **_kw):
            for event, data in ask.frames:
                yield f"event: {event}\ndata: {json.dumps(data)}\n\n"

    class _Summary:
        async def iter_sections(self, _title):
            yield "section", {"summary": "Bệnh thường gặp."}

    async def no_suggestions(**_kw):
        return []

    monkeypatch.setattr(chat, "get_agent_service", _Agent)
    monkeypatch.setattr(summary_service, "SummaryService", _Summary)
    monkeypatch.setattr(followups, "generate_followups", no_suggestions)
    for flag in ("AUTH_ENABLED", "DOMAIN_FILTER_ENABLED", "CHAT_STRUCTMEM_ENABLED"):
        monkeypatch.setattr(settings, flag, False)
    async with db() as s:
        project, notebook = Project(name="p"), AdapterNotebook(name="n")
        s.add_all([project, notebook])
        await s.flush()
        document = Document(project_id=project.id, title="Metformin.pdf", source_type="pdf")
        s.add(document)
        await s.flush()
        await s.execute(adapter_notebook_sources.insert(), [{"notebook_id": notebook.id, "document_id": document.id}])
        await s.commit()

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://t/on/api/chat") as ui:
        async def ask(route: str, question: str, *frames):
            ask.frames = frames or [("done", DONE)]
            session = (await ui.post("/sessions", json={"notebook_id": str(notebook.id)})).json()["id"]
            await ui.post(route, json={"session_id": session, "message": question})
            messages = (await ui.get(f"/sessions/{session}")).json()["messages"]
            async with db() as s:
                events = await s.scalars(select(EventLog).where(EventLog.target_id == uuid.UUID(session)))
                return [m["id"] for m in messages], [(e.event_type, e.payload) for e in events]

        yield ask


@pytest.mark.parametrize("route", ["/execute", "/execute-stream"])
async def test_an_answered_question_is_a_chat_turn(ask, route):
    [_question, answer], events = await ask(route, "Liều?")
    assert events == [("chat_turn", {"message": "Liều?", "message_id": answer, "reasoning_path": "semantic",
                                     "tokens_in": 90, "tokens_out": 9, "latency_ms": 1200})]


async def test_a_summary_is_a_chat_turn(ask):
    [_question, answer], [(kind, payload)] = await ask("/execute-stream", "Tóm tắt tài liệu này")
    assert (kind, payload["message_id"], payload["reasoning_path"]) == ("chat_turn", answer, "summary_mapreduce")


@pytest.mark.parametrize("frames", [
    [("error", {"message": "busy"})],
    [("token", {"text": "500"}), ("error", {"message": "busy"})],
    [("token", {"text": "500"})],
])
async def test_an_answer_that_did_not_come_to_its_end_is_none(ask, frames):
    _messages, events = await ask("/execute-stream", "Liều?", *frames)
    assert events == []
