"""Which documents a chat turn reads. A new question, the same question without
streaming and Regenerate have to read the same ones."""
from __future__ import annotations

import json
import uuid

import httpx
import pytest

import main
from src.agentrag.adapter.db import AdapterNotebook, adapter_notebook_sources
from src.agentrag.adapter.routers import chat
from src.agentrag.agent import followups
from src.agentrag.config import settings
from src.agentrag.database.models import Conversation, Document, Project
from src.agentrag.retrieval.context import get_document_scope

pytestmark = pytest.mark.needs_postgres


@pytest.fixture
def read(monkeypatch):
    """The documents each turn was given: (title filter, document ids)."""
    turns: list[tuple[str | None, list[str] | None]] = []

    class _Agent:
        async def chat(self, *, document_title, **_kw):
            turns.append((document_title, get_document_scope()))
            return {"answer": "Trả lời", "citations": [], "reasoning_path": "semantic"}

        async def chat_stream(self, *, document_title, **_kw):
            turns.append((document_title, get_document_scope()))
            yield f"event: done\ndata: {json.dumps({'answer': 'Trả lời'})}\n\n"

    async def no_suggestions(**_kw):
        return []

    monkeypatch.setattr(chat, "get_agent_service", _Agent)
    monkeypatch.setattr(followups, "generate_followups", no_suggestions)
    monkeypatch.setattr(settings, "AUTH_ENABLED", False)
    monkeypatch.setattr(settings, "DOMAIN_FILTER_ENABLED", False)
    monkeypatch.setattr(settings, "CHAT_STRUCTMEM_ENABLED", False)
    return turns


async def _notebook(db, *titles: str) -> tuple[str, list[str]]:
    """Id and document ids of a new notebook with documents of these titles."""
    async with db() as s:
        project, notebook = Project(name="p"), AdapterNotebook(name="n")
        s.add_all([project, notebook])
        await s.flush()
        ids = sorted(uuid.uuid4() for _ in titles)  # a notebook lists documents of the same moment by id
        docs = [Document(id=i, project_id=project.id, title=t, source_type="pdf") for i, t in zip(ids, titles, strict=True)]
        s.add_all(docs)
        await s.flush()
        await s.execute(adapter_notebook_sources.insert(),
                        [{"notebook_id": notebook.id, "document_id": d.id} for d in docs])
        await s.commit()
        return str(notebook.id), [str(d.id) for d in docs]


async def _chat_in(db, notebook_id: str) -> str:
    async with db() as s:
        conv = Conversation(id=uuid.uuid4(), extra_metadata={"notebook_id": notebook_id})
        s.add(conv)
        await s.commit()
        return str(conv.id)


async def _ask(session_id: str, message: str, route: str = "execute-stream", **choice) -> None:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://t/on/api") as ui:
        sent = await ui.post(f"/chat/{route}", json={"session_id": session_id, "message": message, **choice})
    assert sent.status_code == 200, sent.text


async def _regenerate(session_id: str, **choice) -> None:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://t/on/api") as ui:
        answer = (await ui.get(f"/chat/sessions/{session_id}")).json()["messages"][-1]
        sent = await ui.post("/chat/regenerate", json={
            "session_id": session_id, "assistant_message_id": answer["id"], **choice})
    assert sent.status_code == 200, sent.text


@pytest.mark.parametrize("unticked", [0, None])
async def test_every_route_reads_the_ticked_sources_whatever_the_question_names(db, read, unticked):
    # Un-ticking chapter 3 and asking about it used to find nothing at all: the
    # file-name hint asked for the one document the scope left out.
    notebook, docs = await _notebook(db, "Chương 3 Tim.pdf", "Chương 4 Phổi.pdf")
    session = await _chat_in(db, notebook)
    left_out = [] if unticked is None else [docs[unticked]]
    question = "Chương 3 và phổi liên quan gì?"

    await _ask(session, question, excluded_source_ids=left_out)
    await _ask(session, question, "execute", excluded_source_ids=left_out)
    await _regenerate(session, excluded_source_ids=left_out)

    assert read == [(None, [d for d in docs if d not in left_out])] * 3


async def test_without_a_choice_the_question_may_name_the_document(db, read):
    notebook, docs = await _notebook(db, "Chương 3 Tim.pdf", "Chương 4 Phổi.pdf")
    session = await _chat_in(db, notebook)

    await _ask(session, "Chương 3 nói gì?")
    await _ask(session, "Chương 3 nói gì?", "execute")
    await _regenerate(session)

    assert read == [("Chương 3 Tim.pdf", docs[:1])] * 3


@pytest.mark.parametrize("question, titles, named", [
    ("Theo bài này liều insulin là bao nhiêu?", ["Bài 1 metformin.pdf", "Bài 2 insulin.pdf"], None),
    ("Trong chương nào có suy tim?", ["Chương 3 Tim.pdf"], None),
    ("Bài 1 nói gì?", ["Bài 12 thận.pdf", "Bài 21 gan.pdf"], None),
    ("Bài 1 nói gì?", ["Bài 12 thận.pdf", "Bài 1 tim.pdf", "Bài 2 phổi 1.pdf"], "Bài 1 tim.pdf"),
    ("Bài 12 nói gì?", ["Bài 1 tim.pdf", "bai_012-than.pdf"], "bai_012-than.pdf"),
    ("Tóm tắt chapter 3", ["Bài 3 gan.pdf", "Y4_Chuong03_Tim.pdf"], "Y4_Chuong03_Tim.pdf"),
    ("lec10 nói gì?", ["Lec 1.pdf", "Lecture 10.pdf"], "Lecture 10.pdf"),
    # Several documents: none of them is the one the question is about.
    ("So sánh bài 1 và bài 2", ["Bài 1 tim.pdf", "Bài 2 phổi.pdf"], None),
    ("So sánh bài 1 và 2", ["Bài 1 tim.pdf", "Bài 2 phổi.pdf"], None),
    ("Ôn tập bài 1-3", ["Bài 1 tim.pdf", "Bài 2 phổi.pdf", "Bài 3 gan.pdf"], None),
    ("Ôn tập bài 1 tới 3", ["Bài 1 tim.pdf", "Bài 2 phổi.pdf", "Bài 3 gan.pdf"], None),
    ("Bài 1 hoặc 2 có nói về insulin không?", ["Bài 1 tim.pdf", "Bài 2 phổi.pdf"], None),
    ("Bài 1 hay 2 khó hơn?", ["Bài 1 tim.pdf", "Bài 2 phổi.pdf"], None),
    ("So sánh bài 1 với bài số 2", ["Bài 1 tim.pdf", "Bài 2 phổi.pdf"], None),
    ("Bài 1 + 2", ["Bài 1 tim.pdf", "Bài 2 phổi.pdf"], None),
    ("Bài 1; 2; 3", ["Bài 1 tim.pdf", "Bài 2 phổi.pdf"], None),
    ("Bài 1 2 3", ["Bài 1 tim.pdf", "Bài 2 phổi.pdf"], None),
    # A part of a chapter is not the chapter.
    ("Bài 2.3 nói gì?", ["Bài 2.1 tim.pdf", "Bài 5 phổi.pdf"], None),
    ("Bài số 2 có 3 ý chính nào?", ["Bài 1 tim.pdf", "Bài 2 phổi.pdf", "Bài 3 gan.pdf"], "Bài 2 phổi.pdf"),
    ("Bài 1 nói gì?", ["Bài 1 tim.pdf", "Bài 01 phổi.pdf"], None),
    ("Bài 1 nói gì?", ["Bài 1.pdf", "Bài 1.pdf"], None),
    ("Bài 2 chương 3 nói gì?", ["Chương 1 bài 2.pdf", "Chương 3 bài 2.pdf", "Chương 3 bài 1.pdf"], "Chương 3 bài 2.pdf"),
])
async def test_a_question_names_a_document_by_its_exact_number(db, question, titles, named):
    notebook, _docs = await _notebook(db, *titles)
    assert await chat._resolve_document_hint(question, notebook) == named


async def test_regenerate_reads_what_the_question_was_asked_about(db, read):
    # A summary of one source, asked by a button, is not a summary of the notebook.
    notebook, docs = await _notebook(db, "Tim.pdf", "Phổi.pdf", "Gan.pdf")
    session = await _chat_in(db, notebook)

    for route in ("execute-stream", "execute"):
        await _ask(session, "Suy tim là gì?", route, source_ids=docs[:1])
        await _regenerate(session, excluded_source_ids=[])
    assert read == [(None, docs[:1])] * 4

    read.clear()
    await _regenerate(session, source_ids=docs[1:2], excluded_source_ids=[])  # a new choice wins
    await _ask(session, "Suy tim là gì?", excluded_source_ids=docs[:1])
    await _regenerate(session, excluded_source_ids=docs[:2])  # nothing was picked: the ticks of now
    assert read == [(None, docs[1:2]), (None, docs[1:]), (None, docs[2:])]


async def test_a_question_that_is_asked_again_after_a_failure_stands_once(db, read, monkeypatch):
    """Retry sends the question again, and so does the second way of the web app
    when the stream fails before the first word."""
    class _Down:
        async def chat_stream(self, **_kw):
            yield 'event: error\ndata: {"message": "busy"}\n\n'

    answers = chat.get_agent_service
    notebook, docs = await _notebook(db, "Tim.pdf", "Phổi.pdf")
    session = await _chat_in(db, notebook)
    monkeypatch.setattr(chat, "get_agent_service", _Down)
    await _ask(session, "Liều?")
    await _ask(session, "Liều?")
    await _ask(session, "Liều?", source_ids=docs[:1])  # other sources: Regenerate reads what stands there
    monkeypatch.setattr(chat, "get_agent_service", answers)
    await _ask(session, "Liều?", "execute", source_ids=docs[:1])
    await _ask(session, "Liều?")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://t/on/api") as ui:
        messages = (await ui.get(f"/chat/sessions/{session}")).json()["messages"]
    assert [m["content"] for m in messages] == ["Liều?", "Liều?", "Trả lời", "Liều?", "Trả lời"]
    assert [m["source_ids"] for m in messages] == [None, docs[:1], None, None, None]  # for Retry
