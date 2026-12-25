"""A summary of a whole document, streamed into the chat section by section."""
from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace

import httpx
import pytest

import main
from src.agentrag.adapter.routers import chat
from src.agentrag.agent import followups
from src.agentrag.chat.history import ConversationStore
from src.agentrag.chat.turns import read_frame
from src.agentrag.config import settings
from src.agentrag.database.models import Document, Project
from src.agentrag.generation import summary_service
from src.agentrag.worker import pool

pytestmark = pytest.mark.needs_postgres

INTRO = {"heading": "Đại cương", "summary": "Bệnh thường gặp."}
THERAPY = {"heading": "Điều trị", "summary": "", "key_points": ["500 mg"]}


@pytest.fixture
async def summarize(db, monkeypatch):
    """summarize(*parts, leave_at=None): asks for a summary of a document with one part per
    argument. An argument is the model's reply, the error of its call, or an event it waits for.
    Returns the stream's events and the saved answers. The reader leaves when `leave_at` is shown.
    `summarize.session_id` is the chat, `summarize.extras` are the suggestions and memories that were asked for, `summarize.waiting`
    the parts that somebody still waits for."""
    extras: list[str] = []
    waiting: list[asyncio.Event] = []

    class _Agent:
        async def chat_stream(self, **_kw):
            yield 'event: token\ndata: {"text": "Theo tài liệu [1]."}\n\n'
            yield 'event: done\ndata: {"reasoning_path": "semantic"}\n\n'

    async def suggest(**_kw):
        extras.append("suggestions")
        return []

    async def remember(name, **_kw):
        extras.append(name)

    monkeypatch.setattr(chat, "get_agent_service", _Agent)
    monkeypatch.setattr(followups, "generate_followups", suggest)
    monkeypatch.setattr(pool, "get_pool", lambda: SimpleNamespace(enqueue_job=remember))
    monkeypatch.setattr(settings, "CHAT_STRUCTMEM_ENABLED", True)
    monkeypatch.setattr(settings, "AUTH_ENABLED", False)
    monkeypatch.setattr(settings, "DOMAIN_FILTER_ENABLED", False)
    async with db() as s:
        project = Project(name="p")
        s.add(project)
        await s.flush()
        document = Document(project_id=project.id, title=f"Bài giảng {uuid.uuid4()}", source_type="pdf")
        s.add(document)
        await s.commit()

    async def run(*parts, leave_at: str | None = None):
        class _Passages:
            async def fetch_all_segments(self, _title):
                return [{"content": f"{n} " + "x" * 10_000, "page_start": 10 * n + 1, "page_end": 10 * n + 10}
                        for n in range(len(parts))]

        class _Model:
            async def json_response(self, *, user_prompt, **_kw):
                reply = parts[int(json.loads(user_prompt)["content"].split()[0])]
                if isinstance(reply, Exception):
                    raise reply
                if isinstance(reply, asyncio.Event):
                    waiting.append(reply)
                    try:
                        await reply.wait()
                    finally:
                        waiting.remove(reply)
                return reply, 1.0

        monkeypatch.setattr(summary_service, "ElasticsearchStore", _Passages)
        monkeypatch.setattr(summary_service, "LLMGateway", _Model)
        store = ConversationStore()
        # In a notebook: a chat without one has no scope to pick the document from.
        conversation = await store.create_conversation(extra_metadata={"notebook_id": str(uuid.uuid4())})
        session_id = run.session_id = conversation["conversation_id"]
        body = {"session_id": session_id, "message": "Tóm tắt tài liệu này", "source_ids": [str(document.id)]}
        requests, left, shown = [{"type": "http.request", "body": json.dumps(body).encode()}], asyncio.Event(), ""

        async def receive():
            if requests:
                return requests.pop()
            await left.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            nonlocal shown
            shown += message.get("body", b"").decode()
            if leave_at and leave_at in shown:
                left.set()

        path = "/on/api/chat/execute-stream"
        await asyncio.wait_for(main.app({
            "type": "http", "method": "POST", "scheme": "http", "path": path, "raw_path": path.encode(), "root_path": "",
            "query_string": b"", "headers": [(b"content-type", b"application/json")], "client": ("t", 1), "server": ("t", 80),
        }, receive, send), 10)
        messages = await store.list_messages(session_id)
        return ([read_frame(f) for f in shown.split("\n\n") if f],
                [(m["content"], m["extra_metadata"]) for m in messages if m["role"] == "assistant"])

    run.title, run.extras, run.waiting = document.title, extras, waiting
    return run


def _text(events) -> str:
    return "".join(data["text"] for name, data in events if name == "token")


@pytest.mark.parametrize("part", [ConnectionError("model is down"), {}])
async def test_without_a_section_the_agent_answers(summarize, part):
    # The bare title used to be shown and saved as a finished answer.
    events, [(saved, kept)] = await summarize(part, part)
    assert (_text(events), saved, kept["reasoning_path"]) == ("Theo tài liệu [1].", "Theo tài liệu [1].", "semantic")


async def test_the_title_comes_with_the_first_section(summarize):
    events, [(saved, kept)] = await summarize(ConnectionError("one call failed"), INTRO, THERAPY)
    first = next(data["text"] for name, data in events if name == "token")
    assert first.startswith(f"# Tóm tắt chi tiết: {summarize.title}\n") and "Bệnh thường gặp." in first
    assert saved == _text(events) and saved.endswith("- 500 mg")
    assert (kept["reasoning_path"], kept["batches"]) == ("summary_mapreduce", 3)
    assert events[-1][0] == "done" and events[-1][1]["reasoning_path"] == "summary_mapreduce"
    assert summarize.extras == []


def _missing(pages: str) -> str:
    return f'**Phần (trang {pages}):** chưa tóm tắt được, hãy bấm "Sinh lại câu trả lời" để thử lại.'


def _headings(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith(("#", "**Phần"))]


@pytest.mark.parametrize("failure", [
    ConnectionError("too many requests"), {}, {"heading": "Dược lý", "summary": " ", "key_points": []},
    {"heading": "Dược lý", "summary": ["500 mg"], "key_points": None},
])
async def test_a_part_that_failed_is_named_where_it_belongs(summarize, failure):
    """It used to be left out, and the summary was shown and saved as complete."""
    events, [(saved, _)] = await summarize(failure, INTRO, failure, THERAPY, failure)
    expected = [
        f"# Tóm tắt chi tiết: {summarize.title}", _missing("1–10"), "## Đại cương (trang 11–20)", _missing("21–30"),
        "## Điều trị (trang 31–40)", _missing("41–50")]
    assert _headings(saved) == expected
    assert saved == _text(events)
    assert [data["done"] for name, data in events if name == "status" and "done" in data][-1] == 2

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://t/on/api/chat") as ui:
        messages = (await ui.get(f"/sessions/{summarize.session_id}")).json()["messages"]
        again = (await ui.post("/regenerate", json={
            "session_id": summarize.session_id, "assistant_message_id": messages[-1]["id"]})).json()["messages"][-1]
    assert (_headings(again["content"]), again["reasoning_path"]) == (expected, "summary_mapreduce")
    assert "2/5 phần" in again["content"]


async def test_what_was_summarized_is_kept_when_the_reader_leaves(summarize):
    rest = [asyncio.Event() for _ in range(3)]
    events, [(saved, kept)] = await summarize(INTRO, *rest, leave_at="Bệnh thường gặp.")
    assert saved == _text(events) and saved.endswith("Bệnh thường gặp.")
    assert kept["reasoning_path"] == "interrupted"
    assert summarize.waiting == []  # the model does not go on for nobody


async def test_a_summary_that_breaks_off_is_kept_and_not_answered_again(summarize):
    # A reply with a heading of the wrong type cannot be shown.
    events, [(saved, kept)] = await summarize(INTRO, {"heading": ["Điều", "trị"], "summary": "500 mg"})
    assert saved == _text(events) and saved.endswith("Bệnh thường gặp.")
    assert (kept["reasoning_path"], events[-1][0]) == ("interrupted", "error")
