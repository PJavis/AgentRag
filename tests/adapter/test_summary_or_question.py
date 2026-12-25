"""When one document is in scope, a message can ask for a summary of all of it.

Every message with a word like "tổng hợp" was taken for that. "Tổng hợp liều metformin cho người
cao tuổi" got a summary of the whole document, without a source, and no model saw the question."""
from __future__ import annotations

import re
import unicodedata
import uuid
from pathlib import Path

import httpx
import pytest

import main
from src.agentrag.adapter.db import AdapterNotebook, adapter_notebook_sources
from src.agentrag.adapter.routers import chat
from src.agentrag.agent import followups
from src.agentrag.config import settings
from src.agentrag.database.models import Conversation, Document, Project
from src.agentrag.generation import summary_service

pytestmark = pytest.mark.needs_postgres

FRONTEND = Path(__file__).parents[2] / "frontend/src"
TITLE = "Hướng dẫn Metformin.pdf"


@pytest.fixture
def answered_by(db, monkeypatch):
    """answered_by(question, title): "summary" or "agent", in a notebook with this one document."""
    class _Agent:
        async def chat(self, **_kw):
            return {"answer": "agent"}

        async def chat_stream(self, **_kw):
            yield 'event: done\ndata: {"answer": "agent"}\n\n'

    class _Summary:
        async def iter_sections(self, _title):
            yield "section", {"summary": "x"}

        async def generate_full(self, title):
            return {"title": title, "sections": [{"summary": "x"}]}

    async def no_suggestions(**_kw):
        return []

    monkeypatch.setattr(chat, "get_agent_service", _Agent)
    monkeypatch.setattr(summary_service, "SummaryService", _Summary)
    monkeypatch.setattr(followups, "generate_followups", no_suggestions)
    for flag in ("AUTH_ENABLED", "DOMAIN_FILTER_ENABLED", "CHAT_STRUCTMEM_ENABLED"):
        monkeypatch.setattr(settings, flag, False)

    async def ask(question: str, title: str) -> str:
        async with db() as s:
            project, notebook = Project(name="p"), AdapterNotebook(name="n")
            s.add_all([project, notebook])
            await s.flush()
            document = Document(project_id=project.id, title=title, source_type="pdf")
            conversation = Conversation(id=uuid.uuid4(), extra_metadata={"notebook_id": str(notebook.id)})
            s.add_all([document, conversation])
            await s.flush()
            await s.execute(adapter_notebook_sources.insert(), [{"notebook_id": notebook.id, "document_id": document.id}])
            await s.commit()
        session, by = str(conversation.id), []
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://t/on/api/chat") as ui:
            await ui.post("/execute-stream", json={"session_id": session, "message": question})
            by.append((await ui.get(f"/sessions/{session}")).json()["messages"][-1])
            again = await ui.post("/regenerate", json={"session_id": session, "assistant_message_id": by[0]["id"]})
            by.append(again.json()["messages"][-1])
        streamed, regenerated = ("summary" if m["reasoning_path"] == "summary_mapreduce" else "agent" for m in by)
        assert streamed == regenerated
        return streamed

    return ask


def _texts_of_the_web_app() -> set[str]:
    panel = (FRONTEND / "components/source/ChatPanel.tsx").read_text(encoding="utf-8")
    texts = set(re.findall(r"q: '(Tóm tắt[^']+)'", panel))
    for locale in (FRONTEND / "lib/locales").glob("*/index.ts"):
        for text in re.findall(r'summaryRequest: "(.+)",', locale.read_text(encoding="utf-8")):
            texts.add(text.replace('\\"', '"').replace("{title}", TITLE))
    assert len(texts) > 2
    return texts


@pytest.mark.parametrize("message, title", [
    *((text, TITLE) for text in sorted(_texts_of_the_web_app())),
    (f'Tóm tắt "{TITLE}"', TITLE),
    ("Tóm tắt", TITLE),
    ("Tóm tắt bài này giúp mình với", TITLE),
    ("Bạn tóm tắt ngắn gọn các ý chính của tài liệu này được không?", TITLE),
    ("Tổng quan về hướng dẫn metformin", TITLE),
    ("Tổng hợp toàn bộ kiến thức trong bài giảng nhé", TITLE),
    ("Cho em xin tổng quan nội dung chính của file ạ", TITLE),
    ("nội dung tài liệu là gì?", TITLE),
    ("tom tat chi tiet tai lieu nay giup minh", TITLE),
    ("Please summarize this document in detail", TITLE),
    ("Give me an overview of the whole chapter", TITLE),
    ("Tóm tắt chapter 3", "Y4_Chuong03_Tim.pdf"),
    ("Tóm tắt chương Tim", "Y4_Chuong03_Tim.pdf"),
    ("Khái quát bài số 12 giúp em", "bai_012-than.pdf"),
    (unicodedata.normalize("NFD", "Tóm tắt bài Suy tim"), "Suy tim.pdf"),
    ("Tóm tắt bài suy tim", unicodedata.normalize("NFD", "Suy_tim.pdf")),
])
async def test_a_message_that_asks_for_the_document_gets_a_summary_of_it(answered_by, message, title):
    assert await answered_by(message, title) == "summary"


@pytest.mark.parametrize("message, title", [
    ("Tóm tắt chống chỉ định của metformin", TITLE),
    ("Tổng hợp liều metformin cho người cao tuổi", TITLE),
    ("Metformin có tổng quan cơ chế nào?", TITLE),
    ("Hội chứng chuyển hoá có tổng hợp được bằng một chỉ số không?", TITLE),
    ("Tổng hợp protein là gì?", "Sinh học phân tử.pdf"),
    ("Tổng quan về bài tiết", "Sinh lý thận.pdf"),
    ("Tổng quan chi trên", "Giải phẫu.pdf"),
    ("Tổng quan ý thức", "Thần kinh.pdf"),
    ("Tóm tắt điều trị suy tim", "Suy tim.pdf"),
    ("Tóm tắt phác đồ trong bài này", "Suy tim.pdf"),
    ("Tóm tắt chương 3", "Giáo trình nội khoa.pdf"),
    ("Tóm tắt chương 3", "Chương 4 Phổi.pdf"),
    ("Tóm tắt bài 1 và 2", "Bài 1 tim.pdf"),
    ("Tóm tắt trang 5", "Bài 1 tim.pdf"),
    ("Tóm tắt nội dung trên", TITLE),
    ("Tóm tắt câu trả lời vừa rồi", TITLE),
    ("Khái quát các biến chứng", TITLE),
    ("tom tat chong chi dinh", TITLE),
    ("Overview of the side effects in this document", TITLE),
])
async def test_a_message_that_names_something_in_the_document_is_a_question(answered_by, message, title):
    assert await answered_by(message, title) == "agent"
