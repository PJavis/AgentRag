"""The Ask and Search page.

Ask sent lines without the `data: ` prefix the page looks for, and Search sent
results without the id of their source. The page waited for a paid answer and
then showed nothing, not even an error.
"""
from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime

import httpx
import pytest

import main
from src.agentrag.adapter.db import AdapterNote
from src.agentrag.adapter.routers import search
from src.agentrag.config import settings
from src.agentrag.database.models import Document, Project


@pytest.fixture(autouse=True)
def no_login(monkeypatch):
    monkeypatch.setattr(settings, "AUTH_ENABLED", False)


async def _post(path: str, **body) -> httpx.Response:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://t") as c:
        return await c.post(f"/on/api{path}", json=body)


@pytest.fixture
def found(monkeypatch):
    """found(hits): what the search index returns."""
    asked: list[dict] = []

    class _Retriever:
        hits: list[dict] = []

        async def search(self, **kw):
            asked.append(kw)
            return {"results": _Retriever.hits}

    monkeypatch.setattr(search, "ElasticsearchRetriever", _Retriever)

    def _set(hits):
        _Retriever.hits = hits
        return asked

    return _set


async def _document(db, title: str) -> str:
    async with db() as s:
        project = Project(name="p")
        s.add(project)
        await s.flush()
        doc = Document(id=uuid.uuid4(), project_id=project.id, title=title, source_type="pdf",
                       created_at=datetime(2025, 3, 4, tzinfo=UTC))
        s.add(doc)
        await s.commit()
        return str(doc.id)


@pytest.mark.needs_postgres
async def test_search_lists_each_document_once_with_the_id_that_opens_it(db, found):
    guide, leaflet = await _document(db, "Phác đồ"), await _document(db, "Tờ rơi")
    found([
        {"document_id": guide, "document_title": "Phác đồ", "content": "Metformin 500 mg.", "score": 9.1, "rerank_score": 0.9},
        {"document_id": str(uuid.uuid4()), "document_title": "Đã xoá", "content": "x", "score": 8.0},
        {"document_id": leaflet, "document_title": "Tờ rơi", "content": "Metformin là gì.", "score": 7.0, "rerank_score": 0.4},
        {"document_id": guide, "document_title": "Phác đồ", "content": "Ngừng metformin khi eGFR < 30.", "score": 6.0},
    ])

    body = (await _post("/search", query="metformin", search_notes=False)).json()

    assert [(r["parent_id"], r["title"], r["final_score"]) for r in body["results"]] == [
        (f"source:{guide}", "Phác đồ", 0.9), (f"source:{leaflet}", "Tờ rơi", 0.4)]
    assert body["results"][0]["matches"] == ["Metformin 500 mg.", "Ngừng metformin khi eGFR < 30."]
    assert body["results"][0]["created"].startswith("2025-03-04")
    assert body["total_count"] == 2


@pytest.mark.needs_postgres
@pytest.mark.parametrize("limit", [1, 500])
async def test_search_returns_as_many_passages_as_it_is_asked_for(db, found, limit):
    asked = found([])
    assert (await _post("/search", query="metformin", limit=limit)).status_code == 200
    assert [a["top_k"] for a in asked] == [limit]


@pytest.mark.needs_postgres
async def test_segments_indexed_before_they_carried_an_id_are_found_by_title(db, found):
    title = f"Cũ {uuid.uuid4()}"
    doc = await _document(db, title)
    found([{"document_title": title, "content": "x", "score": 1.0}])

    body = (await _post("/search", query="x", search_notes=False)).json()

    assert [r["parent_id"] for r in body["results"]] == [f"source:{doc}"]


@pytest.mark.needs_postgres
async def test_search_in_notes_only(db, found):
    word = uuid.uuid4().hex
    async with db() as s:
        note = AdapterNote(title="Ca trực", content=f"Bệnh nhân {word} dùng Metformin 100% liều", note_type="human")
        s.add_all([note, AdapterNote(title="Khác", content=f"{word} không dùng thuốc", note_type="human")])
        await s.commit()
    asked = found([{"document_title": "x", "content": "x", "score": 1.0}])

    body = (await _post("/search", query=f"metformin {word}", search_sources=False, search_notes=True)).json()

    assert [(r["parent_id"], r["title"]) for r in body["results"]] == [(f"note:{note.id}", "Ca trực")]
    assert word in body["results"][0]["matches"][0]
    assert asked == []
    # % and _ are characters of the query, not wildcards.
    none = (await _post("/search", query=f"{word} 9%", search_sources=False, search_notes=True)).json()
    assert none["results"] == []


def _agent(monkeypatch, *frames):
    class _Agent:
        async def chat_stream(self, **_kw):
            for event, data in frames:
                yield f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

    monkeypatch.setattr(search, "get_agent_service", _Agent)


def _events(response: httpx.Response) -> list[dict]:
    """What frontend/src/lib/hooks/use-ask.ts reads: one JSON object per `data: ` line."""
    return [json.loads(line[6:]) for line in response.text.split("\n") if line.startswith("data: ")]


async def test_ask_streams_the_answer_with_its_citations(monkeypatch):
    citation = {"document_title": "Phác đồ", "source_id": "s1"}
    _agent(monkeypatch, ("status", {"step": "answer"}), ("token", {"text": "Liều "}), ("token", {"text": "500 mg [1]"}),
           ("done", {"answer": "Liều 500 mg [1].", "citations": [citation]}))

    assert _events(await _post("/search/ask", question="Liều?")) == [
        {"type": "answer", "content": "Liều "},
        {"type": "answer", "content": "500 mg [1]"},
        {"type": "final_answer", "content": "Liều 500 mg [1].", "citations": [citation]},
        {"type": "complete"},
    ]


async def test_ask_tells_the_page_when_the_model_failed(monkeypatch):
    _agent(monkeypatch, ("error", {"message": "model is down"}))

    events = _events(await _post("/search/ask", question="Liều?"))

    assert events == [{"type": "error", "message": "model is down"}]
