"""A renamed source keeps its content. The new name was written to Postgres only,
searches still asked the index for it, and the document silently stopped being used."""
from __future__ import annotations

import uuid

import httpx
import pytest

import main
from src.agentrag.adapter.routers import chat
from src.agentrag.config import settings
from src.agentrag.database.models import Document, Project
from src.agentrag.ingestion.stores import elasticsearch_store
from src.agentrag.retrieval import elasticsearch_retriever
from src.agentrag.services import llm_gateway


@pytest.fixture
def renamed(monkeypatch):
    """What the search index was told; set `renamed.down` to make it unreachable."""

    class _Log(list):
        down = False

    log = _Log()

    class _Store:
        async def rename_document(self, document_id, old_titles, title):
            if log.down:
                raise ConnectionError("elasticsearch is down")
            log.append((document_id, old_titles, title))

    monkeypatch.setattr(elasticsearch_store, "ElasticsearchStore", _Store)
    monkeypatch.setattr(settings, "AUTH_ENABLED", False)
    return log


async def _documents(db, *titles: str) -> list[str]:
    async with db() as s:
        project = Project(name="p")
        s.add(project)
        await s.flush()
        docs = [Document(id=uuid.uuid4(), project_id=project.id, title=t, source_type="pdf") for t in titles]
        s.add_all(docs)
        await s.commit()
        return [str(d.id) for d in docs]


async def _rename(source: str, title: str) -> httpx.Response:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://t/on/api") as ui:
        return await ui.put(f"/sources/{source}", json={"title": title})


@pytest.mark.needs_postgres
async def test_a_rename_reaches_the_search_index(db, renamed):
    name = f"scan_{uuid.uuid4().hex}"
    source, _ = await _documents(db, name, "khác")
    assert (await _rename(source, "Phác đồ 2026")).json()["title"] == "Phác đồ 2026"
    assert renamed == [(source, {name}, "Phác đồ 2026")]


@pytest.mark.needs_postgres
async def test_old_segments_of_a_namesake_are_left_alone(db, renamed):
    name = f"report_{uuid.uuid4().hex}"
    source, _namesake = await _documents(db, name, name)
    await _rename(source, "Phác đồ 2026")
    # Segments without a document id can only be told apart by title.
    assert renamed == [(source, set(), "Phác đồ 2026")]


@pytest.mark.needs_postgres
async def test_a_rename_is_not_saved_when_the_index_is_unreachable(db, renamed):
    source, = await _documents(db, "scan_0412")
    renamed.down = True
    assert (await _rename(source, "Phác đồ 2026")).status_code == 503
    async with db() as s:
        assert (await s.get(Document, uuid.UUID(source))).title == "scan_0412"


async def test_source_chat_searches_by_id_only(monkeypatch):
    asked: list[dict] = []

    class _Retriever:
        async def search(self, **kw):
            asked.append(kw)
            return {"results": [{"content_hash": "h", "document_title": "tên cũ", "content": "x", "rerank_score": 0.9}]}

    class _Gateway:
        async def json_response(self, **_kw):
            return {"answer": "Có [1].", "highlights": []}, 1.0

    monkeypatch.setattr(elasticsearch_retriever, "ElasticsearchRetriever", _Retriever)
    monkeypatch.setattr(llm_gateway, "LLMGateway", _Gateway)
    chat._DIRECT_RAG_CACHE.clear()

    _answer, citations, _highlights, _trace = await chat._direct_rag("Có gì?", [])

    assert asked[0].get("document_title") is None
    assert len(citations) == 1
    chat._DIRECT_RAG_CACHE.clear()
