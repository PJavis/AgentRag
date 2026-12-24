"""Root routes signal bad input with HTTP status codes, not {"error": ...} + 200.

A 200 with an error body was counted as success by an eval run (19 rejected calls
reported as "19 answered, 0 failed").
"""
from __future__ import annotations

import io
import uuid

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select

import main
from src.agentrag.config import settings
from src.agentrag.database.models import ChatMessage, Conversation
from src.agentrag.services.security_service import SecurityService


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(settings, "AUTH_ENABLED", False)
    return TestClient(main.app, raise_server_exceptions=False)


UUID = "11111111-1111-4111-8111-111111111111"


@pytest.mark.parametrize(
    "path,body,field",
    [
        ("/chat", {}, "question"),
        ("/chat", {"question": ""}, "question"),
        ("/chat", {"question": " \n "}, "question"),
        ("/chat", {"question": "a", "conversation_id": "x"}, "conversation_id"),
        ("/chat/stream", {}, "question"),
        ("/chat/stream", {"question": " \n "}, "question"),
        ("/search", {}, "query"),
        ("/search", {"query": " \n "}, "query"),
        ("/search", {"query": "a", "top_k": "many"}, "top_k"),
        ("/search", {"query": "a", "top_k": 0}, "top_k"),
        ("/search", {"query": "a", "top_k": 501}, "top_k"),
        ("/ingest/folder", {}, "folder_path"),
        ("/ingest/folder", {"folder_path": 7}, "folder_path"),
        ("/ingest/folder", {"folder_path": "/x", "graph_ingest_mode": "later"}, "graph_ingest_mode"),
        ("/generate/mindmap", {"document_title": "a", "max_depth": "deep"}, "max_depth"),
        ("/generate/summary", {"document_title": "a", "style": "poem"}, "style"),
        ("/conversations", {"metadata": "x"}, "metadata"),
        ("/on/api/search", {"query": " \n "}, "query"),
        ("/on/api/search", {"query": "a", "limit": 0}, "limit"),
        ("/on/api/search", {"query": "a", "limit": -1}, "limit"),
        ("/on/api/search", {"query": "a", "limit": 501}, "limit"),
        ("/on/api/search/ask", {"question": " \n "}, "question"),
        ("/on/api/search/ask/simple", {"question": ""}, "question"),
        ("/on/api/chat/execute", {"session_id": UUID, "message": " \n "}, "message"),
        ("/on/api/chat/execute-stream", {"session_id": UUID, "message": " \n "}, "message"),
        (f"/on/api/sources/{UUID}/chat/sessions/{UUID}/messages", {"message": " \n "}, "message"),
        ("/on/api/notes", {"notebook_id": "x"}, "notebook_id"),
        (f"/on/api/insights/{UUID}/save-as-note", {"notebook_id": "x"}, "notebook_id"),
        (f"/on/api/sources/{UUID}/insights", {"transformation_id": "x"}, "transformation_id"),
        ("/on/api/chat/feedback", {"turn_id": UUID, "rating": 5}, "rating"),
        ("/on/api/chat/feedback", {"rating": 1}, "turn_id"),
    ],
)
def test_bad_input_is_refused_and_the_field_is_named(client, path, body, field):
    resp = client.post(path, json=body)
    assert resp.status_code == 422, resp.text
    assert field in [e["loc"][-1] for e in resp.json()["detail"]]


@pytest.fixture
def chat(db, monkeypatch):
    """chat(path, body): status of the answer, and the messages stored for the question."""
    class _Agent:
        async def chat(self, question, document_title, **_kw):
            SecurityService().validate_chat_request(question, document_title)
            return {"answer": "500 mg."}

        async def chat_stream(self, question, document_title, **_kw):
            SecurityService().validate_chat_request(question, document_title)
            yield 'event: done\ndata: {"answer": "500 mg."}\n\n'

    monkeypatch.setattr(settings, "AUTH_ENABLED", False)
    monkeypatch.setattr(main, "get_agent_service", _Agent)

    async def ask(path, body):
        title = str(uuid.uuid4())
        async with AsyncClient(transport=ASGITransport(main.app, raise_app_exceptions=False), base_url="http://t") as c:
            status = (await c.post(f"/{path}", json={**body, "conversation_title": title})).status_code
        async with db() as s:
            stored = (await s.execute(select(ChatMessage.content).join(Conversation).where(
                Conversation.title == title).order_by(ChatMessage.created_at))).scalars().all()
            kept = (await s.execute(select(Conversation.id).where(Conversation.title == title))).scalars().all()
        return status, stored if kept else None

    return ask


@pytest.mark.needs_postgres
@pytest.mark.parametrize("path", ["chat", "chat/stream"])
async def test_a_question_of_spaces_leaves_no_conversation_behind(chat, path):
    assert await chat(path, {"question": " \n "}) == (422, None)


@pytest.mark.needs_postgres
@pytest.mark.parametrize("path", ["chat", "chat/stream"])
@pytest.mark.parametrize("title", ["", "  "])
async def test_an_empty_document_title_means_every_document(chat, path, title):
    asked = {"question": " Liều metformin?\n", "document_title": title}
    assert await chat(path, asked) == (200, ["Liều metformin?", "500 mg."])


def test_a_rename_needs_a_name(client):
    resp = client.put(f"/on/api/sources/{UUID}", json={"title": {"a": 1}})
    assert resp.status_code == 422


@pytest.mark.parametrize(
    "method,path",
    [
        ("DELETE", "/documents/not-a-uuid"),
        ("GET", "/documents/not-a-uuid/graph-status"),
        ("DELETE", "/conversations/not-a-uuid"),
        ("GET", "/conversations/not-a-uuid/messages"),
        # The id of a source may be written like this, and no other one.
        ("GET", f"/on/api/notebooks/source:{UUID}"),
        ("GET", f"/on/api/sources?notebook_id=source:{UUID}"),
    ],
)
def test_non_uuid_document_id_is_404_not_500(client, method, path):
    # Used to reach Postgres and fail with InvalidTextRepresentation → 500.
    assert client.request(method, path).status_code == 404


@pytest.mark.parametrize("run, code, why", [
    ({"documents": [{"status": "ingested"}], "stopped_by": None}, 200, None),
    ({"documents": [{"status": "failed", "skip_reason": "cut off"}], "stopped_by": None}, 422, "cut off"),
    ({"documents": [{"status": "failed", "skip_reason": "away"}], "stopped_by": "away"}, 503, "away"),
    ({"documents": [], "stopped_by": None}, 415, "a.bin"),
], ids=["fine", "bad file", "server away", "unknown type"])
def test_an_upload_that_was_not_ingested_is_no_success(client, monkeypatch, run, code, why):
    """A folder reports its files one by one. For a single file, 200 would say that it is in."""
    async def fake_ingest_folder(_folder):
        return run

    monkeypatch.setattr(main, "ingest_folder", fake_ingest_folder)
    resp = client.post("/ingest/upload", files={"file": ("a.bin", io.BytesIO(b"hello"))})
    assert resp.status_code == code
    if why:
        assert why in resp.json()["detail"]


def test_upload_filename_cannot_escape_temp_dir(client, monkeypatch):
    seen = {}

    async def fake_ingest_folder(folder):
        import os

        seen["files"] = sorted(os.listdir(folder))
        return {"documents": [{"status": "ingested"}]}

    monkeypatch.setattr(main, "ingest_folder", fake_ingest_folder)
    resp = client.post(
        "/ingest/upload",
        files={"file": ("../../escaped.txt", io.BytesIO(b"hello"), "text/plain")},
    )
    assert resp.status_code == 200
    assert seen["files"] == ["escaped.txt"]
