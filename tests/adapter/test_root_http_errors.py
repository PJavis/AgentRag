"""Root routes signal bad input with HTTP status codes, not {"error": ...} + 200.

A 200 with an error body was counted as success by an eval run (19 rejected calls
reported as "19 answered, 0 failed").
"""
from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient

import main
from src.agentrag.config import settings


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
        ("/chat", {"question": "a", "conversation_id": "x"}, "conversation_id"),
        ("/chat/stream", {}, "question"),
        ("/search", {}, "query"),
        ("/search", {"query": "a", "top_k": "many"}, "top_k"),
        ("/search", {"query": "a", "top_k": 0}, "top_k"),
        ("/ingest/folder", {}, "folder_path"),
        ("/ingest/folder", {"folder_path": 7}, "folder_path"),
        ("/ingest/folder", {"folder_path": "/x", "graph_ingest_mode": "later"}, "graph_ingest_mode"),
        ("/generate/mindmap", {"document_title": "a", "max_depth": "deep"}, "max_depth"),
        ("/generate/summary", {"document_title": "a", "style": "poem"}, "style"),
        ("/conversations", {"metadata": "x"}, "metadata"),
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
    ],
)
def test_non_uuid_document_id_is_404_not_500(client, method, path):
    # Used to reach Postgres and fail with InvalidTextRepresentation → 500.
    assert client.request(method, path).status_code == 404


def test_upload_filename_cannot_escape_temp_dir(client, monkeypatch):
    seen = {}

    async def fake_ingest_folder(folder):
        import os

        seen["files"] = sorted(os.listdir(folder))
        return {"ok": True}

    monkeypatch.setattr(main, "ingest_folder", fake_ingest_folder)
    resp = client.post(
        "/ingest/upload",
        files={"file": ("../../escaped.txt", io.BytesIO(b"hello"), "text/plain")},
    )
    assert resp.status_code == 200
    assert seen["files"] == ["escaped.txt"]
