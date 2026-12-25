"""A mindmap is kept for a day, but not longer than what it was made from.

It was found by the title alone: after a document had been deleted or read
again, the old mindmap was still given out.
"""
from __future__ import annotations

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from src.agentrag.generation import mindmap_service
from src.agentrag.generation.mindmap_service import MindmapService


class _Valkey:
    def __init__(self):
        self.up, self.kept = True, {}

    async def get(self, key):
        if not self.up:
            raise RedisConnectionError("gone")
        return self.kept.get(key)

    async def set(self, key, value, ex):
        if not self.up:
            raise RedisConnectionError("gone")
        assert ex <= 24 * 3600
        self.kept[key] = value


@pytest.fixture
def corpus(monkeypatch):
    """The indexed passages of one document, and the marker that changes with them."""
    state = {"version": "1", "passages": [{"content": "Metformin 500 mg"}], "valkey": _Valkey()}

    async def passages(_self, _title, _focus):
        return state["passages"]

    async def model(_self, system_prompt, user_prompt, task):
        return {"mermaid": user_prompt, "concepts": []}, None

    monkeypatch.setattr(MindmapService, "_client", classmethod(lambda _cls: state["valkey"]))
    monkeypatch.setattr(MindmapService, "_fetch_chunks", passages)
    monkeypatch.setattr(mindmap_service.LLMGateway, "json_response", model)
    monkeypatch.setattr(mindmap_service, "get_corpus_version", lambda: state["version"], raising=False)
    return state


async def test_it_is_made_once_while_nothing_changes(corpus):
    assert not (await MindmapService().generate("Metformin"))["cached"]
    assert (await MindmapService().generate("Metformin"))["cached"]


async def test_nothing_of_a_deleted_document_is_given_out(corpus):
    await MindmapService().generate("Metformin")
    corpus.update(version="2", passages=[])
    assert "500 mg" not in str(await MindmapService().generate("Metformin"))


async def test_nothing_is_kept_when_the_state_of_the_documents_is_unknown(corpus):
    corpus["version"] = None
    await MindmapService().generate("Metformin")
    assert corpus["valkey"].kept == {}


async def test_it_is_kept_again_when_valkey_is_back(corpus):
    corpus["valkey"].up = False
    assert not (await MindmapService().generate("Metformin"))["cached"]
    corpus["valkey"].up = True
    await MindmapService().generate("Metformin")
    assert (await MindmapService().generate("Metformin"))["cached"]
