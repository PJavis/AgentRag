"""Facts and the memory of a chat are found where their ids are text.

`scripts/migrate_structmem_indices.py` let Elasticsearch guess the fields of the new indexes.
An id became a text, cut into words, and every question for the whole id found nothing: chat
got no facts of its documents and no memory of the conversation, and new facts were never
summed up, while the models went on being paid for them."""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

from src.agentrag.chat.structmem import ChatMemoryService
from src.agentrag.config import settings
from src.agentrag.ingestion.stores import elasticsearch_store
from src.agentrag.ingestion.stores.elasticsearch_store import ElasticsearchStore
from tests.search_index import SearchIndex

GROUP = "3F2c-41aa_Phac_do_suy_tim_pdf"


@pytest.fixture(params=["keyword", "text"])
def index(request, monkeypatch) -> SearchIndex:
    index = SearchIndex(mem=[], chat=[])
    if request.param == "text":
        index.as_text = {"mem", "chat"}
    monkeypatch.setattr(elasticsearch_store, "_SHARED_ES_CLIENT", index)
    monkeypatch.setattr(settings, "STRUCTMEM_INDEX", "mem")
    return index


async def test_the_facts_of_a_document(index):
    """Two files can share a group. Then a fact is of the document that it names, and one
    from before 2026-12-24 may be of either."""
    mine, namesake = str(uuid.uuid4()), str(uuid.uuid4())
    index.rows["mem"] = [
        {"kind": kind, "group_id": group, "chunk_position": 0, "consolidated": False, "content": what, **of}
        for group, what, of in ((GROUP, "older", {}), (GROUP, "mine", {"document_id": mine}),
                                (GROUP, "namesake", {"document_id": namesake}), ("other_pdf", "other", {}))
        for kind in ("entry", "synthesis")]
    store = ElasticsearchStore()
    found = [
        await store.search_entries([0.1], "liều", [GROUP], 5, [mine]),
        await store.search_synthesis([0.1], "liều", [GROUP], 5, [mine]),
        await store.get_unconsolidated_entries(GROUP, mine),
        await store.get_entries_by_chunk_position(GROUP, mine, [0]),
    ]
    assert [[hit["content"] for hit in hits] for hits in found] == [["older", "mine"]] * 4


async def test_the_memory_of_a_chat(index):
    chat = str(uuid.uuid4())
    index.rows["chat"] = [{"kind": "entry", "conversation_id": c, "consolidated": False, "content": c}
                          for c in (chat, str(uuid.uuid4()))]
    memory = ChatMemoryService.__new__(ChatMemoryService)  # its own clients are not needed
    memory._es, memory._index, memory._index_ready = index, "chat", True

    async def embed(texts):
        return [[0.1] for _ in texts]

    memory._embedder = SimpleNamespace(embed=embed)
    summed_up = []

    async def llm_json(_system, prompt):
        summed_up.append(prompt)
        return {}

    memory._llm_json = llm_json
    index.update = index._nothing

    assert [hit["content"] for hit in await memory.retrieve(chat, "liều")] == [chat]
    assert await memory.count_unconsolidated(chat) == 1
    await memory.consolidate(chat, "turn")
    assert len(summed_up) == 1 and chat in summed_up[0]
