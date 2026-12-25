import asyncio

import pytest

from src.agentrag.ingestion import pipeline
from src.agentrag.ingestion.pipeline import _build_and_index_raptor


@pytest.fixture(autouse=True)
def renamed(monkeypatch):
    """Somebody renames the document while the summaries are written."""
    async def _current_title(_document_id, _otherwise):
        return "New name"

    monkeypatch.setattr(pipeline, "current_title", _current_title)


class _Store:
    def __init__(self):
        self.indexed = None
        self.title = None
        self.document_id = None

    async def index_segments(self, chunks, title, document_id=None):  # noqa: ANN001
        self.indexed = chunks
        self.title = title
        self.document_id = document_id


class _Builder:
    async def build(self, leaves, title):  # noqa: ANN001
        return [{"content": "S", "content_hash": "s1", "embedding": [1.0],
                 "node_level": 1, "segment_type": "raptor_summary"}]


def test_indexes_summary_nodes_when_builder_returns_them():
    store = _Store()
    leaves = [{"content": "x", "embedding": [1.0]}]
    asyncio.run(_build_and_index_raptor(_Builder(), store, leaves, "Doc", document_id="D1"))
    assert store.indexed and store.indexed[0]["segment_type"] == "raptor_summary"
    # Summaries are scoped like their leaves: by the document's id.
    assert store.document_id == "D1"
    assert store.title == "New name"


def test_no_index_when_builder_returns_empty():
    store = _Store()

    class _Empty:
        async def build(self, leaves, title):  # noqa: ANN001
            return []

    asyncio.run(_build_and_index_raptor(_Empty(), store, [{"content": "x"}], "Doc"))
    assert store.indexed is None
