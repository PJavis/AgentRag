"""People rename a document right after uploading it, while the background jobs still run.

What the jobs wrote afterwards carried the title from their arguments, so an answer
cited "scan_0412", a source that no longer existed under that name. A later rename
did not repair it: facts have no document id and are found by the old title.
"""
from __future__ import annotations

import pytest

from src.agentrag.database.models import Document
from src.agentrag.graph import consolidation_jobs, graph_jobs
from src.agentrag.ingestion import raptor
from src.agentrag.ingestion.enrich_jobs import EnrichJob, process_enrich_job
from tests.services.test_deleted_during_ingest import (  # noqa: F401
    RECORD,
    _extract_facts,
    _Extractor,
    indexed,
    memory,
)
from tests.services.test_reingest_in_place import FakeES, _Embedder

pytestmark = pytest.mark.needs_postgres


@pytest.fixture
def rename(db, indexed):  # noqa: F811
    async def _rename():
        async with db() as s:
            (await s.get(Document, indexed)).title = "Phác đồ suy thận"
            await s.commit()

    return _rename


@pytest.mark.parametrize("renamed", ["while they are extracted", "while they are embedded"])
async def test_facts_carry_the_new_name(db, indexed, memory, rename, monkeypatch, tmp_path, renamed):  # noqa: F811
    class _Renamed(_Embedder):
        async def embed(self, texts):
            await rename()
            return await super().embed(texts)

    if renamed == "while they are extracted":
        _Extractor.meanwhile = rename
    else:
        monkeypatch.setattr(graph_jobs, "build_embedding_provider", lambda _s: _Renamed())
    await _extract_facts(db, indexed, tmp_path)
    assert [f["document_title"] for f in memory.facts] == ["Phác đồ suy thận"]


async def test_conclusions_from_the_facts_carry_the_new_name(db, indexed, memory, rename, monkeypatch):  # noqa: F811
    async def _synthesis(**kw):
        await rename()
        return [{"content": "Chỉnh liều theo chức năng thận.", "group_id": kw["group_id"], "document_title": "scan_0412"}]

    monkeypatch.setattr(consolidation_jobs, "_run_synthesis", _synthesis)
    memory.facts = [{"group_id": "g", "content": "eGFR 11", "document_title": "scan_0412"}]
    await consolidation_jobs.process_consolidation_job(consolidation_jobs.ConsolidationJob(
        group_id="g", document_id=indexed, trigger_chunk_count=1))
    assert memory.facts[-1]["document_title"] == "Phác đồ suy thận"


async def test_summaries_carry_the_new_name(indexed, rename, monkeypatch):  # noqa: F811
    class _Store(FakeES):
        async def fetch_leaf_segments(self, _document_id):
            return [{"_id": "s1", "content": RECORD, "embedding": [0.0]}]

        async def delete_summary_nodes(self, _document_id):
            pass

    class _Raptor:
        def __init__(self, *_a):
            pass

        async def build(self, _leaves, _title):
            await rename()
            return [{"content": "Tóm tắt phác đồ."}]

    monkeypatch.setattr(raptor, "RaptorBuilder", _Raptor)
    await process_enrich_job(
        EnrichJob(document_id=str(indexed), title="scan_0412", content_hash="v1", contextualize=False),
        es_store=_Store(), embedder=_Embedder(), gateway=object())
    assert FakeES.titles == {"Phác đồ suy thận"}
