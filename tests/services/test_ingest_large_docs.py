"""A big upload must not cost a corpus pass of LLM calls or look stuck.

A 5.9k-row workbook became 4,618 search chunks; contextual retrieval made one
DeepSeek call per chunk, 4 at a time (~1 h), while the upload sat on
"pending" with no progress, and RAPTOR would have summarised the table rows.
"""
from __future__ import annotations

import asyncio
import inspect
from types import SimpleNamespace

import pytest
from elasticsearch import ApiError

from src.agentrag.config import settings
from src.agentrag.ingestion import pipeline
from src.agentrag.ingestion.contextualizer import Contextualizer
from src.agentrag.ingestion.stores import elasticsearch_store
from src.agentrag.ingestion.stores.elasticsearch_store import ElasticsearchStore
from tests.search_index import SearchIndex
from tests.services.test_reingest_in_place import ingest  # noqa: F401


def test_spreadsheets_skip_contextualize(monkeypatch):
    monkeypatch.setattr(pipeline.settings, "CONTEXTUAL_MAX_CHUNKS", 1500)
    assert pipeline._contextualize_skip_reason("excel", 10) == "spreadsheet"
    assert pipeline._contextualize_skip_reason("csv", 10) == "spreadsheet"


def test_chunk_cap_skips_only_above_the_limit(monkeypatch):
    monkeypatch.setattr(pipeline.settings, "CONTEXTUAL_MAX_CHUNKS", 1500)
    assert pipeline._contextualize_skip_reason("pdf", 1500) is None
    assert "1501 chunks" in pipeline._contextualize_skip_reason("pdf", 1501)
    monkeypatch.setattr(pipeline.settings, "CONTEXTUAL_MAX_CHUNKS", 0)  # 0 = no cap
    assert pipeline._contextualize_skip_reason("pdf", 10**6) is None


def test_raptor_is_not_built_for_spreadsheets():
    src = inspect.getsource(pipeline.ingest_folder)
    assert "settings.RAPTOR_ENABLED and source_type not in _EXCEL_SOURCE_TYPES" in src


class _SlowGateway:
    def __init__(self):
        self.active = 0
        self.peak = 0

    async def text_response(self, system_prompt, user_prompt, task="general"):  # noqa: ANN001
        self.active += 1
        self.peak = max(self.peak, self.active)
        await asyncio.sleep(0.01)
        self.active -= 1
        return "ctx"


def test_concurrency_comes_from_the_setting(tmp_path, monkeypatch):
    from src.agentrag.ingestion import contextualizer as mod

    monkeypatch.setattr(mod.settings, "CONTEXTUAL_CONCURRENCY", 16)
    gw = _SlowGateway()
    chunks = [{"content": f"c{i}", "content_hash": f"h{i}"} for i in range(40)]
    asyncio.run(Contextualizer(gw, cache_dir=str(tmp_path)).contextualize_chunks("doc", chunks, "T"))
    assert gw.peak == 16  # was hard-wired to max(EMBEDDING_BATCH_SIZE // 4, 4)


def test_progress_is_reported_and_ends_at_total(tmp_path, monkeypatch):
    from src.agentrag.ingestion import contextualizer as mod

    monkeypatch.setattr(mod.settings, "CONTEXTUAL_CONCURRENCY", 8)
    seen: list[tuple[int, int]] = []

    async def on_progress(done, total):
        seen.append((done, total))

    chunks = [{"content": f"c{i}", "content_hash": f"h{i}"} for i in range(30)]
    asyncio.run(
        Contextualizer(_SlowGateway(), cache_dir=str(tmp_path)).contextualize_chunks(
            "doc", chunks, "T", on_progress=on_progress
        )
    )
    assert seen and seen[-1] == (30, 30)
    assert all(t == 30 for _, t in seen)


def test_a_failing_progress_callback_does_not_break_ingest(tmp_path):
    async def boom(done, total):
        raise RuntimeError("db down")

    chunks = [{"content": "c", "content_hash": "h"}]
    out = asyncio.run(
        Contextualizer(_SlowGateway(), cache_dir=str(tmp_path)).contextualize_chunks(
            "doc", chunks, "T", on_progress=boom
        )
    )
    assert out[0]["context_text"] == "ctx"


def _doc(**kw):
    base = dict(id="d", title="t", source_type="excel", graph_status="pending",
                graph_total_chunks=0, graph_processed_chunks=0, graph_failed_chunks=0,
                parse_total_pages=0, parse_done_pages=0, graph_last_error=None,
                created_at=None, updated_at=None)
    base.update(kw)
    return SimpleNamespace(**base)


def test_activity_panel_shows_real_pipeline_stages():
    # It filtered on "processing"/"queued", which nothing sets: a document being
    # parsed or enriched vanished from the panel while it was working.
    from src.agentrag.adapter.routers import activity

    row = activity._doc_progress_row(_doc(graph_status="parsing", parse_total_pages=200, parse_done_pages=50))
    assert row["graph_status"] == "processing" and row["stage"] == "parsing"
    assert (row["chunks_done"], row["chunks_total"], row["progress_pct"]) == (50, 200, 25.0)
    row = activity._doc_progress_row(_doc(graph_status="enriching", graph_total_chunks=10, graph_processed_chunks=5))
    assert row["graph_status"] == "processing" and row["progress_pct"] == 50.0
    assert activity._doc_progress_row(_doc(graph_status="done_partial"))["graph_status"] == "done"
    for stage in ("pending", "parsing", "searchable", "enriching", "failed"):
        assert stage in activity._ACTIVE_STAGES


def test_spreadsheets_skip_structmem_extraction():
    # 1,163 extract calls for one workbook; the doc goes straight to done.
    src = inspect.getsource(pipeline.ingest_folder)
    assert "settings.STRUCTMEM_SKIP_SPREADSHEETS and source_type in _EXCEL_SOURCE_TYPES" in src
    # STRUCTMEM_ENABLED=false used to change nothing here.
    assert "skip_graph = not settings.STRUCTMEM_ENABLED or (" in src
    assert 'if mode == "async" and not skip_graph:' in src
    assert src.index("if skip_graph:") < src.index('elif mode == "sync":')


async def test_a_skeleton_showing_progress_is_still_populated():
    # Progress flips the upload's skeleton to "parsing". The save step only
    # recognised "pending" skeletons, so it answered "skipped" and nothing was
    # indexed (caught live: job done in 29 s, 0 segments).
    from src.agentrag.ingestion.stores.postgres_store import PostgresStore

    skeleton = SimpleNamespace(id="d1", content_hash="h", graph_status="parsing",
                               title="t", source_type="excel")

    class Result:
        def __init__(self, docs=None):
            self.docs = docs

        def scalars(self):
            return self

        def all(self):
            return self.docs

        def scalar_one_or_none(self):
            return None  # no segments yet

    class Session:
        def __init__(self):
            self.n = 0
            self.added = []

        async def execute(self, stmt):
            self.n += 1
            return Result([skeleton] if self.n == 1 else None)

        async def scalars(self, _notebooks):
            return []

        async def flush(self):
            pass

        async def commit(self):
            pass

        def add(self, obj):
            self.added.append(obj)

    session = Session()
    doc_id, status = await PostgresStore().save_document_and_segments(
        session,
        {"source_id": "d1/x.xlsx", "content_hash": "h", "title": "t", "source_type": "excel"},
        [{"content": "c", "content_hash": "c1", "segment_type": "text",
          "section_path": "", "position": 0, "metadata": {}}],
        project_id="p",
    )
    assert (doc_id, status) == ("d1", "ingested")
    assert len(session.added) == 1


async def test_an_interrupted_run_is_repopulated_on_retry():
    # Cut off after the save committed (row pending/parsing WITH segments): the
    # ARQ retry must re-index, not answer "skipped" and leave the row stuck.
    from src.agentrag.ingestion.stores.postgres_store import PostgresStore

    row = SimpleNamespace(id="d1", content_hash="h", graph_status="parsing",
                          title="t", source_type="excel")

    class Result:
        def scalars(self):
            return self

        def all(self):
            return [row]

        def scalar_one_or_none(self):
            return object()  # segments already exist

    class Session:
        added: list = []

        async def execute(self, stmt):
            return Result()

        async def scalars(self, _notebooks):
            return []

        async def flush(self):
            pass

        async def commit(self):
            pass

        def add(self, obj):
            self.added.append(obj)

    _, status = await PostgresStore().save_document_and_segments(
        Session(),
        {"source_id": "d1/x.xlsx", "content_hash": "h", "title": "t", "source_type": "excel"},
        [{"content": "c", "content_hash": "c1", "segment_type": "text",
          "section_path": "", "position": 0, "metadata": {}}],
        project_id="p",
    )
    assert status == "ingested"


async def test_a_finished_document_is_still_skipped():
    from src.agentrag.ingestion.stores.postgres_store import PostgresStore

    row = SimpleNamespace(id="d1", content_hash="h", graph_status="done", title="t", source_type="pdf")

    class Result:
        def scalars(self):
            return self

        def all(self):
            return [row]

        def scalar_one_or_none(self):
            return object()  # it has segments

    class Session:
        async def execute(self, stmt):
            return Result()

        async def scalars(self, _notebooks):
            return []

    _, status = await PostgresStore().save_document_and_segments(
        Session(), {"source_id": "a.pdf", "content_hash": "h"}, [], project_id="p"
    )
    assert status == "skipped"


class _Elasticsearch(SearchIndex):
    """Refuses a large request, and a delete by query does not see what was written since the
    last refresh. `answers`: what it does with the next requests that write."""

    def __init__(self):
        super().__init__(seg=[], mem=[])
        self.unseen, self.answers = [], []

    async def bulk(self, *, body, refresh=False):
        writes = "delete" not in body[0]
        answer = self.answers.pop(0) if writes and self.answers else None
        if len(body) > 2 * 1000 or answer == "fails":
            raise ApiError("413", SimpleNamespace(status=413), None)
        await super().bulk(body=body)
        ids = [next(iter(action.values()))["_id"] for action in body[::2]] if writes else []
        self.unseen = [] if refresh else self.unseen + ids
        if answer == "refuses one":
            return {"errors": True, "items": [{"index": {"_id": ids[0], "status": 429, "error": {"reason": "too busy"}}}]}
        return {"errors": False}

    async def delete_by_query(self, *, index, **kw):
        unseen = [row for row in self.rows.get(index, []) if row["_id"] in self.unseen]
        result = await super().delete_by_query(index=index, **kw)
        self.rows[index] += [row for row in unseen if row not in self.rows[index]]
        return result


@pytest.fixture
def elasticsearch(monkeypatch) -> _Elasticsearch:
    index = _Elasticsearch()
    monkeypatch.setattr(elasticsearch_store, "_SHARED_ES_CLIENT", index)
    monkeypatch.setattr(settings, "ELASTICSEARCH_INDEX_NAME", "seg")
    monkeypatch.setattr(settings, "STRUCTMEM_INDEX", "mem")
    return index


async def test_a_book_is_indexed_in_several_requests(elasticsearch):
    """It was read and embedded completely, and then failed with "ApiError(413, 'None')"."""
    store = ElasticsearchStore()
    await store.index_segments([{"content": str(n), "embedding": [0.0]} for n in range(1700)], "Dược thư")
    await store.index_entries([{"_id": str(n), "content": str(n), "embedding": [0.0]} for n in range(1700)])
    for index in ("seg", "mem"):
        assert [row["content"] for row in elasticsearch.rows[index]] == [str(n) for n in range(1700)]
    changed = [(row["_id"], {"context_text": "c"}) for row in elasticsearch.rows["seg"]]
    assert await store.update_segments(changed) == 0
    assert all(row["context_text"] == "c" for row in elasticsearch.rows["seg"])
    assert elasticsearch.unseen == []


@pytest.mark.needs_postgres
@pytest.mark.parametrize("answer", ["fails", "refuses one"])
async def test_nothing_is_found_of_a_book_that_was_indexed_in_part(ingest, elasticsearch, monkeypatch, answer):  # noqa: F811
    class _Pages:
        def __init__(self, **_kw):
            pass

        def chunk(self, content, metadata=None):
            return [{"content": f"{content} {n}", "content_hash": str(n), "segment_type": "text", "section_path": "",
                     "position": n, "metadata": {}} for n in range(1200)]

    monkeypatch.setattr(pipeline, "ElasticsearchStore", ElasticsearchStore)
    monkeypatch.setattr(pipeline, "HybridChunker", _Pages)
    await ingest(ingest.old)
    elasticsearch.answers = [None, answer]
    failed = await ingest(ingest.new)
    assert (failed["status"], elasticsearch.rows["seg"]) == ("failed", [])
    assert ("too busy" if answer == "refuses one" else "413") in failed["skip_reason"]

    elasticsearch.answers = []
    assert (await ingest(ingest.new))["status"] == "ingested"
    assert [row["content"] for row in elasticsearch.rows["seg"]] == [f"{ingest.new} {n}" for n in range(1200)]
