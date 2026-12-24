"""An evaluation on a corpus that lacks documents measures the gap, not the system.

ingest_folder reports a file it could not ingest and goes on with the next one."""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

from scripts.eval import run_benchmark
from src.agentrag.config import settings
from src.agentrag.eval.freshness import run_freshness_check
from src.agentrag.ingestion import pipeline
from src.agentrag.worker import pool
from tests.services.test_reingest_in_place import FakeES, ingest  # noqa: F401


async def _gold_corpus() -> None:
    await run_benchmark._ingest_gold([SimpleNamespace(gold_contexts=["Metformin 500 mg.", "Paracetamol 1 g."])])


@pytest.mark.parametrize("prepare", [_gold_corpus, run_freshness_check])
async def test_an_evaluation_does_not_go_on_without_all_documents(monkeypatch, prepare):
    async def _one_failed(_folder):
        return {"status": "partial", "failed": 1, "total": 2}

    monkeypatch.setattr(pipeline, "ingest_folder", _one_failed)
    with pytest.raises(RuntimeError, match="1 of 2 documents"):
        await prepare()


@pytest.mark.needs_postgres
async def test_an_evaluation_puts_nothing_into_the_queue(db, ingest, monkeypatch):  # noqa: F811
    """The scripts have no connection to it, and so every document counted as failed. With one
    the worker of the app would get the facts, and write them into the index of the app."""
    monkeypatch.setattr(pipeline, "get_pool", pool.get_pool)
    monkeypatch.setattr(pool, "_pool", None)
    passage = f"Metformin 500 mg, uống hai lần mỗi ngày trong bữa ăn, tăng liều sau hai tuần. {uuid.uuid4()}"
    await run_benchmark._ingest_gold([SimpleNamespace(gold_contexts=[passage])])
    assert [text for _, text in FakeES.rows] == [passage]
    assert settings.STRUCTMEM_ENABLED
