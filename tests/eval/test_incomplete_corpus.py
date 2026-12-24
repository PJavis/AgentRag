"""An evaluation on a corpus that lacks documents measures the gap, not the system.

ingest_folder reports a file it could not ingest and goes on with the next one."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from scripts.eval import run_benchmark
from src.agentrag.eval.freshness import run_freshness_check
from src.agentrag.ingestion import pipeline


async def _gold_corpus() -> None:
    await run_benchmark._ingest_gold([SimpleNamespace(gold_contexts=["Metformin 500 mg.", "Paracetamol 1 g."])])


@pytest.mark.parametrize("prepare", [_gold_corpus, run_freshness_check])
async def test_an_evaluation_does_not_go_on_without_all_documents(monkeypatch, prepare):
    async def _one_failed(_folder):
        return {"status": "partial", "failed": 1, "total": 2}

    monkeypatch.setattr(pipeline, "ingest_folder", _one_failed)
    with pytest.raises(RuntimeError, match="1 of 2 documents"):
        await prepare()
