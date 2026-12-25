"""The summary of a whole book is made from the whole book."""
from __future__ import annotations

import json
import re

import pytest

from src.agentrag.generation import summary_service
from src.agentrag.generation.summary_service import SummaryService

PAGES = 1000


@pytest.mark.parametrize("streamed", [True, False])
async def test_every_page_of_a_book_reaches_the_model(monkeypatch, streamed):
    """The parts of a long document got wider, up to 41 pages, but the model was given the first
    24,000 characters of each: 496 of 1000 pages, under headings that named all of them."""
    sent: list[str] = []

    class _Passages:
        async def fetch_all_segments(self, _title):
            return [{"content": f"<{n}>".ljust(1250, "x"), "page_start": n, "page_end": n} for n in range(1, PAGES + 1)]

    class _Model:
        async def json_response(self, *, user_prompt, **_kw):
            sent.append(json.loads(user_prompt)["content"])
            return {"heading": "h", "summary": "s"}, 1.0

    monkeypatch.setattr(summary_service, "ElasticsearchStore", _Passages)
    monkeypatch.setattr(summary_service, "LLMGateway", _Model)
    service = SummaryService()
    if streamed:
        parts = [part async for kind, part in service.iter_sections("Sách.pdf") if kind == "section"]
    else:
        parts = (await service.generate_full("Sách.pdf"))["sections"]

    assert [int(n) for text in sent for n in re.findall(r"<(\d+)>", text)] == list(range(1, PAGES + 1))
    assert max(map(len, sent)) < 25_000  # no part is too long for a model
    assert [(p["page_start"], p["page_end"]) for p in parts][::len(parts) - 1] == [(1, parts[0]["page_end"]), (parts[-1]["page_start"], PAGES)]
