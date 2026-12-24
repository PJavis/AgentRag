"""The Insights tab of a source. Whatever the user picked, the summary ran, and
the list stayed empty: two leftover routes in sources.py answered first."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

import httpx
import pytest

import main
from src.agentrag.adapter.db import AdapterSourceInsight, AdapterTransformation
from src.agentrag.config import settings
from src.agentrag.database.models import Document, Project, Segment
from src.agentrag.services import document_service, llm_gateway

pytestmark = pytest.mark.needs_postgres


@pytest.fixture(autouse=True)
def no_login(monkeypatch):
    monkeypatch.setattr(settings, "AUTH_ENABLED", False)


@pytest.fixture
def prompts(monkeypatch):
    """The system prompts the model was called with."""
    sent: list[str] = []

    class _Gateway:
        async def text_response(self, *, system_prompt, user_prompt, task):
            sent.append(system_prompt)
            return f"Kết quả của: {system_prompt}"

    monkeypatch.setattr(llm_gateway, "LLMGateway", _Gateway)
    return sent


@pytest.fixture
async def ui():
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://t/on/api") as client:
        yield client


@pytest.fixture
async def picked(db) -> tuple[str, AdapterTransformation]:
    """A source with a text, and the transformation to run on it."""
    async with db() as s:
        project = Project(name="p")
        s.add(project)
        await s.flush()
        doc = Document(id=uuid.uuid4(), project_id=project.id, title="Phác đồ", source_type="pdf")
        picked = AdapterTransformation(name=f"key_points_{uuid.uuid4().hex}", prompt="Nêu các ý chính.")
        s.add_all([doc, picked])
        await s.flush()
        s.add(Segment(document_id=doc.id, content="Metformin 500 mg.", position=0, segment_type="text"))
        await s.commit()
        return str(doc.id), picked


async def test_the_picked_transformation_runs_and_its_result_is_listed(ui, prompts, picked):
    source, transformation = picked
    created = await ui.post(f"/sources/{source}/insights", json={"transformation_id": str(transformation.id)})
    listed = (await ui.get(f"/sources/{source}/insights")).json()
    shown = next(s for s in (await ui.get("/sources", params={"limit": 200})).json() if s["id"] == source)
    unknown = await ui.post(f"/sources/{source}/insights", json={"transformation_id": str(uuid.uuid4())})

    assert prompts == ["Nêu các ý chính."]
    assert [(i["id"], i["content"]) for i in listed] == [(created.json()["id"], "Kết quả của: Nêu các ý chính.")]
    assert shown["insights_count"] == 1
    assert unknown.status_code == 404


async def test_the_newest_of_two_insights_of_one_type_is_renewed(db, ui, prompts, picked):
    """Two copies of a document that are merged both bring theirs. From then on the
    insight could not be made again: a 500, after the model had been paid."""
    source, transformation = picked
    async with db() as s:
        s.add_all(AdapterSourceInsight(source_id=uuid.UUID(source), insight_type=transformation.name, content=text,
                                       created_at=datetime(2026, 1, day, tzinfo=timezone.utc))
                  for day, text in ((2, "bản mới"), (1, "bản cũ")))
        await s.commit()
    renewed = await ui.post(f"/sources/{source}/insights", json={"transformation_id": str(transformation.id)})
    listed = (await ui.get(f"/sources/{source}/insights")).json()
    assert [i["content"] for i in listed] == ["Kết quả của: Nêu các ý chính.", "bản cũ"]
    assert renewed.json()["id"] == listed[0]["id"]


async def test_a_source_that_is_deleted_while_the_model_writes(ui, monkeypatch, picked):
    """The answer was a bare 500."""
    source, transformation = picked

    class _Gateway:
        async def text_response(self, **_kw):
            assert (await ui.delete(f"/sources/{source}")).status_code == 200
            return "Tóm tắt"

    monkeypatch.setattr(llm_gateway, "LLMGateway", _Gateway)
    monkeypatch.setattr(document_service, "_clear_search_index", _nothing_left)
    answer = await ui.post(f"/sources/{source}/insights", json={"transformation_id": str(transformation.id)})
    assert (answer.status_code, answer.json()["detail"]) == (404, "Source not found")


async def _nothing_left(_refs, _others, *, must):
    return {}
