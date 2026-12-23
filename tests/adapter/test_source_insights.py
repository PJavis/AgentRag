"""The Insights tab of a source. Whatever the user picked, the summary ran, and
the list stayed empty: two leftover routes in sources.py answered first."""
from __future__ import annotations

import uuid

import httpx
import pytest

import main
from src.agentrag.adapter.db import AdapterTransformation
from src.agentrag.config import settings
from src.agentrag.database.models import Document, Project, Segment
from src.agentrag.services import llm_gateway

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


async def test_the_picked_transformation_runs_and_its_result_is_listed(db, prompts):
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
        source, transformation = str(doc.id), str(picked.id)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://t/on/api") as ui:
        created = await ui.post(f"/sources/{source}/insights", json={"transformation_id": transformation})
        listed = (await ui.get(f"/sources/{source}/insights")).json()
        shown = next(s for s in (await ui.get("/sources", params={"limit": 200})).json() if s["id"] == source)
        unknown = await ui.post(f"/sources/{source}/insights", json={"transformation_id": str(uuid.uuid4())})

    assert prompts == ["Nêu các ý chính."]
    assert [(i["id"], i["content"]) for i in listed] == [(created.json()["id"], "Kết quả của: Nêu các ý chính.")]
    assert shown["insights_count"] == 1
    assert unknown.status_code == 404
