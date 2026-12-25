"""The models a reader can pick in the chat are those that can answer.

LLM_TASK_MODEL_MAP names DeepSeek models as shipped, and the picker offered them without a key and
with routing switched off. Every question to one ended with "DEEPSEEK_API_KEY required"."""
from __future__ import annotations

import json
import uuid
from pathlib import Path

import httpx
import pytest
from dotenv import dotenv_values

import main
from src.agentrag.adapter.routers import chat
from src.agentrag.agent import followups
from src.agentrag.agent.llm import AgentLLM
from src.agentrag.chat.history import ConversationStore
from src.agentrag.config import settings
from src.agentrag.database.models import Document, Project

SHIPPED = dotenv_values(Path(__file__).parents[2] / ".env.example")
DEFAULT = "qwen2.5:14b-instruct"
KEYS = ("OPENAI_API_KEY", "DEEPSEEK_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY")
MAP = {"classify": "llama3.2:3b", "answer": "deepseek-v4-flash", "plan": "gpt-4o", "summary": "gemini-2.5-pro",
       "eval_judge": "claude-haiku-4-5"}


@pytest.fixture
def shipped(monkeypatch):
    """The settings of .env.example that decide on the models."""
    for key in KEYS:
        monkeypatch.setattr(settings, key, None)
    monkeypatch.setattr(settings, "AUTH_ENABLED", False)
    monkeypatch.setattr(settings, "AGENT_PROVIDER", SHIPPED["AGENT_PROVIDER"])
    monkeypatch.setattr(settings, "AGENT_MODEL", SHIPPED["AGENT_MODEL"])
    monkeypatch.setattr(settings, "LLM_ROUTING_ENABLED", False)
    monkeypatch.setattr(settings, "LLM_TASK_MODEL_MAP", SHIPPED["LLM_TASK_MODEL_MAP"])


@pytest.fixture
async def ui():
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://t/on/api") as ui:
        yield ui


async def _offered(ui) -> list[str]:
    return [m["name"] for m in (await ui.get("/models", params={"type": "language"})).json()]


async def test_without_a_key_only_the_default_model_is_offered(shipped, ui):
    assert await _offered(ui) == [DEFAULT]


@pytest.mark.parametrize("routing", [False, True])
@pytest.mark.parametrize("key, callable_with_it", [
    ("DEEPSEEK_API_KEY", ["deepseek-v4-flash"]),
    ("OPENAI_API_KEY", ["deepseek-v4-flash", "gpt-4o"]),  # DeepSeek falls back to this key
    ("GEMINI_API_KEY", ["gemini-2.5-pro"]),
    ("ANTHROPIC_API_KEY", []),  # for the judge of scripts/eval
])
async def test_a_key_offers_the_models_of_its_provider(shipped, ui, monkeypatch, key, callable_with_it, routing):
    monkeypatch.setattr(settings, "LLM_TASK_MODEL_MAP", json.dumps(MAP))
    monkeypatch.setattr(settings, "LLM_ROUTING_ENABLED", routing)
    monkeypatch.setattr(settings, key, "k")
    offered = await _offered(ui)
    default = "deepseek-v4-flash" if routing else DEFAULT  # with routing, the task map names the answer model
    assert offered[0] == default
    assert {*offered} == {default, *callable_with_it}
    for name in callable_with_it:
        assert AgentLLM(model_override=name).api_key == "k"


@pytest.mark.needs_postgres
@pytest.mark.parametrize("key, used", [(None, None), ("k", "deepseek-v4-pro")])
async def test_a_pick_that_cannot_answer_counts_as_no_pick(shipped, ui, db, monkeypatch, key, used):
    """Chats that were begun with such a pick on an earlier version have it stored: it had no effect there."""
    asked = []

    class _Agent:
        async def chat(self, *, model_override, **_kw):
            asked.append(model_override)
            return {"answer": "500 mg."}

        async def chat_stream(self, *, model_override, **_kw):
            asked.append(model_override)
            yield 'event: done\ndata: {"answer": "500 mg."}\n\n'

    async def direct(*, model, **_kw):
        asked.append(model)
        return "500 mg.", [], [], []

    async def no_suggestions(**_kw):
        return []

    monkeypatch.setattr(chat, "get_agent_service", _Agent)
    monkeypatch.setattr(chat, "_direct_rag", direct)
    monkeypatch.setattr(followups, "generate_followups", no_suggestions)
    monkeypatch.setattr(settings, "CHAT_STRUCTMEM_ENABLED", False)
    monkeypatch.setattr(settings, "DEEPSEEK_API_KEY", key)
    pick = "task::deepseek::deepseek-v4-pro"
    async with db() as s:
        project = Project(name="p")
        s.add(project)
        await s.flush()
        document = Document(project_id=project.id, title="Metformin.pdf", source_type="pdf")
        s.add(document)
        await s.commit()
    conversation = await ConversationStore().create_conversation(
        extra_metadata={"notebook_id": str(uuid.uuid4()), "model_override": pick})
    session = conversation["conversation_id"]
    body = {"session_id": session, "message": "Liều?", "model_override": pick}

    await ui.post("/chat/execute-stream", json=body)
    messages = (await ui.post("/chat/execute", json=body)).json()["messages"]
    await ui.post("/chat/regenerate", json={**body, "assistant_message_id": messages[-1]["id"]})
    await ui.post(f"/sources/{document.id}/chat/sessions/{session}/messages", json=body)
    assert asked == [used] * 4
    # The picker shows what answers.
    for chats in ("/chat", f"/sources/{document.id}/chat"):
        assert (await ui.get(f"{chats}/sessions/{session}")).json()["model_override"] == (pick if used else None)
