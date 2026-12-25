"""What the memory of a chat holds after its answers were replaced.

Regenerate deleted an answer, and the facts drawn from it stayed: the next question was
answered with "metformin can be used at an eGFR of 20" from the answer that was gone, and
nothing of the one on the screen."""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace

import httpx
import pytest

import main
from src.agentrag.adapter.routers import chat
from src.agentrag.agent import followups
from src.agentrag.agent import graph_service as gs
from src.agentrag.chat import structmem
from src.agentrag.chat.history import ConversationStore
from src.agentrag.config import settings
from src.agentrag.ingestion.stores import elasticsearch_store
from src.agentrag.worker import functions, pool
from tests.search_index import SearchIndex

INDEX = "chat"


@pytest.fixture
def memory(monkeypatch):
    """The memory of chats, in an index of the test. The model repeats each answer as a fact, and
    `memory.busy` is an event that it waits for. `memory.built` counts the embedding clients."""
    index = SearchIndex(chat=[])
    index.busy, index.built = None, 0

    class _Embedder:
        def __init__(self):
            index.built += 1

        async def embed(self, texts):
            return [[0.1] for _ in texts]

    async def llm_json(_self, system, prompt):
        if index.busy:
            await index.busy.wait()
        if system == structmem._FACTUAL_SYSTEM:
            return {"factual_entries": [{"content": prompt.split("Assistant: ")[1]}]}
        if system == structmem._SYNTHESIS_SYSTEM:
            facts = [line.split(") ")[1] for line in prompt.splitlines() if ") " in line]
            return {"synthesis_entries": [{"content": " + ".join(facts)}]}
        return {}

    monkeypatch.setattr(elasticsearch_store, "_SHARED_ES_CLIENT", index)
    monkeypatch.setattr(structmem, "_SHARED", None)
    monkeypatch.setattr(structmem, "build_embedding_provider", lambda _settings: _Embedder())
    monkeypatch.setattr(structmem.ChatMemoryService, "_llm_json", llm_json)
    monkeypatch.setattr(settings, "CHAT_MEMORY_INDEX", INDEX)
    monkeypatch.setattr(settings, "CHAT_STRUCTMEM_ENABLED", True)
    monkeypatch.setattr(settings, "CHAT_MEMORY_CONSOLIDATION_THRESHOLD", 100)
    return index


@pytest.fixture
async def talk(db, memory, monkeypatch):
    """talk(question, answer) and talk.again(message id, answer) are turns in one chat: the id of the
    stored answer. talk.jobs are the memory jobs that wait for a worker, talk.work() runs them,
    and talk.remembered() is what the memory holds."""
    class _Agent:
        async def chat(self, **_kw):
            return {"answer": talk.answer, "reasoning_path": "semantic"}

        async def chat_stream(self, **_kw):
            yield f'event: done\ndata: {{"answer": "{talk.answer}"}}\n\n'

    async def no_suggestions(**_kw):
        return []

    async def enqueue(name, **job):
        assert name == "chat_memory"
        talk.jobs.append(job)

    monkeypatch.setattr(chat, "get_agent_service", _Agent)
    monkeypatch.setattr(followups, "generate_followups", no_suggestions)
    monkeypatch.setattr(pool, "get_pool", lambda: SimpleNamespace(enqueue_job=enqueue))
    monkeypatch.setattr(settings, "AUTH_ENABLED", False)
    monkeypatch.setattr(settings, "DOMAIN_FILTER_ENABLED", False)
    conversation = await ConversationStore().create_conversation(extra_metadata={"notebook_id": str(uuid.uuid4())})
    session = conversation["conversation_id"]

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://t/on/api/chat") as ui:
        async def talk(question: str, answer: str) -> str:
            talk.answer = answer
            await ui.post("/execute-stream", json={"session_id": session, "message": question})
            return (await ConversationStore().list_messages(session))[-1]["message_id"]

        async def again(message_id: str, answer: str) -> None:
            talk.answer = answer
            sent = await ui.post("/regenerate", json={"session_id": session, "assistant_message_id": message_id})
            assert sent.status_code == 200
            assert sent.json()["messages"][-1]["content"] == answer

        async def work() -> None:
            jobs, talk.jobs = talk.jobs, []
            for job in jobs:
                await functions.chat_memory({}, **job)

        talk.again, talk.work, talk.jobs = again, work, []
        talk.remembered = lambda: [row["content"] for row in memory.rows[INDEX]]
        yield talk


@pytest.mark.needs_postgres
async def test_regenerate_replaces_what_was_remembered(talk):
    await talk("Liều?", "500 mg.")
    old = await talk("Chống chỉ định?", "eGFR dưới 20.")
    await talk("Vì sao?", "Thải qua thận.")
    await talk.work()
    assert talk.remembered() == ["500 mg.", "eGFR dưới 20.", "Thải qua thận."]
    await talk.again(old, "eGFR dưới 30.")
    assert talk.remembered() == ["500 mg."]  # what was built on the old answer is gone with it
    await talk.work()
    assert talk.remembered() == ["500 mg.", "eGFR dưới 30."]


@pytest.mark.needs_postgres
async def test_a_job_that_waited_too_long_remembers_nothing(talk):
    await talk.again(await talk("Chống chỉ định?", "eGFR dưới 20."), "eGFR dưới 30.")
    await talk.work()  # both answers
    assert talk.remembered() == ["eGFR dưới 30."]


@pytest.mark.needs_postgres
async def test_a_job_that_was_running_removes_what_it_wrote(talk, memory, monkeypatch):
    monkeypatch.setattr(settings, "CHAT_MEMORY_CONSOLIDATION_THRESHOLD", 1)
    await talk("Liều?", "500 mg.")
    await talk.work()
    assert talk.remembered() == ["500 mg.", "500 mg."]  # the fact, and what was concluded from it
    old = await talk("Chống chỉ định?", "eGFR dưới 20.")
    memory.busy = asyncio.Event()
    running = asyncio.create_task(talk.work())
    await asyncio.sleep(0.05)
    await talk.again(old, "eGFR dưới 30.")
    memory.busy.set()
    await running
    assert talk.remembered() == ["500 mg.", "500 mg."]


@pytest.mark.needs_postgres
async def test_the_new_answer_is_there_when_the_memory_cannot_be_reached(talk, memory, caplog):
    old = await talk("Chống chỉ định?", "eGFR dưới 20.")
    await talk.work()
    memory.refuses = {INDEX}
    await talk.again(old, "eGFR dưới 30.")
    assert "a replaced answer of" in caplog.text


async def test_one_process_has_one_memory_service(memory):
    """Each question and each job opened connections of its own and left them open. After a while a
    new one could hang for 10 seconds, and the job was lost."""
    for _ in range(3):
        await gs._INNER._retrieve_memory(str(uuid.uuid4()), "Liều?")
    assert memory.built == 1
    assert structmem.chat_memory_service()._es is memory
