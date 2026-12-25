"""LLMGateway.stream_text: which model writes, and what it is sent."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.agentrag.agent.llm import AgentLLM
from src.agentrag.config import settings
from src.agentrag.services.llm_gateway import LLMGateway, VisionDisabledError


class _Stream:
    """An open HTTP stream: yields chunks, remembers being closed."""

    def __init__(self, *texts: str, ends_with: str | None = None):
        self.texts, self.closed, self.reason = list(texts), False, ends_with

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self.texts:
            raise StopAsyncIteration
        delta = SimpleNamespace(content=self.texts.pop(0))
        reason = None if self.texts else self.reason
        return SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=reason)])

    async def close(self):
        self.closed = True


@pytest.fixture
def sent(monkeypatch):
    """Every request of the turn, as {model, messages, ...}; `sent.stream` is what comes back."""
    log = SimpleNamespace(requests=[], stream=None)

    async def create(self, **kwargs):
        log.requests.append(kwargs)
        log.stream = _Stream("<think>x</think>", "Liều ", "10 mg")
        return log.stream

    monkeypatch.setattr(AgentLLM, "_create", create)
    monkeypatch.setattr(settings, "LLM_ROUTING_ENABLED", True)
    monkeypatch.setattr(settings, "LLM_TASK_MODEL_MAP", '{"answer": "deepseek-v4-flash"}')
    monkeypatch.setattr(settings, "DEEPSEEK_API_KEY", "k")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "k")
    return log


async def _read(gateway: LLMGateway, **kw) -> str:
    return "".join([d async for d in gateway.stream_text("system", "user", task="answer", **kw)])


async def test_the_answer_model_streams_without_its_reasoning(sent):
    assert await _read(LLMGateway()) == "Liều 10 mg"
    assert sent.requests[0]["model"] == "deepseek-v4-flash"
    assert sent.requests[0]["stream"] is True
    assert sent.stream.closed


async def test_the_model_picked_in_the_ui_wins(sent):
    await _read(LLMGateway(), model="gemini-2.5-pro")
    assert sent.requests[0]["model"] == "gemini-2.5-pro"


async def test_images_go_to_the_vision_model(sent, monkeypatch):
    monkeypatch.setattr(settings, "VISION_ANSWER_MODEL", "gemini-2.5-flash")
    await _read(LLMGateway(), model="deepseek-v4-pro", image_urls=["http://x/1.png"])
    request = sent.requests[0]
    assert request["model"] == "gemini-2.5-flash"
    assert {"type": "image_url", "image_url": {"url": "http://x/1.png"}} in request["messages"][1]["content"]
    monkeypatch.setattr(settings, "VISION_ANSWER_MODEL", "")
    with pytest.raises(VisionDisabledError):
        await _read(LLMGateway(), image_urls=["http://x/1.png"])


async def test_leaving_early_closes_the_connection_to_the_model(sent):
    stream = LLMGateway().stream_text("system", "user", task="answer")
    async for _ in stream:
        break
    await stream.aclose()
    assert sent.stream.closed


@pytest.mark.parametrize("reason, whole", [
    (None, True), ("stop", True),
    ("length", False), ("content_filter", False), ("insufficient_system_resource", False),
])
async def test_an_answer_that_the_provider_cut_off_is_not_a_whole_one(monkeypatch, reason, whole):
    """The connection ends normally, so half an answer was saved like a finished one."""
    stream = _Stream("Khởi đầu 500 mg, ", "tối đa", ends_with=reason)

    async def create(self, **_kw):
        return stream

    monkeypatch.setattr(AgentLLM, "_create", create)
    said: list[str] = []

    async def read():
        async for text in LLMGateway().stream_text("system", "user", task="answer"):
            said.append(text)

    if whole:
        await read()
    else:
        with pytest.raises(RuntimeError, match=reason):
            await read()
    assert "".join(said) == "Khởi đầu 500 mg, tối đa"
    assert stream.closed
