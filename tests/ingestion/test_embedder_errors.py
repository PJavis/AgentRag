"""The card of a document shows why it failed. "Connection error." named no server."""
from __future__ import annotations

import asyncio
import time

import pytest

from src.agentrag.ingestion.embedders import hf_inference_embedder, openai_embedder
from src.agentrag.ingestion.embedders.openai_embedder import OpenAIEmbeddingProvider


async def test_a_server_that_is_away_is_named_without_its_password():
    embedder = OpenAIEmbeddingProvider(model="e", api_key="k", base_url="http://me:secret@127.0.0.1:9/v1/")
    embedder.client = embedder.client.with_options(max_retries=0)
    with pytest.raises(ConnectionError) as failure:
        await embedder.embed(["Metformin"])
    assert "http://127.0.0.1:9 " in str(failure.value)
    assert "secret" not in str(failure.value)


@pytest.mark.parametrize("provider", [OpenAIEmbeddingProvider, hf_inference_embedder.HFInferenceEmbeddingProvider])
async def test_a_server_that_takes_the_request_and_never_answers_is_given_up(monkeypatch, provider):
    """The worker has few job slots, and one of them was held for half an hour, or for ever."""
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", False)  # of tests/conftest.py
    async def _silent(_reader, writer):
        await asyncio.sleep(3)
        writer.close()

    for module in (openai_embedder, hf_inference_embedder):
        monkeypatch.setattr(module, "ANSWER_SECONDS", 0.2, raising=False)
    server = await asyncio.start_server(_silent, "127.0.0.1", 0)
    url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
    if provider is OpenAIEmbeddingProvider:
        embedder = provider(model="e", api_key="k", base_url=url)
        embedder.client = embedder.client.with_options(max_retries=0)
    else:
        embedder = provider(model=url, api_key="k")
        embedder._max_retries = 1
    started = time.perf_counter()
    with pytest.raises((ConnectionError, RuntimeError), match="timed out"):
        await embedder.embed(["Metformin"])
    assert time.perf_counter() - started < 2
    server.close()
