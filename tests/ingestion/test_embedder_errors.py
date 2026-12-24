"""The card of a document shows why it failed. "Connection error." named no server."""
from __future__ import annotations

import pytest

from src.agentrag.ingestion.embedders.openai_embedder import OpenAIEmbeddingProvider


async def test_a_server_that_is_away_is_named_without_its_password():
    embedder = OpenAIEmbeddingProvider(model="e", api_key="k", base_url="http://me:secret@127.0.0.1:9/v1/")
    embedder.client = embedder.client.with_options(max_retries=0)
    with pytest.raises(ConnectionError) as failure:
        await embedder.embed(["Metformin"])
    assert "http://127.0.0.1:9 " in str(failure.value)
    assert "secret" not in str(failure.value)
