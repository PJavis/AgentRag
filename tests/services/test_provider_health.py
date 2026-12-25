"""/health/providers names every server that the answers need and that cannot be reached."""
from __future__ import annotations

import socket

import pytest

from src.agentrag.config import Settings
from src.agentrag.health.providers import collect_provider_health

BASE = {"EMBEDDING_PROVIDER": "openai", "EMBEDDING_MODEL": "e5", "EXTRACTION_PROVIDER": "openai",
        "EXTRACTION_MODEL": "gpt-4o-mini", "OPENAI_API_KEY": "k", "RETRIEVAL_RERANK_ENABLED": True,
        "RETRIEVAL_RERANK_BACKEND": "tei", "AGENT_PROVIDER": None,
        "POSTGRES_USER": "u", "POSTGRES_PASSWORD": "p", "POSTGRES_DB": "d"}


@pytest.fixture
def ports():
    with socket.create_server(("127.0.0.1", 0)) as up, socket.create_server(("127.0.0.1", 0)) as gone:
        closed = gone.getsockname()[1]
        gone.close()
        yield up.getsockname()[1], closed


def _reachable(up: int, down: int, **away) -> dict:
    where = {name: down if name in away else up for name in ("tei", "rerank", "postgres")}
    report = collect_provider_health(Settings(
        _env_file=None, **BASE, EMBEDDING_BASE_URL=f"http://127.0.0.1:{where['tei']}/v1/",
        RETRIEVAL_RERANK_TEI_URL=f"http://127.0.0.1:{where['rerank']}",
        POSTGRES_HOST="127.0.0.1", POSTGRES_PORT=where["postgres"], REDIS_URL=None,
        ELASTICSEARCH_URL=f"http://127.0.0.1:{up}"))
    return {name: entry["reachable"] for name, entry in {**report["providers"], **report["infra"]}.items()}


def test_all_servers_of_ones_own_are_asked(ports):
    assert _reachable(*ports) == {"embedding": True, "extraction": None, "elasticsearch": True,
                                  "postgres": True, "reranker": True}


@pytest.mark.parametrize("away, name", [("tei", "embedding"), ("rerank", "reranker"), ("postgres", "postgres")])
def test_the_one_that_is_away_is_named(ports, away, name):
    assert [n for n, ok in _reachable(*ports, **{away: True}).items() if ok is False] == [name]


def test_a_provider_on_the_internet_is_not_asked(ports):
    report = collect_provider_health(Settings(_env_file=None, **{
        **BASE, "EXTRACTION_BASE_URL": "https://api.example.com/v1", "RETRIEVAL_RERANK_ENABLED": False}))
    assert report["providers"]["extraction"]["reachable"] is None
    assert "reranker" not in report["infra"]
