"""AGENT_BACKEND decides which flow answers; a typo must not quietly pick one."""
from __future__ import annotations

import pytest

from src.agentrag.agent.factory import get_agent_service
from src.agentrag.config import settings
from src.agentrag.config_validation import validate_settings


@pytest.mark.parametrize("backend, name", [("graph", "GraphAgentService"), ("pipeline", "PipelineAgentService")])
def test_the_setting_picks_the_flow(monkeypatch, backend, name):
    monkeypatch.setattr(settings, "AGENT_BACKEND", backend)
    assert type(get_agent_service()).__name__ == name
    validate_settings(settings)


def test_an_unknown_flow_stops_the_start(monkeypatch):
    monkeypatch.setattr(settings, "AGENT_BACKEND", "pipelne")
    with pytest.raises(ValueError, match="AGENT_BACKEND"):
        validate_settings(settings)


def test_the_pipeline_is_built_once(monkeypatch):
    # Every request asks for the service; it holds HTTP and database clients.
    monkeypatch.setattr(settings, "AGENT_BACKEND", "pipeline")
    assert get_agent_service() is get_agent_service()
