"""The one place that decides which flow answers a chat turn (AGENT_BACKEND)."""
from __future__ import annotations

from functools import lru_cache

from src.agentrag.config import settings


def get_agent_service():
    """GraphAgentService or PipelineAgentService: same methods, results and events."""
    if settings.AGENT_BACKEND == "pipeline":
        return _pipeline()
    from src.agentrag.agent.graph_service import GraphAgentService

    return GraphAgentService()


@lru_cache(maxsize=1)
def _pipeline():
    # Stateless between turns, and it holds clients: one per process.
    from src.agentrag.agent.pipeline import PipelineAgentService

    return PipelineAgentService()
