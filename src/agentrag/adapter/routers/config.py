"""What the UI needs at start, and the cost figures."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from src.agentrag.adapter.auth import is_admin
from src.agentrag.adapter.models import Limit
from src.agentrag.config import settings

router = APIRouter()


@router.get("/config")
async def get_config():
    return {
        "version": settings.ADAPTER_VERSION,
    }


@router.get("/health")
async def health():
    return {"status": "ok"}


@router.get("/metrics/cost")
async def metrics_cost():
    """Per-task + per-model LLM cost summary (in-memory, cleared on restart)."""
    from src.agentrag.observability.cost import cost_summary
    return cost_summary()


@router.get("/metrics/cost/recent")
async def metrics_cost_recent(limit: Limit = 50, since: float | None = None):
    """Newest-first list of recent LLM calls for the dashboard feed."""
    from src.agentrag.observability.cost import recent_calls
    return {"entries": recent_calls(limit=limit, since=since)}


@router.post("/metrics/cost/reset")
async def metrics_cost_reset(request: Request):
    if settings.AUTH_ENABLED and not is_admin(request):
        raise HTTPException(403, "Admin only")
    from src.agentrag.observability.cost import clear_shared_ledger
    clear_shared_ledger()
    return {"ok": True}
