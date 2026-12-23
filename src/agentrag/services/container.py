"""Process-wide holder for the LLM gateway, vision service and domain router.

Each is built on first access, so importing this module stays cheap and unit
tests don't create live clients:

    from src.agentrag.services.container import get_container
    llm = get_container().llm
"""
from __future__ import annotations

from typing import Any

from src.agentrag.config import Settings, settings as global_settings


class ServiceContainer:
    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or global_settings
        self._llm: Any | None = None
        self._vision: Any | None = None
        self._domain_router: Any | None = None

    # ---- Lazy properties ---------------------------------------------------

    @property
    def settings(self) -> Settings:
        return self._settings

    @property
    def llm(self):
        if self._llm is None:
            from src.agentrag.services.llm_gateway import LLMGateway
            self._llm = LLMGateway()
        return self._llm

    @property
    def vision(self):
        if self._vision is None:
            from src.agentrag.services.vision_service import VisionService
            self._vision = VisionService(self.llm, self._settings)
        return self._vision

    @property
    def domain_router(self):
        if self._domain_router is None:
            from src.agentrag.orchestration.domain_router import DomainRouter
            self._domain_router = DomainRouter()
        return self._domain_router


_container: ServiceContainer | None = None


def get_container() -> ServiceContainer:
    """Return the process-wide ServiceContainer (lazy-initialised)."""
    global _container
    if _container is None:
        _container = ServiceContainer()
    return _container
