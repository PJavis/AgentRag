from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession  # <-- thêm AsyncSession vào đây
from src.agentrag.config import settings

# Engine async
# pre_ping: after a restart of the database the pool still holds the old connections.
engine = create_async_engine(settings.DATABASE_URL, echo=False, pool_pre_ping=True)

# Session factory
AsyncSessionLocal = async_sessionmaker(
    engine,
    expire_on_commit=False,
    class_=AsyncSession,
)

# Export Base và models
from .base import Base  # noqa: F401
from .models import (  # noqa: F401
    ChatMessage,
    Conversation,
    Document,
    Project,
    Segment,
    SyncLog,
)
