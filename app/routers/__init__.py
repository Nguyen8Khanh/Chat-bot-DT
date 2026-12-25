from app.routers.chat import router as chat_router
from app.routers.docs import router as docs_router
from app.routers.health import router as health_router
from app.routers.knowledge import router as knowledge_router
from app.routers.ops import router as ops_router
from app.routers.widget import router as widget_router

__all__ = [
    "chat_router",
    "docs_router",
    "health_router",
    "knowledge_router",
    "ops_router",
    "widget_router",
]
