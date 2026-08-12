import logging
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from rag.domain.errors import RagError

from .routes import router
from .services import AppServices

__all__ = ["AppServices", "create_app"]

logger = logging.getLogger(__name__)

type Lifespan = Callable[[FastAPI], AbstractAsyncContextManager[None]]


def create_app(services: AppServices, lifespan: Lifespan | None = None) -> FastAPI:
    app = FastAPI(title="rag", version="0.1.0", lifespan=lifespan)
    app.state.services = services
    app.include_router(router)
    app.add_exception_handler(RagError, _upstream_unavailable)
    return app


async def _upstream_unavailable(_: Request, error: Exception) -> JSONResponse:
    """A failing embedding/chat/vector provider is unavailability, not a server bug."""
    logger.warning("upstream dependency failed: %s", error)
    return JSONResponse(status_code=503, content={"detail": str(error)})
