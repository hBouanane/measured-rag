from collections.abc import Callable
from contextlib import AbstractAsyncContextManager

from fastapi import FastAPI

from .routes import router
from .services import AppServices

__all__ = ["AppServices", "create_app"]

type Lifespan = Callable[[FastAPI], AbstractAsyncContextManager[None]]


def create_app(services: AppServices, lifespan: Lifespan | None = None) -> FastAPI:
    app = FastAPI(title="rag", version="0.1.0", lifespan=lifespan)
    app.state.services = services
    app.include_router(router)
    return app
