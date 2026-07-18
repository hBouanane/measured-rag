from fastapi import FastAPI

from .routes import router
from .services import AppServices

__all__ = ["AppServices", "create_app"]


def create_app(services: AppServices) -> FastAPI:
    app = FastAPI(title="rag", version="0.1.0")
    app.state.services = services
    app.include_router(router)
    return app
