"""Entrypoint: `uvicorn rag.main:app`."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from rag.api.app import create_app
from rag.config import Settings
from rag.container import build_container


def build_app() -> FastAPI:
    container = build_container(Settings())

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await container.services.vector_store.ensure_ready()
        yield
        await container.aclose()

    return create_app(container.services, lifespan=lifespan)


app = build_app()
