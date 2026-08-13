"""Embedded Qdrant keeps the system runnable without a container."""

from pathlib import Path

import pytest

from rag.config import Settings
from rag.container import build_container

pytestmark = pytest.mark.slow


def settings_for(tmp_path: Path, **overrides: object) -> Settings:
    return Settings(
        _env_file=None,
        document_store_path=tmp_path / "parents.sqlite3",
        model_cache_dir=None,
        **overrides,  # type: ignore[arg-type]
    )


async def test_embedded_mode_indexes_and_retrieves(tmp_path: Path) -> None:
    settings = settings_for(tmp_path)
    settings.qdrant.path = tmp_path / "qdrant"
    settings.ingestion.enrichment = "metadata"
    container = build_container(settings)

    try:
        store = container.services.vector_store
        await store.ensure_ready()
        embedder = container.services.retrieval._embedder  # noqa: SLF001
        chunks = _chunks()
        vectors = await embedder.embed_documents([c.embedding_text for c in chunks])
        await store.upsert(chunks, vectors)

        hits = await store.search(await embedder.embed_query("data centre revenue"), "revenue", 2)
    finally:
        await container.aclose()

    assert hits
    assert hits[0].chunk.id == "d1:0"


def _chunks() -> list:
    from rag.domain.models import Chunk

    return [
        Chunk(
            id="d1:0",
            document_id="d1",
            content="Data center revenue grew sharply this year.",
            index=0,
            metadata={"company": "NVDA"},
        ),
        Chunk(
            id="d2:0",
            document_id="d2",
            content="The cafeteria serves lunch at noon on weekdays.",
            index=0,
            metadata={"company": "NVDA"},
        ),
    ]
