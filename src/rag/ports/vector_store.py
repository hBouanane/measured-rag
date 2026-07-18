"""Vector store port — indexing and hybrid retrieval."""

from abc import ABC, abstractmethod

from rag.domain.models import Chunk, Metadata, ScoredChunk


class VectorStore(ABC):
    """Stores chunks and serves hybrid (dense + lexical) search over them."""

    @abstractmethod
    async def ensure_ready(self) -> None:
        """Create collections/indexes if they do not exist. Idempotent."""

    @abstractmethod
    async def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Index chunks with their dense vectors. ``chunks[i]`` pairs with ``embeddings[i]``."""

    @abstractmethod
    async def search(
        self,
        query_embedding: list[float],
        query_text: str,
        top_k: int,
        filters: Metadata | None = None,
    ) -> list[ScoredChunk]:
        """Hybrid search returning the fused top_k, best first, honoring metadata filters."""

    @abstractmethod
    async def delete_document(self, document_id: str) -> None:
        """Remove every chunk belonging to a document (re-ingestion, corrections)."""

    @abstractmethod
    async def count(self) -> int:
        """Number of indexed chunks — used by health checks and ingest reporting."""
