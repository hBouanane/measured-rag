"""Document store port — plain lookup of parent chunks by id (never searched)."""

from abc import ABC, abstractmethod

from rag.domain.models import Chunk


class DocumentStore(ABC):
    """Stores chunks for direct retrieval by id (no search)."""

    @abstractmethod
    async def put(self, chunks: list[Chunk]) -> None:
        """Store chunks, overwriting any with the same id."""

    @abstractmethod
    async def get(self, chunk_ids: list[str]) -> dict[str, Chunk]:
        """Fetch chunks by id. Missing ids are simply absent from the result."""
