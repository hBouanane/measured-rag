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

    @abstractmethod
    async def window(self, document_id: str, first_index: int, last_index: int) -> list[Chunk]:
        """Fetch a document's chunks in an inclusive index range, in reading order.

        Lets retrieval widen a match to the passage around it without depending
        on where a chunker happened to place a boundary.
        """
