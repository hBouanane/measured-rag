"""Chunking port — how documents become retrieval units."""

from abc import ABC, abstractmethod

from rag.domain.models import Chunk, Document


class ChunkingStrategy(ABC):
    """Splits a document into chunks; injected into the ingestion pipeline."""

    @abstractmethod
    def chunk(self, document: Document) -> list[Chunk]:
        """Split into ordered chunks; children reference parents via ``parent_id``."""
