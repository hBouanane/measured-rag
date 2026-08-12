"""Enrichment port — making a chunk describe itself before it is indexed."""

from abc import ABC, abstractmethod

from rag.domain.models import Chunk, Document


class ChunkEnricher(ABC):
    """Fills in each chunk's ``context``: who and what the chunk is about.

    A chunk lifted out of its document loses its identity — "revenue grew 12%"
    names no company and no period, so it is indistinguishable from the same
    sentence in a competitor's filing. The context is prepended for embedding
    and lexical matching only; ``content`` is what the reader still sees.
    """

    @abstractmethod
    async def enrich(self, document: Document, chunks: list[Chunk]) -> list[Chunk]:
        """Return the chunks with ``context`` filled in where possible."""
