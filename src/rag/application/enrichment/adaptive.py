"""Enrichment that adapts to whatever the corpus provides."""

import logging

from rag.domain.models import Chunk, Document
from rag.ports.enrichment import ChunkEnricher

logger = logging.getLogger(__name__)


class AdaptiveEnricher(ChunkEnricher):
    """Describes a chunk from metadata when the source knows, asks a model when it doesn't.

    Corpora differ in how much they declare about themselves: SEC filings arrive
    with company, form and period; a folder of scraped text arrives with nothing.
    Spending a model call per chunk on the first case would be waste, and having
    no answer for the second would leave those chunks anonymous.
    """

    def __init__(
        self,
        from_metadata: ChunkEnricher,
        from_model: ChunkEnricher,
        required_fields: tuple[str, ...],
    ) -> None:
        self._from_metadata = from_metadata
        self._from_model = from_model
        self._required_fields = required_fields

    async def enrich(self, document: Document, chunks: list[Chunk]) -> list[Chunk]:
        if self._describes_itself(document):
            return await self._from_metadata.enrich(document, chunks)
        logger.debug(
            "document %s lacks %s, enriching with a model", document.id, self._required_fields
        )
        return await self._from_model.enrich(document, chunks)

    def _describes_itself(self, document: Document) -> bool:
        return all(field in document.metadata for field in self._required_fields)
