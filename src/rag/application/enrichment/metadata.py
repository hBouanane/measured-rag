"""Enrichment from the metadata a source already provides — deterministic and free."""

from dataclasses import replace

from rag.domain.models import Chunk, Document, Metadata
from rag.ports.enrichment import ChunkEnricher


class MetadataEnricher(ChunkEnricher):
    """Renders the document's metadata into the text that gets embedded.

    Where a corpus already knows what each document is, no model is needed to
    say so: this costs nothing, never hallucinates, and is reproducible.
    """

    def __init__(self, fields: tuple[str, ...] | None = None) -> None:
        """``fields`` picks and orders the metadata to render; all of it by default."""
        self._fields = fields

    async def enrich(self, document: Document, chunks: list[Chunk]) -> list[Chunk]:
        context = _render(document.metadata, self._fields)
        if not context:
            return chunks
        return [replace(chunk, context=context) for chunk in chunks]


def _render(metadata: Metadata, fields: tuple[str, ...] | None) -> str:
    names = fields if fields is not None else tuple(metadata)
    return " | ".join(f"{name}: {metadata[name]}" for name in names if name in metadata)
