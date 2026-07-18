"""Flat chunking — one tier of separator-aware, size-bounded chunks."""

from rag.domain.models import Chunk, Document
from rag.ports.chunking import ChunkingStrategy

from .splitting import DEFAULT_SEPARATORS, split_text


class RecursiveChunker(ChunkingStrategy):
    def __init__(
        self, max_chars: int = 1200, separators: tuple[str, ...] = DEFAULT_SEPARATORS
    ) -> None:
        self._max_chars = max_chars
        self._separators = separators

    def chunk(self, document: Document) -> list[Chunk]:
        return [
            Chunk(
                id=f"{document.id}:{index}",
                document_id=document.id,
                content=content,
                index=index,
                metadata=dict(document.metadata),
            )
            for index, content in enumerate(
                split_text(document.content, self._max_chars, self._separators)
            )
        ]
