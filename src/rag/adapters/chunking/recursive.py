"""Flat chunking — one tier of separator-aware, size-bounded chunks."""

from rag.domain.models import Chunk, Document
from rag.ports.chunking import ChunkingStrategy

from .splitting import DEFAULT_SEPARATORS


class RecursiveChunker(ChunkingStrategy):
    def __init__(
        self, max_chars: int = 1200, separators: tuple[str, ...] = DEFAULT_SEPARATORS
    ) -> None:
        self._max_chars = max_chars
        self._separators = separators

    def chunk(self, document: Document) -> list[Chunk]:
        # TODO(you): split_text the document content, then wrap each piece as a Chunk with id
        # "<doc_id>:<index>" and a copy of the document metadata — see LEARNING_PATH.md
        raise NotImplementedError
