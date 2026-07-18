"""Small-to-big chunking — small children for matching, large parents for reading."""

from rag.domain.models import Chunk, Document
from rag.ports.chunking import ChunkingStrategy

from .splitting import DEFAULT_SEPARATORS


class ParentChildChunker(ChunkingStrategy):
    def __init__(
        self,
        parent_chars: int = 3000,
        child_chars: int = 500,
        separators: tuple[str, ...] = DEFAULT_SEPARATORS,
    ) -> None:
        self._parent_chars = parent_chars
        self._child_chars = child_chars
        self._separators = separators

    def chunk(self, document: Document) -> list[Chunk]:
        # TODO(you): split into parent_chars pieces; for each, emit a parent Chunk id
        # "<doc_id>:p<n>" followed by its children, with index counting every chunk emitted so far —
        # see LEARNING_PATH.md
        raise NotImplementedError

    def _children_of(self, parent: Chunk, document: Document) -> list[Chunk]:
        # TODO(you): split parent.content into child_chars pieces; each child gets id
        # "<parent_id>.c<n>", parent_id set, and index parent.index + 1 + n — see LEARNING_PATH.md
        raise NotImplementedError
