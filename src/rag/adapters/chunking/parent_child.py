"""Small-to-big chunking — small children for matching, large parents for reading."""

from rag.domain.models import Chunk, Document
from rag.ports.chunking import ChunkingStrategy

from .splitting import DEFAULT_SEPARATORS, split_text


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
        chunks: list[Chunk] = []
        parent_texts = split_text(document.content, self._parent_chars, self._separators)
        for parent_number, parent_text in enumerate(parent_texts):
            parent = Chunk(
                id=f"{document.id}:p{parent_number}",
                document_id=document.id,
                content=parent_text,
                index=len(chunks),
                metadata=dict(document.metadata),
            )
            chunks.append(parent)
            chunks.extend(self._children_of(parent, document))
        return chunks

    def _children_of(self, parent: Chunk, document: Document) -> list[Chunk]:
        child_texts = split_text(parent.content, self._child_chars, self._separators)
        return [
            Chunk(
                id=f"{parent.id}.c{child_number}",
                document_id=document.id,
                content=content,
                index=parent.index + 1 + child_number,
                metadata=dict(document.metadata),
                parent_id=parent.id,
            )
            for child_number, content in enumerate(child_texts)
        ]
