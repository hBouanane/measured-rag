"""Small-to-big — hand back the parent the matched child belongs to."""

from rag.domain.models import ScoredChunk
from rag.ports.document_store import DocumentStore
from rag.ports.expansion import ContextExpander


class ParentExpander(ContextExpander):
    """Follows the chunker's hierarchy.

    Cheap and exact, but bounded by where the chunker drew its lines: an answer
    that straddles a parent boundary comes back half-complete.
    """

    def __init__(self, document_store: DocumentStore) -> None:
        self._document_store = document_store

    async def expand(self, candidates: list[ScoredChunk]) -> list[ScoredChunk]:
        parent_ids = [c.chunk.parent_id for c in candidates if c.chunk.parent_id]
        parents = await self._document_store.get(parent_ids) if parent_ids else {}

        expanded: dict[str, ScoredChunk] = {}
        for scored in candidates:
            chunk = scored.chunk
            if chunk.parent_id and chunk.parent_id in parents:
                chunk = parents[chunk.parent_id]
            expanded.setdefault(chunk.id, ScoredChunk(chunk=chunk, score=scored.score))
        return list(expanded.values())
