"""No expansion — the matched chunk is what the reader gets."""

from rag.domain.models import ScoredChunk
from rag.ports.expansion import ContextExpander


class NoExpansion(ContextExpander):
    async def expand(self, candidates: list[ScoredChunk]) -> list[ScoredChunk]:
        return candidates
