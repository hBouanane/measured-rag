"""Expansion port — turning a match into the passage a reader needs.

What matched is rarely what should be read. A chunk small enough to rank
precisely is usually too small to answer from, so retrieval widens each hit
before the reranker and the generator see it. How to widen is a design choice:
follow the chunker's hierarchy, or take the text either side of the match.
"""

from abc import ABC, abstractmethod

from rag.domain.models import ScoredChunk


class ContextExpander(ABC):
    @abstractmethod
    async def expand(self, candidates: list[ScoredChunk]) -> list[ScoredChunk]:
        """Widen each candidate, keeping the best-first order and dropping duplicates."""
