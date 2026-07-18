"""Reranking port — second-stage precision."""

from abc import ABC, abstractmethod

from rag.domain.models import ScoredChunk


class Reranker(ABC):
    """Re-scores first-stage candidates against the query with a stronger model."""

    @abstractmethod
    async def rerank(
        self, query: str, candidates: list[ScoredChunk], top_k: int
    ) -> list[ScoredChunk]:
        """Return the ``top_k`` most relevant candidates, best first, with new scores."""
