"""No-op reranking — the first-stage baseline to measure real rerankers against."""

from rag.domain.models import ScoredChunk
from rag.ports.reranking import Reranker


class PassthroughReranker(Reranker):
    async def rerank(
        self, query: str, candidates: list[ScoredChunk], top_k: int
    ) -> list[ScoredChunk]:
        return candidates[:top_k]
