"""Two-stage retrieval — wide hybrid recall, then reranked precision."""

import asyncio
import logging

from rag.domain.models import Metadata, RoutedQuery, ScoredChunk
from rag.ports.document_store import DocumentStore
from rag.ports.embeddings import EmbeddingProvider
from rag.ports.reranking import Reranker
from rag.ports.vector_store import VectorStore

from .fusion import reciprocal_rank_fusion

logger = logging.getLogger(__name__)


class RetrievalService:
    """Executes a routed query against the index and returns reranked evidence."""

    def __init__(
        self,
        embedder: EmbeddingProvider,
        vector_store: VectorStore,
        document_store: DocumentStore,
        reranker: Reranker,
        first_stage_k: int = 40,
        rerank_candidates: int = 24,
        expand_to_parents: bool = True,
    ) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._document_store = document_store
        self._reranker = reranker
        self._first_stage_k = first_stage_k
        self._rerank_candidates = rerank_candidates
        self._expand_to_parents_enabled = expand_to_parents

    async def retrieve(self, routed: RoutedQuery, top_k: int = 8) -> list[ScoredChunk]:
        """Hybrid-search every sub-query, fuse, expand to parents, rerank."""
        fused = await self._search_all(routed.sub_queries, routed.filters)
        if not fused and routed.filters:
            logger.info("no matches under filters %s, retrying unfiltered", routed.filters)
            fused = await self._search_all(routed.sub_queries, {})
        narrowed = fused[: self._rerank_candidates]
        candidates = (
            await self._expand_to_parents(narrowed) if self._expand_to_parents_enabled else narrowed
        )
        return await self._reranker.rerank(routed.original, candidates, top_k)

    async def _search_all(
        self, sub_queries: tuple[str, ...], filters: Metadata
    ) -> list[ScoredChunk]:
        rankings = await asyncio.gather(
            *(self._search_one(sub_query, filters) for sub_query in sub_queries)
        )
        return reciprocal_rank_fusion(list(rankings))

    async def _search_one(self, sub_query: str, filters: Metadata) -> list[ScoredChunk]:
        query_embedding = await self._embedder.embed_query(sub_query)
        return await self._vector_store.search(
            query_embedding, sub_query, top_k=self._first_stage_k, filters=filters or None
        )

    async def _expand_to_parents(self, candidates: list[ScoredChunk]) -> list[ScoredChunk]:
        """Swap children for their parents; a parent keeps its best child's rank and score."""
        parent_ids = [c.chunk.parent_id for c in candidates if c.chunk.parent_id]
        parents = await self._document_store.get(parent_ids) if parent_ids else {}

        expanded: dict[str, ScoredChunk] = {}
        for scored in candidates:
            chunk = scored.chunk
            if chunk.parent_id and chunk.parent_id in parents:
                chunk = parents[chunk.parent_id]
            expanded.setdefault(chunk.id, ScoredChunk(chunk=chunk, score=scored.score))
        return list(expanded.values())
