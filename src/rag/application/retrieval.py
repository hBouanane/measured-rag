"""Two-stage retrieval — wide hybrid recall, then reranked precision."""

from rag.domain.models import Metadata, RoutedQuery, ScoredChunk
from rag.ports.document_store import DocumentStore
from rag.ports.embeddings import EmbeddingProvider
from rag.ports.reranking import Reranker
from rag.ports.vector_store import VectorStore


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
    ) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._document_store = document_store
        self._reranker = reranker
        self._first_stage_k = first_stage_k
        self._rerank_candidates = rerank_candidates

    async def retrieve(self, routed: RoutedQuery, top_k: int = 8) -> list[ScoredChunk]:
        """Hybrid-search every sub-query, fuse, expand to parents, rerank."""
        # TODO(you): gather _search_one per sub-query, reciprocal_rank_fusion the rankings, expand
        # the top rerank_candidates to parents, then rerank against the original query — see
        # LEARNING_PATH.md
        raise NotImplementedError

    async def _search_one(self, sub_query: str, filters: Metadata) -> list[ScoredChunk]:
        # TODO(you): embed the sub-query and hybrid-search the vector store with first_stage_k and
        # filters (None when empty) — see LEARNING_PATH.md
        raise NotImplementedError

    async def _expand_to_parents(self, candidates: list[ScoredChunk]) -> list[ScoredChunk]:
        """Swap children for their parents; a parent keeps its best child's rank and score."""
        # TODO(you): batch-fetch all parent_ids from the document store, replace each child with its
        # parent, and deduplicate keeping the first (best) occurrence — see LEARNING_PATH.md
        raise NotImplementedError
