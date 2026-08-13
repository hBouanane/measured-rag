"""Composition root — the only module that knows which adapter backs which port."""

from dataclasses import dataclass

import httpx
from qdrant_client import AsyncQdrantClient

from rag.adapters.chunking.parent_child import ParentChildChunker
from rag.adapters.chunking.recursive import RecursiveChunker
from rag.adapters.local.embedder import LocalEmbedder
from rag.adapters.local.reranker import LocalReranker
from rag.adapters.openrouter.chat import OpenRouterChat
from rag.adapters.openrouter.embedder import OpenRouterEmbedder
from rag.adapters.openrouter.rate_limit import RateLimiter
from rag.adapters.openrouter.reranker import OpenRouterReranker
from rag.adapters.qdrant.store import QdrantVectorStore
from rag.adapters.reranking.llm_reranker import LlmReranker
from rag.adapters.reranking.passthrough import PassthroughReranker
from rag.adapters.sources.jsonl import JsonlDirectorySource
from rag.adapters.storage.sqlite_store import SqliteDocumentStore
from rag.api.services import AppServices
from rag.application.answering import AnswerService
from rag.application.enrichment.adaptive import AdaptiveEnricher
from rag.application.enrichment.llm import LlmEnricher
from rag.application.enrichment.metadata import MetadataEnricher
from rag.application.expansion.neighbors import NeighborExpander
from rag.application.expansion.none import NoExpansion
from rag.application.expansion.parents import ParentExpander
from rag.application.ingestion import IngestionPipeline
from rag.application.retrieval import RetrievalService
from rag.application.routing import QueryRouter
from rag.config import Settings
from rag.ports.chunking import ChunkingStrategy
from rag.ports.document_store import DocumentStore
from rag.ports.embeddings import EmbeddingProvider
from rag.ports.enrichment import ChunkEnricher
from rag.ports.expansion import ContextExpander
from rag.ports.reranking import Reranker


@dataclass(frozen=True, slots=True)
class Container:
    services: AppServices
    chunker: ChunkingStrategy
    reranker: Reranker
    http_client: httpx.AsyncClient
    qdrant_client: AsyncQdrantClient

    async def aclose(self) -> None:
        await self.http_client.aclose()
        await self.qdrant_client.close()


def build_container(settings: Settings) -> Container:
    http_client = httpx.AsyncClient(
        base_url=settings.openrouter.base_url,
        headers={"Authorization": f"Bearer {settings.openrouter.api_key}"},
        timeout=settings.openrouter.timeout_seconds,
    )
    qdrant_client = (
        AsyncQdrantClient(path=str(settings.qdrant.path))
        if settings.qdrant.path
        else AsyncQdrantClient(url=settings.qdrant.url, timeout=settings.qdrant.timeout_seconds)
    )
    rate_limiter = (
        RateLimiter(settings.openrouter.requests_per_minute)
        if settings.openrouter.requests_per_minute
        else None
    )

    embedder = _build_embedder(settings, http_client, rate_limiter)
    answer_chat = OpenRouterChat(
        http_client,
        model=settings.openrouter.answer_model,
        enable_reasoning=settings.openrouter.answer_reasoning,
        rate_limiter=rate_limiter,
    )
    fast_chat = OpenRouterChat(
        http_client,
        model=settings.openrouter.fast_model,
        enable_reasoning=settings.openrouter.fast_reasoning,
        rate_limiter=rate_limiter,
    )
    vector_store = QdrantVectorStore(
        qdrant_client,
        collection=settings.qdrant.collection,
        dimensions=embedder.dimensions,
        payload_index_fields=settings.corpus.payload_index_fields,
        search_mode=settings.retrieval.search_mode,
    )
    document_store = SqliteDocumentStore(settings.document_store_path)
    chunker = _build_chunker(settings)
    reranker = _build_reranker(settings, http_client, fast_chat, rate_limiter)

    router = QueryRouter(
        fast_chat,
        corpus_description=settings.corpus.description,
        filterable_fields=settings.corpus.filterable_fields,
    )
    retrieval = RetrievalService(
        embedder=embedder,
        vector_store=vector_store,
        reranker=reranker,
        expander=_build_expander(settings, document_store),
        first_stage_k=settings.retrieval.first_stage_k,
        rerank_candidates=settings.retrieval.rerank_candidates,
    )
    ingestion = IngestionPipeline(
        chunker=chunker,
        embedder=embedder,
        vector_store=vector_store,
        document_store=document_store,
        enricher=_build_enricher(settings, fast_chat),
        document_concurrency=settings.ingestion.document_concurrency,
    )
    services = AppServices(
        answers=AnswerService(router=router, retrieval=retrieval, chat=answer_chat),
        retrieval=retrieval,
        router=router,
        ingestion=ingestion,
        vector_store=vector_store,
        source_factory=JsonlDirectorySource,
    )
    return Container(
        services=services,
        chunker=chunker,
        reranker=reranker,
        http_client=http_client,
        qdrant_client=qdrant_client,
    )


def _build_embedder(
    settings: Settings, http_client: httpx.AsyncClient, rate_limiter: RateLimiter | None
) -> EmbeddingProvider:
    if settings.embedding.provider == "openrouter":
        return OpenRouterEmbedder(
            http_client,
            model=settings.openrouter.embedding_model,
            dimensions=settings.openrouter.embedding_dimensions,
            rate_limiter=rate_limiter,
        )
    return LocalEmbedder(
        model=settings.embedding.local_model,
        dimensions=settings.embedding.local_dimensions,
        cache_dir=settings.model_cache_dir,
    )


def _build_enricher(settings: Settings, fast_chat: OpenRouterChat) -> ChunkEnricher | None:
    from_metadata = MetadataEnricher(fields=settings.ingestion.enrichment_fields or None)
    match settings.ingestion.enrichment:
        case "metadata":
            return from_metadata
        case "llm":
            return LlmEnricher(fast_chat)
        case "none":
            return None
        case _:
            return AdaptiveEnricher(
                from_metadata,
                LlmEnricher(fast_chat),
                required_fields=settings.ingestion.requires_fields,
            )


def _build_expander(settings: Settings, document_store: DocumentStore) -> ContextExpander:
    match settings.retrieval.expansion:
        case "neighbors":
            return NeighborExpander(document_store, window=settings.retrieval.neighbor_window)
        case "none":
            return NoExpansion()
        case _:
            return ParentExpander(document_store)


def _build_chunker(settings: Settings) -> ChunkingStrategy:
    if settings.chunking.strategy == "recursive":
        return RecursiveChunker(max_chars=settings.chunking.max_chars)
    return ParentChildChunker(
        parent_chars=settings.chunking.parent_chars,
        child_chars=settings.chunking.child_chars,
        whole_below=settings.chunking.whole_below,
    )


def _build_reranker(
    settings: Settings,
    http_client: httpx.AsyncClient,
    fast_chat: OpenRouterChat,
    rate_limiter: RateLimiter | None,
) -> Reranker:
    match settings.retrieval.reranker:
        case "local":
            return LocalReranker(
                model=settings.retrieval.local_rerank_model,
                cache_dir=settings.model_cache_dir,
            )
        case "llm":
            return LlmReranker(fast_chat)
        case "none":
            return PassthroughReranker()
        case _:
            return OpenRouterReranker(
                http_client, model=settings.openrouter.rerank_model, rate_limiter=rate_limiter
            )
