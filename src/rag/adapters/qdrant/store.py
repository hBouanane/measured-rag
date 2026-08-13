"""Qdrant-backed hybrid vector store — dense + sparse fused server-side with RRF."""

import asyncio
import logging
import uuid
from typing import Any, Literal, cast

from qdrant_client import AsyncQdrantClient, models

from rag.domain.errors import VectorStoreError
from rag.domain.models import Chunk, Metadata, ScoredChunk
from rag.ports.vector_store import VectorStore

from .sparse import SparseEncoder

logger = logging.getLogger(__name__)

_ID_NAMESPACE = uuid.UUID("2f6f7d6a-9a1e-4c6c-8b6e-3e1a5a1c9d42")
_SEARCH_ATTEMPTS = 2
_RETRY_DELAY_SECONDS = 1.0
_SCHEMAS: dict[str, models.PayloadSchemaType] = {
    "keyword": models.PayloadSchemaType.KEYWORD,
    "integer": models.PayloadSchemaType.INTEGER,
}

type IndexKind = Literal["keyword", "integer"]
type SearchMode = Literal["hybrid", "dense", "sparse"]


class QdrantVectorStore(VectorStore):
    def __init__(
        self,
        client: AsyncQdrantClient,
        collection: str,
        dimensions: int,
        payload_index_fields: dict[str, IndexKind] | None = None,
        prefetch_multiplier: int = 4,
        search_mode: SearchMode = "hybrid",
    ) -> None:
        """``search_mode`` drops one leg of the hybrid query — useful for
        measuring what dense and lexical retrieval each contribute."""
        self._client = client
        self._collection = collection
        self._dimensions = dimensions
        self._payload_index_fields = payload_index_fields or {}
        self._prefetch_multiplier = prefetch_multiplier
        self._search_mode = search_mode
        self._encoder = SparseEncoder()

    async def ensure_ready(self) -> None:
        if await self._client.collection_exists(self._collection):
            return
        await self._client.create_collection(
            collection_name=self._collection,
            vectors_config={
                "dense": models.VectorParams(
                    size=self._dimensions, distance=models.Distance.COSINE
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )
        for field, kind in self._payload_index_fields.items():
            await self._client.create_payload_index(
                self._collection, field_name=f"metadata.{field}", field_schema=_SCHEMAS[kind]
            )

    async def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        points = [
            models.PointStruct(
                id=_point_id(chunk.id),
                vector={"dense": embedding, "sparse": self._sparse(chunk.embedding_text)},
                payload=_payload(chunk),
            )
            for chunk, embedding in zip(chunks, embeddings, strict=True)
        ]
        try:
            await self._client.upsert(self._collection, points=points)
        except Exception as error:
            raise VectorStoreError(f"upsert of {len(points)} points failed: {error}") from error

    async def search(
        self,
        query_embedding: list[float],
        query_text: str,
        top_k: int,
        filters: Metadata | None = None,
    ) -> list[ScoredChunk]:
        query_filter = _filter(filters)
        prefetch_limit = top_k * self._prefetch_multiplier
        prefetch = []
        if self._search_mode in ("hybrid", "dense"):
            prefetch.append(
                models.Prefetch(
                    query=query_embedding, using="dense", limit=prefetch_limit, filter=query_filter
                )
            )
        sparse = self._sparse(query_text)
        if self._search_mode in ("hybrid", "sparse") and sparse.indices:
            prefetch.append(
                models.Prefetch(
                    query=sparse, using="sparse", limit=prefetch_limit, filter=query_filter
                )
            )
        if not prefetch:
            return []
        response = await self._query(prefetch, top_k)
        return [
            ScoredChunk(chunk=_to_chunk(point.payload or {}), score=point.score)
            for point in response.points
        ]

    async def _query(
        self, prefetch: list[models.Prefetch], top_k: int
    ) -> models.QueryResponse:
        """Retries once: a client held open across slow work often finds its
        connection closed underneath it, and one reconnect is cheaper than
        losing an hour of a benchmark run."""
        for attempt in range(_SEARCH_ATTEMPTS):
            try:
                return await self._client.query_points(
                    self._collection,
                    prefetch=prefetch,
                    query=models.FusionQuery(fusion=models.Fusion.RRF),
                    limit=top_k,
                    with_payload=True,
                )
            except Exception as error:
                if attempt == _SEARCH_ATTEMPTS - 1:
                    raise VectorStoreError(f"search failed: {_describe(error)}") from error
                logger.warning(
                    "search attempt %d failed (%s), retrying", attempt + 1, _describe(error)
                )
                await asyncio.sleep(_RETRY_DELAY_SECONDS)
        raise VectorStoreError("search failed: retries exhausted")

    async def delete_document(self, document_id: str) -> None:
        await self._client.delete(
            self._collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document_id", match=models.MatchValue(value=document_id)
                        )
                    ]
                )
            ),
        )

    async def count(self) -> int:
        return (await self._client.count(self._collection)).count

    def _sparse(self, text: str) -> models.SparseVector:
        encoded = self._encoder.encode(text)
        return models.SparseVector(indices=encoded.indices, values=encoded.values)


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_ID_NAMESPACE, chunk_id))


def _payload(chunk: Chunk) -> dict[str, Any]:
    return {
        "chunk_id": chunk.id,
        "document_id": chunk.document_id,
        "content": chunk.content,
        "chunk_index": chunk.index,
        "parent_id": chunk.parent_id,
        "context": chunk.context,
        "metadata": dict(chunk.metadata),
    }


def _to_chunk(payload: dict[str, Any]) -> Chunk:
    return Chunk(
        id=payload["chunk_id"],
        document_id=payload["document_id"],
        content=payload["content"],
        index=payload["chunk_index"],
        parent_id=payload["parent_id"],
        context=payload["context"],
        metadata=cast(Metadata, payload["metadata"]),
    )


def _filter(filters: Metadata | None) -> models.Filter | None:
    if not filters:
        return None
    return models.Filter(must=[_condition(field, value) for field, value in filters.items()])


def _condition(field: str, value: str | int | float | bool) -> models.FieldCondition:
    key = f"metadata.{field}"
    if isinstance(value, float):
        return models.FieldCondition(key=key, range=models.Range(gte=value, lte=value))
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def _describe(error: Exception) -> str:
    """Some client exceptions stringify to nothing, which hides an outage."""
    return str(error) or type(error).__name__
