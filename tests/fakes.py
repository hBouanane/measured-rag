"""In-memory port implementations — every application test runs vendor-free."""

from collections import deque
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

from rag.domain.errors import GenerationError, IngestionError
from rag.domain.models import Chunk, Document, Metadata, ScoredChunk
from rag.ports.chat import ChatMessage, ChatModel
from rag.ports.chunking import ChunkingStrategy
from rag.ports.document_store import DocumentStore
from rag.ports.embeddings import EmbeddingProvider
from rag.ports.enrichment import ChunkEnricher
from rag.ports.reranking import Reranker
from rag.ports.sources import DocumentSource
from rag.ports.vector_store import VectorStore


class FakeEmbedder(EmbeddingProvider):
    def __init__(self) -> None:
        self.embedded_documents: list[str] = []
        self.embedded_queries: list[str] = []

    @property
    def dimensions(self) -> int:
        return 3

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.embedded_documents.extend(texts)
        return [[float(len(text)), 0.0, 0.0] for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        self.embedded_queries.append(text)
        return [float(len(text)), 0.0, 0.0]


class FakeVectorStore(VectorStore):
    def __init__(self) -> None:
        self.chunks: dict[str, Chunk] = {}
        self.results_by_query: dict[str, list[ScoredChunk]] = {}
        self.search_calls: list[tuple[str, Metadata | None]] = []
        self.events: list[str] = []

    async def ensure_ready(self) -> None:
        self.events.append("ensure_ready")

    async def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        assert len(chunks) == len(embeddings)
        self.events.append(f"upsert:{len(chunks)}")
        for chunk in chunks:
            self.chunks[chunk.id] = chunk

    async def search(
        self,
        query_embedding: list[float],
        query_text: str,
        top_k: int,
        filters: Metadata | None = None,
    ) -> list[ScoredChunk]:
        self.search_calls.append((query_text, filters))
        results = self.results_by_query.get(query_text, [])
        if filters:
            results = [s for s in results if _matches(s, filters)]
        return results[:top_k]

    async def delete_document(self, document_id: str) -> None:
        self.events.append(f"delete:{document_id}")
        self.chunks = {
            chunk_id: chunk
            for chunk_id, chunk in self.chunks.items()
            if chunk.document_id != document_id
        }

    async def count(self) -> int:
        return len(self.chunks)


def _matches(scored: ScoredChunk, filters: Metadata) -> bool:
    return all(scored.chunk.metadata.get(field) == value for field, value in filters.items())


class FakeDocumentStore(DocumentStore):
    def __init__(self) -> None:
        self.chunks: dict[str, Chunk] = {}

    async def put(self, chunks: list[Chunk]) -> None:
        for chunk in chunks:
            self.chunks[chunk.id] = chunk

    async def get(self, chunk_ids: list[str]) -> dict[str, Chunk]:
        return {cid: self.chunks[cid] for cid in chunk_ids if cid in self.chunks}

    async def window(self, document_id: str, first_index: int, last_index: int) -> list[Chunk]:
        matching = [
            chunk
            for chunk in self.chunks.values()
            if chunk.document_id == document_id and first_index <= chunk.index <= last_index
        ]
        return sorted(matching, key=lambda chunk: chunk.index)


class FakeChat(ChatModel):
    def __init__(self) -> None:
        self.text_replies: deque[str] = deque()
        self.json_replies: deque[dict[str, Any]] = deque()
        self.calls: list[list[ChatMessage]] = []
        self.failing = False

    async def complete(self, messages: list[ChatMessage], max_tokens: int = 1024) -> str:
        if self.failing:
            raise GenerationError("scripted failure")
        self.calls.append(messages)
        return self.text_replies.popleft() if self.text_replies else "reply"

    async def complete_json(
        self, messages: list[ChatMessage], schema: dict[str, Any]
    ) -> dict[str, Any]:
        if self.failing:
            raise GenerationError("scripted failure")
        self.calls.append(messages)
        return self.json_replies.popleft()


class FakeReranker(Reranker):
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[ScoredChunk]]] = []

    async def rerank(
        self, query: str, candidates: list[ScoredChunk], top_k: int
    ) -> list[ScoredChunk]:
        self.calls.append((query, candidates))
        return candidates[:top_k]


class FakeChunker(ChunkingStrategy):
    def __init__(self, chunks_by_document: dict[str, list[Chunk]]) -> None:
        self._chunks_by_document = chunks_by_document

    def chunk(self, document: Document) -> list[Chunk]:
        if document.id not in self._chunks_by_document:
            raise IngestionError(f"no chunks scripted for {document.id}")
        return self._chunks_by_document[document.id]


class RecordingEnricher(ChunkEnricher):
    """Stamps a fixed context so tests can tell which enrichment path ran."""

    def __init__(self, marker: str) -> None:
        self._marker = marker
        self.calls = 0

    async def enrich(self, document: Document, chunks: list[Chunk]) -> list[Chunk]:
        self.calls += 1
        return [replace(chunk, context=self._marker) for chunk in chunks]


class ListSource(DocumentSource):
    def __init__(self, documents: list[Document]) -> None:
        self._documents = documents

    def documents(self) -> Iterator[Document]:
        yield from self._documents
