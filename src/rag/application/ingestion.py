"""Ingestion pipeline — chunk, contextualize, embed, index. Idempotent per document."""

import asyncio
import logging
from dataclasses import dataclass, field
from itertools import batched

from rag.domain.errors import RagError
from rag.domain.models import Chunk, Document
from rag.ports.chunking import ChunkingStrategy
from rag.ports.document_store import DocumentStore
from rag.ports.embeddings import EmbeddingProvider
from rag.ports.sources import DocumentSource
from rag.ports.vector_store import VectorStore

from .contextualizer import ChunkContextualizer

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class IngestReport:
    """What an ingestion run accomplished."""

    documents_ingested: int = 0
    documents_failed: int = 0
    chunks_indexed: int = 0
    parents_stored: int = 0
    failures: list[str] = field(default_factory=list)  # document ids that failed


class IngestionPipeline:
    """Drives a DocumentSource through chunking, enrichment, embedding, and indexing."""

    def __init__(
        self,
        chunker: ChunkingStrategy,
        embedder: EmbeddingProvider,
        vector_store: VectorStore,
        document_store: DocumentStore,
        contextualizer: ChunkContextualizer | None = None,
        document_concurrency: int = 4,
    ) -> None:
        self._chunker = chunker
        self._embedder = embedder
        self._vector_store = vector_store
        self._document_store = document_store
        self._contextualizer = contextualizer
        self._document_concurrency = document_concurrency

    async def ingest(self, source: DocumentSource) -> IngestReport:
        """Ingest every document the source yields; failures are recorded, not fatal."""
        await self._vector_store.ensure_ready()
        report = IngestReport()

        for batch in batched(source.documents(), self._document_concurrency):
            results = await asyncio.gather(
                *(self.ingest_document(doc) for doc in batch), return_exceptions=True
            )
            for document, result in zip(batch, results, strict=True):
                self._record(report, document, result)
            total = report.documents_ingested + report.documents_failed
            if total % 100 < self._document_concurrency:
                logger.info(
                    "ingested %d documents (%d chunks, %d failures)",
                    report.documents_ingested,
                    report.chunks_indexed,
                    report.documents_failed,
                )
        return report

    async def ingest_document(self, document: Document) -> tuple[int, int]:
        """Ingest one document. Returns (leaf chunks indexed, parent chunks stored)."""
        # TODO(you): chunk, split parents from leaves, contextualize leaves if configured, embed
        # their embedding_text, delete old vectors for the document, upsert, and put parents in the
        # document store — see LEARNING_PATH.md
        raise NotImplementedError

    @staticmethod
    def _record(
        report: IngestReport, document: Document, result: tuple[int, int] | BaseException
    ) -> None:
        if isinstance(result, BaseException):
            if not isinstance(result, RagError):
                raise result  # programming errors should crash, not be swallowed
            logger.error("failed to ingest %s: %s", document.id, result)
            report.documents_failed += 1
            report.failures.append(document.id)
            return
        indexed, parents = result
        report.documents_ingested += 1
        report.chunks_indexed += indexed
        report.parents_stored += parents


def _split_hierarchy(chunks: list[Chunk]) -> tuple[list[Chunk], list[Chunk]]:
    """Separate parent chunks (referenced by others) from indexable leaf chunks."""
    # TODO(you): a parent is any chunk whose id appears as another chunk's parent_id; everything
    # else is a leaf — see LEARNING_PATH.md
    raise NotImplementedError
