"""The bundle of application services the API needs — built by the composition root."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from rag.application.answering import AnswerService
from rag.application.ingestion import IngestionPipeline
from rag.application.retrieval import RetrievalService
from rag.application.routing import QueryRouter
from rag.ports.sources import DocumentSource
from rag.ports.vector_store import VectorStore


@dataclass(frozen=True, slots=True)
class AppServices:
    answers: AnswerService
    retrieval: RetrievalService
    router: QueryRouter
    ingestion: IngestionPipeline
    vector_store: VectorStore
    source_factory: Callable[[Path], DocumentSource]
