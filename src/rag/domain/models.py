"""Core domain models — pure data, no framework or vendor imports."""

from dataclasses import dataclass, field
from enum import StrEnum

type MetadataValue = str | int | float | bool
type Metadata = dict[str, MetadataValue]


@dataclass(frozen=True, slots=True)
class Document:
    """A source document as delivered by a DocumentSource (e.g. one SEC filing section)."""

    id: str
    content: str
    metadata: Metadata = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Chunk:
    """A retrieval unit.

    ``context`` — situating blurb prepended for indexing (contextual retrieval).
    ``parent_id`` — link from a small searchable child to its larger parent (small-to-big).
    """

    id: str
    document_id: str
    content: str
    index: int
    metadata: Metadata = field(default_factory=dict)
    parent_id: str | None = None
    context: str | None = None

    @property
    def embedding_text(self) -> str:
        if self.context:
            return f"{self.context}\n\n{self.content}"
        return self.content


@dataclass(frozen=True, slots=True)
class ScoredChunk:
    """A chunk with a relevance score from retrieval or reranking (higher is better)."""

    chunk: Chunk
    score: float


class QueryIntent(StrEnum):
    """What kind of answer the user is after — decides the retrieval strategy."""

    LOOKUP = "lookup"
    SYNTHESIS = "synthesis"
    COMPARISON = "comparison"


@dataclass(frozen=True, slots=True)
class RoutedQuery:
    """The router's reading of a raw user query."""

    original: str
    intent: QueryIntent
    sub_queries: tuple[str, ...]
    filters: Metadata = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Citation:
    """A pointer from an answer back to the chunk that supports it."""

    marker: str
    chunk_id: str
    document_id: str
    snippet: str


@dataclass(frozen=True, slots=True)
class Answer:
    """A generated answer with its supporting evidence."""

    text: str
    citations: tuple[Citation, ...]
    sources: tuple[ScoredChunk, ...]
