"""Request/response models — the API's contract, separate from the domain."""

from dataclasses import asdict
from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints

from rag.domain.models import Answer, ScoredChunk

type FilterValue = str | int | float | bool

Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class QueryRequest(BaseModel):
    question: Question
    top_k: int = Field(default=8, ge=1, le=50)
    filters: dict[str, FilterValue] = Field(default_factory=dict)


class SourceResponse(BaseModel):
    chunk_id: str
    document_id: str
    content: str
    score: float
    metadata: dict[str, FilterValue]

    @classmethod
    def from_scored(cls, scored: ScoredChunk) -> "SourceResponse":
        return cls(
            chunk_id=scored.chunk.id,
            document_id=scored.chunk.document_id,
            content=scored.chunk.content,
            score=scored.score,
            metadata=scored.chunk.metadata,
        )


class CitationResponse(BaseModel):
    marker: str
    chunk_id: str
    document_id: str
    snippet: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[CitationResponse]
    sources: list[SourceResponse]

    @classmethod
    def from_answer(cls, answer: Answer) -> "QueryResponse":
        return cls(
            answer=answer.text,
            citations=[CitationResponse(**asdict(c)) for c in answer.citations],
            sources=[SourceResponse.from_scored(s) for s in answer.sources],
        )


class SearchResponse(BaseModel):
    results: list[SourceResponse]


class IngestRequest(BaseModel):
    path: str


class IngestResponse(BaseModel):
    documents_ingested: int
    documents_failed: int
    chunks_indexed: int
    parents_stored: int
    failures: list[str]


class HealthResponse(BaseModel):
    status: str
    indexed_chunks: int
