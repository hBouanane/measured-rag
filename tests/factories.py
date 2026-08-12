from rag.domain.models import Chunk, Document, Metadata, ScoredChunk


def make_document(
    doc_id: str = "doc-1",
    content: str = "full document text",
    metadata: Metadata | None = None,
) -> Document:
    return Document(id=doc_id, content=content, metadata=metadata or {})


def make_chunk(
    chunk_id: str,
    document_id: str = "doc-1",
    content: str | None = None,
    index: int = 0,
    parent_id: str | None = None,
    metadata: Metadata | None = None,
) -> Chunk:
    return Chunk(
        id=chunk_id,
        document_id=document_id,
        content=content or f"content of {chunk_id}",
        index=index,
        parent_id=parent_id,
        metadata=metadata or {},
    )


def scored(chunk_id: str, score: float, parent_id: str | None = None) -> ScoredChunk:
    return ScoredChunk(chunk=make_chunk(chunk_id, parent_id=parent_id), score=score)
