from dataclasses import asdict, replace
from pathlib import Path

from fastapi import APIRouter, HTTPException

from .deps import Services
from .schemas import (
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    SearchResponse,
    SourceResponse,
)

router = APIRouter()


@router.post("/query")
async def query(request: QueryRequest, services: Services) -> QueryResponse:
    answer = await services.answers.answer(
        request.question, top_k=request.top_k, filters=request.filters or None
    )
    return QueryResponse.from_answer(answer)


@router.post("/search")
async def search(request: QueryRequest, services: Services) -> SearchResponse:
    routed = await services.router.route(request.question)
    if request.filters:
        routed = replace(routed, filters={**routed.filters, **request.filters})
    results = await services.retrieval.retrieve(routed, top_k=request.top_k)
    return SearchResponse(results=[SourceResponse.from_scored(s) for s in results])


@router.post("/ingest")
async def ingest(request: IngestRequest, services: Services) -> IngestResponse:
    path = Path(request.path)
    if not path.is_dir():
        raise HTTPException(status_code=400, detail=f"not a directory: {path}")
    report = await services.ingestion.ingest(services.source_factory(path))
    return IngestResponse(**asdict(report))


@router.get("/health")
async def health(services: Services) -> HealthResponse:
    return HealthResponse(status="ok", indexed_chunks=await services.vector_store.count())
