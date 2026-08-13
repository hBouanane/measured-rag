import json
from pathlib import Path

from fastapi.testclient import TestClient

from rag.adapters.sources.jsonl import JsonlDirectorySource
from rag.api.app import AppServices, create_app
from rag.application.answering import AnswerService
from rag.application.expansion.parents import ParentExpander
from rag.application.ingestion import IngestionPipeline
from rag.application.retrieval import RetrievalService
from rag.application.routing import QueryRouter
from rag.ports.sources import DocumentSource
from tests.factories import scored
from tests.fakes import (
    FakeChat,
    FakeChunker,
    FakeDocumentStore,
    FakeEmbedder,
    FakeReranker,
    FakeVectorStore,
)


def make_client(
    vector_store: FakeVectorStore | None = None,
    router_chat: FakeChat | None = None,
    answer_chat: FakeChat | None = None,
    chunker: FakeChunker | None = None,
) -> TestClient:
    vector_store = vector_store or FakeVectorStore()
    router = QueryRouter(
        router_chat or FakeChat(), corpus_description="test", filterable_fields={"company": "x"}
    )
    retrieval = RetrievalService(
        embedder=FakeEmbedder(),
        vector_store=vector_store,
        expander=ParentExpander(FakeDocumentStore()),
        reranker=FakeReranker(),
    )
    services = AppServices(
        answers=AnswerService(router=router, retrieval=retrieval, chat=answer_chat or FakeChat()),
        retrieval=retrieval,
        router=router,
        ingestion=IngestionPipeline(
            chunker=chunker or FakeChunker({}),
            embedder=FakeEmbedder(),
            vector_store=vector_store,
            document_store=FakeDocumentStore(),
        ),
        vector_store=vector_store,
        source_factory=jsonl_source,
    )
    return TestClient(create_app(services))


def jsonl_source(path: Path) -> DocumentSource:
    return JsonlDirectorySource(path)


def lookup_reply(query: str) -> dict[str, object]:
    return {"intent": "lookup", "sub_queries": [query], "filters": {}}


def test_query_returns_answer_with_citations_and_sources() -> None:
    vector_store = FakeVectorStore()
    vector_store.results_by_query = {"q": [scored("c1", 0.9)]}
    router_chat, answer_chat = FakeChat(), FakeChat()
    router_chat.json_replies.append(lookup_reply("q"))
    answer_chat.text_replies.append("The answer [1].")

    response = make_client(vector_store, router_chat, answer_chat).post(
        "/query", json={"question": "q"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "The answer [1]."
    assert body["citations"][0]["chunk_id"] == "c1"
    assert body["sources"][0]["chunk_id"] == "c1"


def test_search_returns_scored_chunks_without_generation() -> None:
    vector_store = FakeVectorStore()
    vector_store.results_by_query = {"find me": [scored("c1", 0.9), scored("c2", 0.8)]}
    router_chat = FakeChat()
    router_chat.json_replies.append(lookup_reply("find me"))

    response = make_client(vector_store, router_chat).post("/search", json={"question": "find me"})

    assert response.status_code == 200
    assert [r["chunk_id"] for r in response.json()["results"]] == ["c1", "c2"]


def test_upstream_model_failure_is_a_503_not_a_500() -> None:
    """An exhausted provider quota is unavailability, not a bug in this service."""
    vector_store = FakeVectorStore()
    vector_store.results_by_query = {"q": [scored("c1", 0.9)]}
    router_chat, answer_chat = FakeChat(), FakeChat()
    router_chat.json_replies.append(lookup_reply("q"))
    answer_chat.failing = True

    response = make_client(vector_store, router_chat, answer_chat).post(
        "/query", json={"question": "q"}
    )

    assert response.status_code == 503


def test_empty_question_is_rejected() -> None:
    response = make_client().post("/query", json={"question": "  "})

    assert response.status_code == 422


def test_health_reports_indexed_chunks() -> None:
    response = make_client().get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "indexed_chunks": 0}


def test_ingest_runs_the_pipeline_over_a_jsonl_directory(tmp_path: Path) -> None:
    (tmp_path / "docs.jsonl").write_text(
        json.dumps({"id": "d1", "content": "some filing text"}), encoding="utf-8"
    )
    from tests.factories import make_chunk

    chunker = FakeChunker({"d1": [make_chunk("d1:0", document_id="d1")]})

    response = make_client(chunker=chunker).post("/ingest", json={"path": str(tmp_path)})

    assert response.status_code == 200
    body = response.json()
    assert body["documents_ingested"] == 1
    assert body["chunks_indexed"] == 1


def test_ingest_rejects_missing_directory() -> None:
    response = make_client().post("/ingest", json={"path": "C:/does/not/exist"})

    assert response.status_code == 400
