import pytest
from qdrant_client import AsyncQdrantClient

from rag.adapters.qdrant.store import QdrantVectorStore
from rag.domain.errors import VectorStoreError
from rag.domain.models import Chunk


def make_store(client: AsyncQdrantClient) -> QdrantVectorStore:
    return QdrantVectorStore(
        client,
        collection="test",
        dimensions=3,
        payload_index_fields={"company": "keyword", "fiscal_year": "integer"},
    )


def chunk(
    chunk_id: str,
    content: str,
    company: str = "ACME",
    document_id: str = "doc-1",
    parent_id: str | None = None,
) -> Chunk:
    return Chunk(
        id=chunk_id,
        document_id=document_id,
        content=content,
        index=0,
        metadata={"company": company, "fiscal_year": 2025},
        parent_id=parent_id,
        context="ctx",
    )


async def test_ensure_ready_is_idempotent() -> None:
    store = make_store(AsyncQdrantClient(location=":memory:"))

    await store.ensure_ready()
    await store.ensure_ready()

    assert await store.count() == 0


async def test_upsert_then_dense_search_roundtrips_the_chunk() -> None:
    store = make_store(AsyncQdrantClient(location=":memory:"))
    await store.ensure_ready()
    original = chunk("doc-1:0", "data center revenue grew", parent_id="doc-1:p0")

    await store.upsert([original], [[1.0, 0.0, 0.0]])
    results = await store.search([1.0, 0.0, 0.0], "data center revenue", top_k=5)

    assert results[0].chunk == original


async def test_sparse_leg_finds_keyword_match_despite_distant_vector() -> None:
    store = make_store(AsyncQdrantClient(location=":memory:"))
    await store.ensure_ready()

    await store.upsert(
        [chunk("a", "zebra quantum banana"), chunk("b", "totally unrelated words")],
        [[0.0, 1.0, 0.0], [0.0, 0.9, 0.1]],
    )
    results = await store.search([1.0, 0.0, 0.0], "zebra", top_k=1)

    assert results[0].chunk.id == "a"


async def test_metadata_filter_restricts_results() -> None:
    store = make_store(AsyncQdrantClient(location=":memory:"))
    await store.ensure_ready()

    await store.upsert(
        [chunk("a", "revenue text", company="NVDA"), chunk("b", "revenue text", company="AMD")],
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
    )
    results = await store.search([1.0, 0.0, 0.0], "revenue", top_k=5, filters={"company": "NVDA"})

    assert [r.chunk.id for r in results] == ["a"]


async def test_dense_mode_ignores_the_lexical_leg() -> None:
    store = QdrantVectorStore(
        AsyncQdrantClient(location=":memory:"),
        collection="test",
        dimensions=3,
        search_mode="dense",
    )
    await store.ensure_ready()
    await store.upsert(
        [chunk("a", "zebra quantum banana"), chunk("b", "totally unrelated words")],
        [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
    )

    results = await store.search([1.0, 0.0, 0.0], "zebra", top_k=1)

    assert results[0].chunk.id == "b"


async def test_sparse_mode_ignores_the_dense_leg() -> None:
    store = QdrantVectorStore(
        AsyncQdrantClient(location=":memory:"),
        collection="test",
        dimensions=3,
        search_mode="sparse",
    )
    await store.ensure_ready()
    await store.upsert(
        [chunk("a", "zebra quantum banana"), chunk("b", "totally unrelated words")],
        [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
    )

    results = await store.search([1.0, 0.0, 0.0], "zebra", top_k=1)

    assert results[0].chunk.id == "a"


async def test_unreachable_store_names_the_failure() -> None:
    """An empty error message turns an outage into an unexplained crash — the
    exception type is the only clue when the server itself has gone away."""
    store = QdrantVectorStore(
        AsyncQdrantClient(url="http://127.0.0.1:1", timeout=1),
        collection="missing",
        dimensions=3,
    )

    with pytest.raises(VectorStoreError) as failure:
        await store.search([1.0, 0.0, 0.0], "q", top_k=1)

    assert str(failure.value).strip() != "search failed:"
    assert "search failed" in str(failure.value)


async def test_delete_document_removes_only_that_document() -> None:
    store = make_store(AsyncQdrantClient(location=":memory:"))
    await store.ensure_ready()

    await store.upsert(
        [chunk("a", "one", document_id="doc-1"), chunk("b", "two", document_id="doc-2")],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    )
    await store.delete_document("doc-1")

    assert await store.count() == 1
