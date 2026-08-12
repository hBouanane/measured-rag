from rag.application.ingestion import IngestionPipeline
from tests.factories import make_chunk, make_document
from tests.fakes import (
    FakeChunker,
    FakeDocumentStore,
    FakeEmbedder,
    FakeVectorStore,
    ListSource,
    RecordingEnricher,
)


def make_pipeline(
    chunker: FakeChunker,
) -> tuple[IngestionPipeline, FakeVectorStore, FakeDocumentStore]:
    vector_store = FakeVectorStore()
    document_store = FakeDocumentStore()
    pipeline = IngestionPipeline(
        chunker=chunker,
        embedder=FakeEmbedder(),
        vector_store=vector_store,
        document_store=document_store,
    )
    return pipeline, vector_store, document_store


async def test_flat_chunks_are_all_indexed() -> None:
    chunker = FakeChunker({"doc-1": [make_chunk("c1"), make_chunk("c2")]})
    pipeline, vector_store, document_store = make_pipeline(chunker)

    report = await pipeline.ingest(ListSource([make_document()]))

    assert report.chunks_indexed == 2
    assert set(vector_store.chunks) == {"c1", "c2"}
    assert document_store.chunks == {}


async def test_parents_go_to_document_store_not_the_index() -> None:
    chunks = [
        make_chunk("parent"),
        make_chunk("child-1", parent_id="parent"),
        make_chunk("child-2", parent_id="parent"),
    ]
    pipeline, vector_store, document_store = make_pipeline(FakeChunker({"doc-1": chunks}))

    report = await pipeline.ingest(ListSource([make_document()]))

    assert set(vector_store.chunks) == {"child-1", "child-2"}
    assert set(document_store.chunks) == {"parent"}
    assert (report.chunks_indexed, report.parents_stored) == (2, 1)


async def test_parents_are_enriched_too() -> None:
    """Retrieval hands parents to the reranker and the generator, so a bare
    parent throws away the identity its children were matched on."""
    chunks = [make_chunk("parent"), make_chunk("child", parent_id="parent")]
    vector_store = FakeVectorStore()
    document_store = FakeDocumentStore()
    pipeline = IngestionPipeline(
        chunker=FakeChunker({"doc-1": chunks}),
        embedder=FakeEmbedder(),
        vector_store=vector_store,
        document_store=document_store,
        enricher=RecordingEnricher("company: ACME"),
    )

    await pipeline.ingest(ListSource([make_document()]))

    assert document_store.chunks["parent"].context == "company: ACME"
    assert vector_store.chunks["child"].context == "company: ACME"


async def test_reingestion_deletes_before_upserting() -> None:
    pipeline, vector_store, _ = make_pipeline(FakeChunker({"doc-1": [make_chunk("c1")]}))

    await pipeline.ingest(ListSource([make_document()]))

    assert vector_store.events.index("delete:doc-1") < vector_store.events.index("upsert:1")


async def test_one_bad_document_does_not_stop_the_run() -> None:
    chunker = FakeChunker({"doc-ok": [make_chunk("c1", document_id="doc-ok")]})
    pipeline, vector_store, _ = make_pipeline(chunker)

    report = await pipeline.ingest(
        ListSource([make_document("doc-bad"), make_document("doc-ok")])
    )

    assert report.documents_ingested == 1
    assert report.failures == ["doc-bad"]
    assert set(vector_store.chunks) == {"c1"}
