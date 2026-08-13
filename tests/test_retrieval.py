from rag.application.expansion.neighbors import NeighborExpander
from rag.application.expansion.none import NoExpansion
from rag.application.expansion.parents import ParentExpander
from rag.application.retrieval import RetrievalService
from rag.domain.models import QueryIntent, RoutedQuery, ScoredChunk
from rag.ports.expansion import ContextExpander
from tests.factories import make_chunk, scored
from tests.fakes import FakeDocumentStore, FakeEmbedder, FakeReranker, FakeVectorStore


def make_service(
    vector_store: FakeVectorStore,
    document_store: FakeDocumentStore | None = None,
    reranker: FakeReranker | None = None,
    expander: ContextExpander | None = None,
) -> RetrievalService:
    return RetrievalService(
        embedder=FakeEmbedder(),
        vector_store=vector_store,
        expander=expander or ParentExpander(document_store or FakeDocumentStore()),
        reranker=reranker or FakeReranker(),
    )


def routed(*sub_queries: str, original: str = "original question") -> RoutedQuery:
    return RoutedQuery(
        original=original, intent=QueryIntent.SYNTHESIS, sub_queries=sub_queries or (original,)
    )


async def test_chunk_found_by_both_sub_queries_ranks_first() -> None:
    vector_store = FakeVectorStore()
    vector_store.results_by_query = {
        "q-one": [scored("only-one", 0.99), scored("shared", 0.5)],
        "q-two": [scored("shared", 0.6), scored("only-two", 0.55)],
    }

    results = await make_service(vector_store).retrieve(routed("q-one", "q-two"))

    assert results[0].chunk.id == "shared"


async def test_children_are_swapped_for_their_parent_once() -> None:
    document_store = FakeDocumentStore()
    await document_store.put([make_chunk("parent", content="the whole section")])
    vector_store = FakeVectorStore()
    vector_store.results_by_query = {
        "q": [
            scored("child-1", 0.9, parent_id="parent"),
            scored("child-2", 0.8, parent_id="parent"),
        ]
    }

    results = await make_service(vector_store, document_store).retrieve(routed("q"))

    assert [s.chunk.id for s in results] == ["parent"]
    assert results[0].chunk.content == "the whole section"


async def test_expansion_strategy_is_injected() -> None:
    document_store = FakeDocumentStore()
    await document_store.put([make_chunk("parent", content="the whole section")])
    vector_store = FakeVectorStore()
    vector_store.results_by_query = {"q": [scored("child-1", 0.9, parent_id="parent")]}
    service = make_service(vector_store, expander=NoExpansion())

    results = await service.retrieve(routed("q"))

    assert [r.chunk.id for r in results] == ["child-1"]


async def test_neighbor_expansion_widens_the_match() -> None:
    document_store = FakeDocumentStore()
    await document_store.put(
        [make_chunk(f"c{i}", index=i, content=f"part {i}") for i in range(3)]
    )
    vector_store = FakeVectorStore()
    vector_store.results_by_query = {"q": [ScoredChunk(chunk=make_chunk("c1", index=1), score=0.9)]}
    service = make_service(vector_store, expander=NeighborExpander(document_store, window=1))

    results = await service.retrieve(routed("q"))

    assert results[0].chunk.content == "part 0 part 1 part 2"


async def test_reranker_gets_the_original_question() -> None:
    vector_store = FakeVectorStore()
    vector_store.results_by_query = {"rewritten": [scored("c", 1.0)]}
    reranker = FakeReranker()

    await make_service(vector_store, reranker=reranker).retrieve(
        routed("rewritten", original="what the user actually asked")
    )

    query, candidates = reranker.calls[0]
    assert query == "what the user actually asked"
    assert [s.chunk.id for s in candidates] == ["c"]


async def test_filters_reach_the_vector_store() -> None:
    vector_store = FakeVectorStore()
    query = RoutedQuery(
        original="q",
        intent=QueryIntent.LOOKUP,
        sub_queries=("q",),
        filters={"company": "NVDA"},
    )

    await make_service(vector_store).retrieve(query)

    assert vector_store.search_calls[0] == ("q", {"company": "NVDA"})


async def test_over_constrained_filters_fall_back_to_an_unfiltered_search() -> None:
    """A router that invents a filter must not silently zero out recall."""
    vector_store = FakeVectorStore()
    vector_store.results_by_query = {"q": [scored("c1", 0.9)]}
    query = RoutedQuery(
        original="q",
        intent=QueryIntent.LOOKUP,
        sub_queries=("q",),
        filters={"form_type": "10-Q"},
    )

    results = await make_service(vector_store).retrieve(query)

    assert [r.chunk.id for r in results] == ["c1"]
    assert vector_store.search_calls == [("q", {"form_type": "10-Q"}), ("q", None)]


async def test_no_fallback_when_the_filtered_search_finds_something() -> None:
    vector_store = FakeVectorStore()
    matching = ScoredChunk(
        chunk=make_chunk("c1", metadata={"company": "NVDA"}), score=0.9
    )
    vector_store.results_by_query = {"q": [matching]}
    query = RoutedQuery(
        original="q",
        intent=QueryIntent.LOOKUP,
        sub_queries=("q",),
        filters={"company": "NVDA"},
    )

    await make_service(vector_store).retrieve(query)

    assert len(vector_store.search_calls) == 1


async def test_top_k_limits_the_final_result() -> None:
    vector_store = FakeVectorStore()
    vector_store.results_by_query = {
        "q": [ScoredChunk(chunk=make_chunk(f"c{i}"), score=1.0 - i / 10) for i in range(10)]
    }

    results = await make_service(vector_store).retrieve(routed("q"), top_k=3)

    assert len(results) == 3
