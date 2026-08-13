from rag.application.expansion.neighbors import NeighborExpander
from rag.application.expansion.none import NoExpansion
from rag.application.expansion.parents import ParentExpander
from rag.domain.models import ScoredChunk
from tests.factories import make_chunk, scored
from tests.fakes import FakeDocumentStore


async def store_with(*chunks: object) -> FakeDocumentStore:
    store = FakeDocumentStore()
    await store.put(list(chunks))  # type: ignore[arg-type]
    return store


def hit(chunk_id: str, index: int, score: float = 0.9) -> ScoredChunk:
    return ScoredChunk(chunk=make_chunk(chunk_id, index=index), score=score)


async def test_neighbors_stitch_the_surrounding_passage() -> None:
    store = await store_with(
        *(make_chunk(f"c{i}", index=i, content=f"part {i}") for i in range(5))
    )

    (expanded,) = await NeighborExpander(store, window=1).expand([hit("c2", 2)])

    assert expanded.chunk.content == "part 1 part 2 part 3"


async def test_neighbors_at_the_start_do_not_wrap() -> None:
    store = await store_with(
        *(make_chunk(f"c{i}", index=i, content=f"part {i}") for i in range(3))
    )

    (expanded,) = await NeighborExpander(store, window=1).expand([hit("c0", 0)])

    assert expanded.chunk.content == "part 0 part 1"


async def test_wider_window_reaches_further() -> None:
    store = await store_with(
        *(make_chunk(f"c{i}", index=i, content=f"part {i}") for i in range(6))
    )

    (expanded,) = await NeighborExpander(store, window=2).expand([hit("c3", 3)])

    assert expanded.chunk.content == "part 1 part 2 part 3 part 4 part 5"


async def test_overlapping_windows_are_returned_once() -> None:
    """Two adjacent hits describe the same passage; returning it twice would
    spend the answer's context budget on duplicated text."""
    store = await store_with(
        *(make_chunk(f"c{i}", index=i, content=f"part {i}") for i in range(5))
    )

    expanded = await NeighborExpander(store, window=1).expand([hit("c2", 2), hit("c3", 3, 0.8)])

    assert len(expanded) == 1
    assert expanded[0].chunk.content == "part 1 part 2 part 3 part 4"


async def test_expanded_chunk_keeps_the_best_score_and_identity() -> None:
    store = await store_with(
        *(make_chunk(f"c{i}", index=i, content=f"part {i}") for i in range(3))
    )

    (expanded,) = await NeighborExpander(store, window=1).expand([hit("c1", 1, score=0.77)])

    assert expanded.score == 0.77
    assert expanded.chunk.document_id == "doc-1"


async def test_missing_chunks_fall_back_to_the_hit_itself() -> None:
    (expanded,) = await NeighborExpander(FakeDocumentStore(), window=1).expand([hit("c1", 1)])

    assert expanded.chunk.id == "c1"


async def test_parent_expander_swaps_children_for_parents() -> None:
    store = await store_with(make_chunk("p0", content="the whole section"))
    child = ScoredChunk(chunk=make_chunk("c1", parent_id="p0"), score=0.9)

    (expanded,) = await ParentExpander(store).expand([child])

    assert expanded.chunk.content == "the whole section"


async def test_no_expansion_returns_candidates_untouched() -> None:
    candidates = [scored("a", 0.9), scored("b", 0.8)]

    assert await NoExpansion().expand(candidates) == candidates
