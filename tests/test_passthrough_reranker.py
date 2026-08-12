from rag.adapters.reranking.passthrough import PassthroughReranker
from tests.factories import scored


async def test_keeps_first_stage_order() -> None:
    candidates = [scored("a", 0.9), scored("b", 0.8), scored("c", 0.7)]

    results = await PassthroughReranker().rerank("q", candidates, top_k=3)

    assert [r.chunk.id for r in results] == ["a", "b", "c"]


async def test_applies_top_k() -> None:
    candidates = [scored("a", 0.9), scored("b", 0.8), scored("c", 0.7)]

    results = await PassthroughReranker().rerank("q", candidates, top_k=2)

    assert [r.chunk.id for r in results] == ["a", "b"]


async def test_no_candidates_returns_empty() -> None:
    assert await PassthroughReranker().rerank("q", [], top_k=5) == []
