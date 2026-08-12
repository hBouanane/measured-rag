import pytest

from rag.adapters.local.reranker import LocalReranker
from rag.domain.models import ScoredChunk
from tests.factories import make_chunk

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def reranker() -> LocalReranker:
    return LocalReranker(model="Xenova/ms-marco-MiniLM-L-6-v2")


def candidate(chunk_id: str, content: str, score: float = 0.5) -> ScoredChunk:
    return ScoredChunk(chunk=make_chunk(chunk_id, content=content), score=score)


async def test_promotes_the_relevant_passage(reranker: LocalReranker) -> None:
    candidates = [
        candidate("noise", "The cafeteria serves lunch at noon on weekdays."),
        candidate("answer", "A yield curve decrease would reduce fair value by $0.2 billion."),
    ]

    results = await reranker.rerank("How does the yield curve affect fair value?", candidates, 2)

    assert [r.chunk.id for r in results] == ["answer", "noise"]


async def test_scores_descend(reranker: LocalReranker) -> None:
    candidates = [
        candidate("a", "Revenue grew sharply in the data center segment."),
        candidate("b", "Employees receive dental insurance."),
        candidate("c", "Data center revenue rose 61% year over year."),
    ]

    results = await reranker.rerank("data center revenue growth", candidates, 3)

    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


async def test_top_k_truncates(reranker: LocalReranker) -> None:
    candidates = [candidate(f"c{i}", f"passage number {i} about revenue") for i in range(5)]

    results = await reranker.rerank("revenue", candidates, 2)

    assert len(results) == 2


async def test_no_candidates_returns_empty(reranker: LocalReranker) -> None:
    assert await reranker.rerank("q", [], 5) == []
