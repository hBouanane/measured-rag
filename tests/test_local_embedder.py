import pytest

from rag.adapters.local.embedder import LocalEmbedder

pytestmark = pytest.mark.slow

MODEL = "BAAI/bge-small-en-v1.5"


@pytest.fixture(scope="module")
def embedder() -> LocalEmbedder:
    return LocalEmbedder(model=MODEL, dimensions=384)


async def test_reports_its_dimensions(embedder: LocalEmbedder) -> None:
    assert embedder.dimensions == 384


async def test_embeds_documents_in_order(embedder: LocalEmbedder) -> None:
    vectors = await embedder.embed_documents(["first text", "second text", "third text"])

    assert len(vectors) == 3
    assert all(len(v) == 384 for v in vectors)
    assert vectors[0] != vectors[1]


async def test_same_text_embeds_deterministically(embedder: LocalEmbedder) -> None:
    (first,) = await embedder.embed_documents(["net revenue increased"])
    (second,) = await embedder.embed_documents(["net revenue increased"])

    assert first == second


async def test_related_text_scores_higher_than_unrelated(embedder: LocalEmbedder) -> None:
    query = await embedder.embed_query("How much did revenue grow?")
    related, unrelated = await embedder.embed_documents(
        ["Revenue grew 61% year over year.", "The cafeteria serves lunch at noon."]
    )

    assert _dot(query, related) > _dot(query, unrelated)


async def test_empty_input_returns_no_vectors(embedder: LocalEmbedder) -> None:
    assert await embedder.embed_documents([]) == []


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))
