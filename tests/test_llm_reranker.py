from dataclasses import replace

from rag.adapters.reranking.llm_reranker import LlmReranker
from rag.domain.models import ScoredChunk
from tests.factories import make_chunk, scored
from tests.fakes import FakeChat


def candidates() -> list[ScoredChunk]:
    return [scored("a", 0.9), scored("b", 0.8), scored("c", 0.7)]


async def test_reorders_candidates_by_model_ranking() -> None:
    chat = FakeChat()
    chat.json_replies.append({"ranking": [2, 0, 1]})

    result = await LlmReranker(chat).rerank("q", candidates(), top_k=3)

    assert [s.chunk.id for s in result] == ["c", "a", "b"]
    assert result[0].score > result[1].score > result[2].score


async def test_top_k_cuts_after_reranking() -> None:
    chat = FakeChat()
    chat.json_replies.append({"ranking": [2, 0, 1]})

    result = await LlmReranker(chat).rerank("q", candidates(), top_k=1)

    assert [s.chunk.id for s in result] == ["c"]


async def test_bad_indices_are_dropped_and_missing_ones_appended() -> None:
    chat = FakeChat()
    chat.json_replies.append({"ranking": [7, 1, 1]})

    result = await LlmReranker(chat).rerank("q", candidates(), top_k=3)

    assert [s.chunk.id for s in result] == ["b", "a", "c"]


async def test_prompt_carries_the_chunk_context() -> None:
    """The reranker must see the same identity the first stage matched on,
    or it re-sorts by topic alone and undoes enrichment."""
    chat = FakeChat()
    chat.json_replies.append({"ranking": [0]})
    described = ScoredChunk(
        chunk=replace(make_chunk("a"), context="company: NVDA | section: Item 7A"), score=0.9
    )

    await LlmReranker(chat).rerank("q", [described], top_k=1)

    assert "NVDA" in chat.calls[0][-1].content


async def test_model_failure_returns_first_stage_order() -> None:
    chat = FakeChat()
    chat.failing = True

    result = await LlmReranker(chat).rerank("q", candidates(), top_k=2)

    assert [s.chunk.id for s in result] == ["a", "b"]


async def test_long_candidates_are_truncated_in_the_prompt() -> None:
    chat = FakeChat()
    chat.json_replies.append({"ranking": [0]})
    long_candidate = ScoredChunk(chunk=make_chunk("a", content="x" * 10_000), score=0.9)

    await LlmReranker(chat, max_candidate_chars=300).rerank("q", [long_candidate], top_k=1)

    prompt = chat.calls[0][-1].content
    assert "x" * 301 not in prompt
