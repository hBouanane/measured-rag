from dataclasses import replace

import httpx
import pytest
import respx

from rag.adapters.openrouter.chat import OpenRouterChat
from rag.adapters.openrouter.embedder import OpenRouterEmbedder
from rag.adapters.openrouter.rate_limit import RateLimiter
from rag.adapters.openrouter.reranker import OpenRouterReranker
from rag.domain.errors import EmbeddingError, GenerationError
from rag.domain.models import ScoredChunk
from rag.ports.chat import ChatMessage
from tests.factories import make_chunk, scored

BASE = "https://openrouter.ai/api/v1"


def client() -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url=BASE, headers={"Authorization": "Bearer test"})


def embedding_payload(vectors: list[list[float]]) -> dict[str, object]:
    return {"data": [{"index": i, "embedding": v} for i, v in enumerate(vectors)]}


@respx.mock
async def test_embedder_batches_and_preserves_order() -> None:
    route = respx.post(f"{BASE}/embeddings").mock(
        side_effect=[
            httpx.Response(200, json=embedding_payload([[1.0], [2.0]])),
            httpx.Response(200, json=embedding_payload([[3.0]])),
        ]
    )
    embedder = OpenRouterEmbedder(client(), model="m", dimensions=1, batch_size=2)

    vectors = await embedder.embed_documents(["a", "b", "c"])

    assert vectors == [[1.0], [2.0], [3.0]]
    assert route.call_count == 2


@respx.mock
async def test_embedder_retries_on_429_then_succeeds() -> None:
    respx.post(f"{BASE}/embeddings").mock(
        side_effect=[
            httpx.Response(429),
            httpx.Response(200, json=embedding_payload([[1.0]])),
        ]
    )
    embedder = OpenRouterEmbedder(client(), model="m", dimensions=1, retry_base_delay=0.0)

    assert await embedder.embed_query("q") == [1.0]


@respx.mock
async def test_embedder_raises_domain_error_after_exhausted_retries() -> None:
    respx.post(f"{BASE}/embeddings").mock(return_value=httpx.Response(500))
    embedder = OpenRouterEmbedder(client(), model="m", dimensions=1, retry_base_delay=0.0)

    with pytest.raises(EmbeddingError):
        await embedder.embed_query("q")


@respx.mock
async def test_chat_complete_returns_message_content() -> None:
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(
            200, json={"choices": [{"message": {"content": "hello"}}]}
        )
    )

    reply = await OpenRouterChat(client(), model="m").complete(
        [ChatMessage(role="user", content="hi")]
    )

    assert reply == "hello"


@respx.mock
async def test_chat_complete_json_sends_schema_and_parses() -> None:
    route = respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(
            200, json={"choices": [{"message": {"content": '{"x": 1}'}}]}
        )
    )

    result = await OpenRouterChat(client(), model="m").complete_json(
        [ChatMessage(role="user", content="hi")], schema={"type": "object"}
    )

    assert result == {"x": 1}
    import json

    body = json.loads(route.calls[0].request.content)
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["strict"] is True


@respx.mock
async def test_chat_reasoning_is_explicitly_disabled_by_default() -> None:
    """Several models reason unless told not to, silently eating the token budget."""
    route = respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})
    )

    await OpenRouterChat(client(), model="m").complete([ChatMessage(role="user", content="hi")])

    import json

    body = json.loads(route.calls[0].request.content)
    assert body["reasoning"] == {"enabled": False}


@respx.mock
async def test_chat_reasoning_flag_is_sent_when_enabled() -> None:
    route = respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})
    )

    await OpenRouterChat(client(), model="m", enable_reasoning=True).complete(
        [ChatMessage(role="user", content="hi")]
    )

    import json

    body = json.loads(route.calls[0].request.content)
    assert body["reasoning"] == {"enabled": True}


@respx.mock
async def test_chat_null_content_raises_generation_error() -> None:
    """A reasoning model that exhausts max_tokens on its hidden trace returns
    content: null, finish_reason: length — this must fail loudly, not silently
    stringify to the literal text "None"."""
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": None}, "finish_reason": "length"}
                ]
            },
        )
    )

    with pytest.raises(GenerationError):
        await OpenRouterChat(client(), model="m").complete(
            [ChatMessage(role="user", content="hi")]
        )


@respx.mock
async def test_chat_json_survives_a_prose_preamble() -> None:
    """Some models narrate their reasoning before emitting the JSON object."""
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": "Here's my thinking:\n1. blah\n\n{\"x\": 1}"}}
                ]
            },
        )
    )

    result = await OpenRouterChat(client(), model="m").complete_json(
        [ChatMessage(role="user", content="hi")], schema={"type": "object"}
    )

    assert result == {"x": 1}


@respx.mock
async def test_chat_json_survives_a_markdown_fence() -> None:
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={"choices": [{"message": {"content": '```json\n{"x": 2}\n```'}}]},
        )
    )

    result = await OpenRouterChat(client(), model="m").complete_json(
        [ChatMessage(role="user", content="hi")], schema={"type": "object"}
    )

    assert result == {"x": 2}


@respx.mock
async def test_chat_json_handles_nested_objects_after_prose() -> None:
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": 'thinking...\n{"a": {"b": [1, 2]}, "c": 3}'}}
                ]
            },
        )
    )

    result = await OpenRouterChat(client(), model="m").complete_json(
        [ChatMessage(role="user", content="hi")], schema={"type": "object"}
    )

    assert result == {"a": {"b": [1, 2]}, "c": 3}


@respx.mock
async def test_chat_malformed_json_raises_generation_error() -> None:
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(
            200, json={"choices": [{"message": {"content": "not json"}}]}
        )
    )

    with pytest.raises(GenerationError):
        await OpenRouterChat(client(), model="m").complete_json(
            [ChatMessage(role="user", content="hi")], schema={"type": "object"}
        )


@respx.mock
async def test_reranker_maps_results_to_candidates() -> None:
    respx.post(f"{BASE}/rerank").mock(
        return_value=httpx.Response(
            200,
            json={
                "results": [
                    {"index": 2, "relevance_score": 0.99},
                    {"index": 0, "relevance_score": 0.42},
                ]
            },
        )
    )
    candidates = [scored("a", 0.9), scored("b", 0.8), scored("c", 0.7)]

    result = await OpenRouterReranker(client(), model="m").rerank("q", candidates, top_k=2)

    assert [s.chunk.id for s in result] == ["c", "a"]
    assert result[0].score == 0.99


class SpyRateLimiter(RateLimiter):
    def __init__(self) -> None:
        super().__init__(requests_per_minute=1_000_000)
        self.entries = 0

    async def __aenter__(self) -> None:
        self.entries += 1
        await super().__aenter__()


@respx.mock
async def test_embedder_paces_calls_through_a_shared_rate_limiter() -> None:
    respx.post(f"{BASE}/embeddings").mock(
        return_value=httpx.Response(200, json=embedding_payload([[1.0]]))
    )
    limiter = SpyRateLimiter()
    embedder = OpenRouterEmbedder(client(), model="m", dimensions=1, rate_limiter=limiter)

    await embedder.embed_query("q")

    assert limiter.entries == 1


@respx.mock
async def test_chat_paces_calls_through_a_shared_rate_limiter() -> None:
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})
    )
    limiter = SpyRateLimiter()
    chat = OpenRouterChat(client(), model="m", rate_limiter=limiter)

    await chat.complete([ChatMessage(role="user", content="hi")])

    assert limiter.entries == 1


@respx.mock
async def test_reranker_paces_calls_through_a_shared_rate_limiter() -> None:
    respx.post(f"{BASE}/rerank").mock(return_value=httpx.Response(200, json={"results": []}))
    limiter = SpyRateLimiter()
    reranker = OpenRouterReranker(client(), model="m", rate_limiter=limiter)

    await reranker.rerank("q", [scored("a", 0.9)], top_k=1)

    assert limiter.entries == 1


@respx.mock
async def test_reranker_sends_the_chunk_context_with_each_document() -> None:
    route = respx.post(f"{BASE}/rerank").mock(
        return_value=httpx.Response(200, json={"results": []})
    )
    described = ScoredChunk(
        chunk=replace(make_chunk("a"), context="company: NVDA | section: Item 7A"), score=0.9
    )

    await OpenRouterReranker(client(), model="m").rerank("q", [described], top_k=1)

    import json

    body = json.loads(route.calls[0].request.content)
    assert "NVDA" in body["documents"][0]


@respx.mock
async def test_reranker_failure_keeps_first_stage_order() -> None:
    respx.post(f"{BASE}/rerank").mock(return_value=httpx.Response(500))
    candidates = [scored("a", 0.9), scored("b", 0.8)]

    reranker = OpenRouterReranker(client(), model="m", retry_base_delay=0.0)
    result = await reranker.rerank("q", candidates, top_k=1)

    assert [s.chunk.id for s in result] == ["a"]
