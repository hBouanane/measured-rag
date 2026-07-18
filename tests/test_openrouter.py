import httpx
import pytest
import respx

from rag.adapters.openrouter.chat import OpenRouterChat
from rag.adapters.openrouter.embedder import OpenRouterEmbedder
from rag.adapters.openrouter.reranker import OpenRouterReranker
from rag.domain.errors import EmbeddingError, GenerationError
from rag.ports.chat import ChatMessage
from tests.factories import scored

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
async def test_chat_reasoning_flag_is_omitted_by_default() -> None:
    route = respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})
    )

    await OpenRouterChat(client(), model="m").complete([ChatMessage(role="user", content="hi")])

    import json

    body = json.loads(route.calls[0].request.content)
    assert "reasoning" not in body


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


@respx.mock
async def test_reranker_failure_keeps_first_stage_order() -> None:
    respx.post(f"{BASE}/rerank").mock(return_value=httpx.Response(500))
    candidates = [scored("a", 0.9), scored("b", 0.8)]

    reranker = OpenRouterReranker(client(), model="m", retry_base_delay=0.0)
    result = await reranker.rerank("q", candidates, top_k=1)

    assert [s.chunk.id for s in result] == ["a"]
