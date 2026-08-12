"""Chat completions via OpenRouter, with strict JSON-schema structured outputs."""

import json
from typing import Any, cast

import httpx

from rag.domain.errors import GenerationError
from rag.ports.chat import ChatMessage, ChatModel

from .http import post_json
from .rate_limit import RateLimiter


class OpenRouterChat(ChatModel):
    def __init__(
        self,
        client: httpx.AsyncClient,
        model: str,
        enable_reasoning: bool = False,
        attempts: int = 3,
        retry_base_delay: float = 1.0,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        self._client = client
        self._model = model
        self._enable_reasoning = enable_reasoning
        self._attempts = attempts
        self._retry_base_delay = retry_base_delay
        self._rate_limiter = rate_limiter

    async def complete(self, messages: list[ChatMessage], max_tokens: int = 1024) -> str:
        payload = self._payload(messages, max_tokens)
        return await self._content(payload)

    async def complete_json(
        self, messages: list[ChatMessage], schema: dict[str, Any]
    ) -> dict[str, Any]:
        payload = self._payload(messages, max_tokens=1024) | {
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "response", "strict": True, "schema": schema},
            }
        }
        content = await self._content(payload)
        parsed = _parse_json_object(content)
        if parsed is None:
            raise GenerationError(f"model returned invalid JSON: {content[:200]}")
        return parsed

    def _payload(self, messages: list[ChatMessage], max_tokens: int) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "max_tokens": max_tokens,
        }
        payload["reasoning"] = {"enabled": self._enable_reasoning}
        return payload

    async def _content(self, payload: dict[str, Any]) -> str:
        try:
            data = await post_json(
                self._client,
                "/chat/completions",
                payload,
                attempts=self._attempts,
                retry_base_delay=self._retry_base_delay,
                rate_limiter=self._rate_limiter,
            )
            content = data["choices"][0]["message"]["content"]
            if content is None:
                finish_reason = data["choices"][0].get("finish_reason")
                raise GenerationError(
                    f"model returned no content (finish_reason={finish_reason}) — "
                    "likely max_tokens exhausted by a reasoning trace"
                )
            return str(content)
        except (httpx.HTTPError, KeyError, IndexError, TypeError) as error:
            raise GenerationError(f"chat completion failed: {error}") from error


def _parse_json_object(content: str) -> dict[str, Any] | None:
    """Pull a JSON object out of a reply, tolerating markdown fences and prose.

    Instruction-following varies across models: some narrate their reasoning
    before emitting the object even when a schema is supplied.
    """
    for candidate in _candidates(content):
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return cast(dict[str, Any], parsed)
    return None


def _candidates(content: str) -> list[str]:
    stripped = content.strip()
    start, end = stripped.find("{"), stripped.rfind("}")
    if start == -1 or end <= start:
        return [stripped]
    return [stripped, stripped[start : end + 1]]
