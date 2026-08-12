"""Listwise reranking through a chat model — no dedicated rerank vendor needed."""

import logging
from typing import Any

from rag.domain.errors import GenerationError
from rag.domain.models import ScoredChunk
from rag.ports.chat import ChatMessage, ChatModel
from rag.ports.reranking import Reranker

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You rank text passages by relevance to a question.
Return the passage indices ordered from most to least relevant.
Judge only whether each passage helps answer the question."""

_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"ranking": {"type": "array", "items": {"type": "integer"}}},
    "required": ["ranking"],
    "additionalProperties": False,
}


class LlmReranker(Reranker):
    def __init__(self, chat: ChatModel, max_candidate_chars: int = 600) -> None:
        self._chat = chat
        self._max_candidate_chars = max_candidate_chars

    async def rerank(
        self, query: str, candidates: list[ScoredChunk], top_k: int
    ) -> list[ScoredChunk]:
        if not candidates:
            return []
        try:
            reply = await self._chat.complete_json(
                [
                    ChatMessage(role="system", content=_SYSTEM_PROMPT),
                    ChatMessage(role="user", content=self._build_prompt(query, candidates)),
                ],
                schema=_SCHEMA,
            )
        except GenerationError:
            logger.warning("reranking failed, keeping first-stage order")
            return candidates[:top_k]

        order = _sanitize(reply["ranking"], len(candidates))
        reranked = [candidates[index] for index in order]
        return [
            ScoredChunk(chunk=scored.chunk, score=1.0 / position)
            for position, scored in enumerate(reranked[:top_k], start=1)
        ]

    def _build_prompt(self, query: str, candidates: list[ScoredChunk]) -> str:
        passages = "\n\n".join(
            f"[{index}] {scored.chunk.embedding_text[: self._max_candidate_chars]}"
            for index, scored in enumerate(candidates)
        )
        return f"Question: {query}\n\nPassages:\n\n{passages}"


def _sanitize(ranking: list[int], count: int) -> list[int]:
    """Deduplicate, drop out-of-range indices, append anything the model forgot."""
    seen: list[int] = []
    for index in ranking:
        if 0 <= index < count and index not in seen:
            seen.append(index)
    seen.extend(index for index in range(count) if index not in seen)
    return seen
