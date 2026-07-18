"""Listwise reranking through a chat model — no dedicated rerank vendor needed."""

import logging
from typing import Any

from rag.domain.models import ScoredChunk
from rag.ports.chat import ChatModel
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
        # TODO(you): ask complete_json for a ranking against _SCHEMA, _sanitize it, reorder
        # candidates, rescore the top_k as 1/position; on GenerationError keep first-stage order —
        # see LEARNING_PATH.md
        raise NotImplementedError

    def _build_prompt(self, query: str, candidates: list[ScoredChunk]) -> str:
        passages = "\n\n".join(
            f"[{index}] {scored.chunk.content[: self._max_candidate_chars]}"
            for index, scored in enumerate(candidates)
        )
        return f"Question: {query}\n\nPassages:\n\n{passages}"


def _sanitize(ranking: list[int], count: int) -> list[int]:
    """Deduplicate, drop out-of-range indices, append anything the model forgot."""
    # TODO(you): keep first occurrence of each in-range index, then append every index in
    # range(count) the model omitted — see LEARNING_PATH.md
    raise NotImplementedError
