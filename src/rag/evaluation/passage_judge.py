"""Deciding whether a retrieved passage answers a query, when labels cannot say.

Self-supervised probes know one correct passage — the one the query came from.
They cannot know that a second passage answers just as well, which is common in
a corpus that repeats itself. Judging the misses separates "retrieved something
else that works" from "retrieved something useless".
"""

import logging
from dataclasses import dataclass
from typing import Any

from rag.domain.errors import GenerationError
from rag.ports.chat import ChatMessage, ChatModel

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You decide whether a passage answers a search query.

Answer true only if the passage contains the information the query asks for.
A passage on the same broad topic that does not contain the answer is false.
Be strict: the question is usefulness to someone who asked the query."""

_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"answers": {"type": "boolean"}, "reason": {"type": "string"}},
    "required": ["answers", "reason"],
    "additionalProperties": False,
}


@dataclass(frozen=True, slots=True)
class PassageVerdict:
    answers: bool
    reason: str


class PassageJudge:
    def __init__(self, chat: ChatModel, max_passage_chars: int = 1500) -> None:
        self._chat = chat
        self._max_passage_chars = max_passage_chars

    async def judge(self, query: str, passage: str) -> PassageVerdict:
        """An unavailable judge counts as a miss, never as a pass."""
        prompt = f"Query: {query}\n\nPassage:\n{passage[: self._max_passage_chars]}"
        try:
            reply = await self._chat.complete_json(
                [
                    ChatMessage(role="system", content=_SYSTEM_PROMPT),
                    ChatMessage(role="user", content=prompt),
                ],
                schema=_SCHEMA,
            )
        except GenerationError as error:
            logger.warning("passage judge failed, counting as a miss: %s", error)
            return PassageVerdict(answers=False, reason="judge unavailable")
        return PassageVerdict(
            answers=bool(reply.get("answers")), reason=str(reply.get("reason", ""))
        )
