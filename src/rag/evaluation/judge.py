"""LLM judge — binary rubric verdicts over generated answers."""

from dataclasses import dataclass
from typing import Any

from rag.domain.models import Answer
from rag.ports.chat import ChatMessage, ChatModel

_SYSTEM_PROMPT = """You grade an answer produced from retrieved sources.

- faithful: every factual claim in the answer is supported by the sources.
- relevant: the answer actually addresses the question asked.

Judge strictly; an answer that says the sources are insufficient is faithful."""

_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"faithful": {"type": "boolean"}, "relevant": {"type": "boolean"}},
    "required": ["faithful", "relevant"],
    "additionalProperties": False,
}


@dataclass(frozen=True, slots=True)
class Verdict:
    faithful: bool
    relevant: bool


class LlmJudge:
    def __init__(self, chat: ChatModel) -> None:
        self._chat = chat

    async def judge(self, question: str, answer: Answer) -> Verdict:
        sources = "\n\n".join(
            f"[{number}] {scored.chunk.content}"
            for number, scored in enumerate(answer.sources, start=1)
        )
        prompt = f"Question: {question}\n\nAnswer:\n{answer.text}\n\nSources:\n{sources}"
        raw = await self._chat.complete_json(
            [
                ChatMessage(role="system", content=_SYSTEM_PROMPT),
                ChatMessage(role="user", content=prompt),
            ],
            schema=_SCHEMA,
        )
        return Verdict(faithful=bool(raw["faithful"]), relevant=bool(raw["relevant"]))
