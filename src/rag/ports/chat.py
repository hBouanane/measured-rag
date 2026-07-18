"""Chat model port — LLM completions for generation, routing, and enrichment."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Literal["system", "user", "assistant"]
    content: str


class ChatModel(ABC):
    """A conversational LLM. Implementations pick the vendor and model."""

    @abstractmethod
    async def complete(self, messages: list[ChatMessage], max_tokens: int = 1024) -> str:
        """Return the model's text reply to ``messages``."""

    @abstractmethod
    async def complete_json(
        self, messages: list[ChatMessage], schema: dict[str, Any]
    ) -> dict[str, Any]:
        """Return a reply constrained to the given JSON schema, parsed."""
