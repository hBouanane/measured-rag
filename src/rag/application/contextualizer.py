"""Contextual retrieval — situate each chunk within its document before indexing."""

import asyncio
import logging
from dataclasses import replace
from typing import Any

from rag.domain.errors import GenerationError
from rag.domain.models import Chunk, Document, Metadata
from rag.ports.chat import ChatMessage, ChatModel

logger = logging.getLogger(__name__)

_PROMPT = """<document_metadata>
{metadata}
</document_metadata>

<document>
{document}
</document>

Here is a chunk from the document above:

<chunk>
{chunk}
</chunk>

Write a short, succinct context (1-2 sentences) situating this chunk within \
the overall document, to improve search retrieval of the chunk. Use the \
metadata above for the entity, document type, and period — never guess them."""

_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"context": {"type": "string"}},
    "required": ["context"],
    "additionalProperties": False,
}


class ChunkContextualizer:
    """Generates a situating context for each chunk using a cheap, fast chat model.

    The blurb is requested as structured output: a plain-text request invites
    models to narrate their reasoning, and that narration would be embedded
    alongside the chunk and pollute retrieval.
    """

    def __init__(
        self,
        chat: ChatModel,
        max_document_chars: int = 60_000,
        concurrency: int = 8,
    ) -> None:
        self._chat = chat
        self._max_document_chars = max_document_chars
        self._semaphore = asyncio.Semaphore(concurrency)

    async def contextualize(self, document: Document, chunks: list[Chunk]) -> list[Chunk]:
        """Fill in ``context``; a chunk whose generation fails is kept bare."""
        return list(
            await asyncio.gather(*(self._contextualize_one(document, chunk) for chunk in chunks))
        )

    async def _contextualize_one(self, document: Document, chunk: Chunk) -> Chunk:
        prompt = _PROMPT.format(
            metadata=_format_metadata(document.metadata),
            document=document.content[: self._max_document_chars],
            chunk=chunk.content,
        )
        async with self._semaphore:
            try:
                reply = await self._chat.complete_json(
                    [ChatMessage(role="user", content=prompt)], schema=_SCHEMA
                )
            except GenerationError as error:
                logger.warning(
                    "context generation failed for chunk %s, keeping bare: %s", chunk.id, error
                )
                return chunk
        context = str(reply.get("context", "")).strip()
        return replace(chunk, context=context) if context else chunk


def _format_metadata(metadata: Metadata) -> str:
    return "\n".join(f"{key}: {value}" for key, value in metadata.items()) or "(none)"
