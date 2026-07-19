"""Contextual retrieval — situate each chunk within its document before indexing."""

import asyncio
import logging
from dataclasses import replace

from rag.domain.errors import GenerationError
from rag.domain.models import Chunk, Document
from rag.ports.chat import ChatMessage, ChatModel

logger = logging.getLogger(__name__)

_PROMPT = """<document>
{document}
</document>

Here is a chunk from the document above:

<chunk>
{chunk}
</chunk>

Write a short, succinct context (1-2 sentences) situating this chunk within \
the overall document, to improve search retrieval of the chunk. Name the \
company/entity, document type, and period if identifiable. Answer with only \
the context, nothing else."""


class ChunkContextualizer:
    """Generates a situating context for each chunk using a cheap, fast chat model."""

    def __init__(
        self,
        chat: ChatModel,
        max_document_chars: int = 60_000,
        concurrency: int = 8,
        max_tokens: int = 700,
    ) -> None:
        """``max_tokens`` must leave room for a reasoning model's hidden reasoning
        trace, not just the final context blurb — a small budget starves the answer."""
        self._chat = chat
        self._max_document_chars = max_document_chars
        self._semaphore = asyncio.Semaphore(concurrency)
        self._max_tokens = max_tokens

    async def contextualize(self, document: Document, chunks: list[Chunk]) -> list[Chunk]:
        """Fill in ``context``; a chunk whose generation fails is kept bare."""
        document_text = document.content[: self._max_document_chars]
        return list(
            await asyncio.gather(
                *(self._contextualize_one(document_text, chunk) for chunk in chunks)
            )
        )

    async def _contextualize_one(self, document_text: str, chunk: Chunk) -> Chunk:
        prompt = _PROMPT.format(document=document_text, chunk=chunk.content)
        async with self._semaphore:
            try:
                context = await self._chat.complete(
                    [ChatMessage(role="user", content=prompt)], max_tokens=self._max_tokens
                )
            except GenerationError as error:
                logger.warning(
                    "context generation failed for chunk %s, keeping bare: %s", chunk.id, error
                )
                return chunk
        return replace(chunk, context=context.strip())
