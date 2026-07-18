"""Contextual retrieval — situate each chunk within its document before indexing."""

import asyncio
import logging

from rag.domain.models import Chunk, Document
from rag.ports.chat import ChatModel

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
    ) -> None:
        self._chat = chat
        self._max_document_chars = max_document_chars
        self._semaphore = asyncio.Semaphore(concurrency)

    async def contextualize(self, document: Document, chunks: list[Chunk]) -> list[Chunk]:
        """Fill in ``context``; a chunk whose generation fails is kept bare."""
        # TODO(you): truncate the document to max_document_chars, then asyncio.gather
        # _contextualize_one over all chunks — see LEARNING_PATH.md
        raise NotImplementedError

    async def _contextualize_one(self, document_text: str, chunk: Chunk) -> Chunk:
        # TODO(you): under the semaphore, ask the chat model with _PROMPT and dataclasses.replace
        # the chunk's context; on GenerationError log and return the chunk bare — see
        # LEARNING_PATH.md
        raise NotImplementedError
